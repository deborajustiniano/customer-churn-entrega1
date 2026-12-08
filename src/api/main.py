from contextlib import asynccontextmanager
import hashlib
from io import BytesIO
import json
import logging
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.api.schemas import CustomerInput, HealthOutput, ModelMetadata, PredictionOutput, RiskLevel


MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "churn_pipeline.joblib"
MEDIUM_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.60
LOGGER = logging.getLogger("uvicorn.error.churn")


def load_model(path=MODEL_PATH):
    if not path.is_file():
        raise RuntimeError(
            f"No se encontró el modelo en {path}. Recuperalo con dvc pull."
        )
    metadata_path = path.with_suffix(".metadata.json")
    try:
        metadata = ModelMetadata.model_validate_json(metadata_path.read_bytes())
    except (OSError, ValidationError):
        raise RuntimeError("Falta la metadata del modelo o su formato es inválido.") from None
    try:
        model_bytes = path.read_bytes()
    except OSError:
        raise RuntimeError("No se pudo leer el archivo del modelo.") from None
    if hashlib.sha256(model_bytes).hexdigest() != metadata.joblib_sha256:
        raise RuntimeError("El SHA-256 del modelo no coincide con la metadata.")
    try:
        pipeline = joblib.load(BytesIO(model_bytes))
    except Exception:
        raise RuntimeError("No se pudo cargar el modelo verificado.") from None
    if not all(hasattr(pipeline, name) for name in (
        "predict", "predict_proba", "feature_names_in_", "classes_"
    )):
        raise RuntimeError("El archivo no contiene un pipeline compatible para inferencia.")
    return pipeline, metadata


def risk_level(probability: float) -> RiskLevel:
    if probability < MEDIUM_RISK_THRESHOLD:
        return "LOW"
    if probability < HIGH_RISK_THRESHOLD:
        return "MEDIUM"
    return "HIGH"


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.pipeline, app.state.metadata = load_model(MODEL_PATH)
    except RuntimeError as exc:
        LOGGER.error(json.dumps({"event": "startup_error", "error": str(exc)}))
        raise
    metadata = app.state.metadata
    LOGGER.info(json.dumps({
        "event": "startup", "model_name": metadata.model_name,
        "model_version": metadata.model_version,
    }))
    yield


app = FastAPI(title="Predicción de abandono de clientes", lifespan=lifespan)


@app.middleware("http")
async def log_request(request: Request, call_next):
    started = perf_counter()
    request_id = uuid4()
    request.state.request_id = request_id
    event = {"event": "http_request", "request_id": str(request_id), "method": request.method}
    try:
        response = await call_next(request)
    except Exception as exc:
        event["error_type"] = type(exc).__name__
        response = JSONResponse({"detail": "Error interno del servicio."}, status_code=500)

    response.headers["X-Request-ID"] = str(request_id)
    route = request.scope.get("route")
    if route is None and request.scope.get("endpoint") is not None:
        # Swagger usa rutas de Starlette que no guardan "route" en el scope.
        route = next((
            registered for registered in request.app.routes
            if getattr(registered, "endpoint", None) is request.scope["endpoint"]
        ), None)
    event.update(
        endpoint=getattr(route, "path", "unmatched"),
        status_code=response.status_code,
        latency_ms=round((perf_counter() - started) * 1000, 3),
        model_version=request.app.state.metadata.model_version,
    )
    event.update(getattr(request.state, "inference", {}))
    level = logging.INFO
    if response.status_code >= 500:
        level = logging.ERROR
    elif response.status_code >= 400:
        level = logging.WARNING
    LOGGER.log(level, json.dumps(event))
    return response


@app.get("/health", response_model=HealthOutput)
def health(request: Request):
    metadata = request.app.state.metadata
    return HealthOutput(
        status="ok", model_loaded=True, model_name=metadata.model_name,
        model_version=metadata.model_version,
    )


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput, request: Request):
    pipeline = request.app.state.pipeline
    # Respeto los nombres y el orden usados durante el entrenamiento.
    data = pd.DataFrame([customer.model_dump()], columns=pipeline.feature_names_in_)
    # null debe llegar como NaN al imputador numérico.
    data["TotalCharges"] = data["TotalCharges"].astype(float)
    prediction = int(pipeline.predict(data)[0])
    positive_index = list(pipeline.classes_).index(1)
    probability = float(pipeline.predict_proba(data)[0, positive_index])
    result = PredictionOutput(
        prediction="Yes" if prediction == 1 else "No",
        probability=probability,
        risk_level=risk_level(probability),
        model_version=request.app.state.metadata.model_version,
        request_id=request.state.request_id,
    )
    request.state.inference = {"prediction": result.prediction, "risk_level": result.risk_level}
    return result
