import hashlib
import json
import logging
from uuid import UUID

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api import main
from src.api.main import MODEL_PATH, load_model, risk_level
from src.api.schemas import CustomerInput, PredictionOutput
from src.training.train import build_preprocessor


def test_data_schema(customer):
    expected = list(joblib.load(MODEL_PATH).feature_names_in_)
    assert list(CustomerInput.model_fields) == expected
    assert len(expected) == 19
    assert set(CustomerInput.model_json_schema()["required"]) == set(expected)
    assert CustomerInput(**customer).model_dump() == customer
    customer["TotalCharges"] = None
    assert CustomerInput(**customer).TotalCharges is None


@pytest.mark.parametrize("field,value", [
    ("SeniorCitizen", 2), ("SeniorCitizen", True), ("tenure", -1),
    ("tenure", 1.5), ("MonthlyCharges", -1), ("TotalCharges", -1),
    ("MonthlyCharges", float("inf")), ("TotalCharges", float("nan")),
    ("gender", "Unknown"), ("Contract", "Unknown"),
    ("InternetService", "Unknown"), ("PaymentMethod", "Unknown"),
    ("customerID", "123"), ("Churn", "Yes"),
])
def test_schema_rejects_invalid_values(customer, field, value):
    customer[field] = value
    with pytest.raises(ValidationError):
        CustomerInput(**customer)


def test_preprocessor_fit_transform(customer):
    second = dict(customer, TotalCharges=np.nan, tenure=0, Contract="One year")
    data = pd.DataFrame([customer, second])
    numeric = data.select_dtypes(include="number").columns.tolist()
    categorical = data.select_dtypes(exclude="number").columns.tolist()
    preprocessor = build_preprocessor(numeric, categorical)
    transformed = preprocessor.fit_transform(data)
    assert transformed.shape[0] == 2
    assert np.isfinite(transformed).all()
    unseen = pd.DataFrame([dict(customer, Contract="Two year", TotalCharges=np.nan)])
    result = preprocessor.transform(unseen)
    assert result.shape == (1, transformed.shape[1])
    assert np.isfinite(result).all()


def test_model_loading():
    pipeline, metadata = load_model()
    assert callable(pipeline.predict)
    assert callable(pipeline.predict_proba)
    assert list(pipeline.named_steps) == ["preprocessor", "model"]
    assert metadata.model_name
    assert metadata.model_version
    assert metadata.joblib_sha256 == hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()


def test_missing_model(tmp_path):
    with pytest.raises(RuntimeError, match="No se encontró el modelo"):
        load_model(tmp_path / "missing.joblib")


def test_corrupt_model(tmp_path):
    path = tmp_path / "corrupt.joblib"
    path.write_bytes(b"archivo invalido")
    path.with_suffix(".metadata.json").write_text(json.dumps({
        "model_name": "customer-churn",
        "model_version": "1",
        "joblib_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }))
    with pytest.raises(RuntimeError, match="No se pudo cargar el modelo"):
        load_model(path)


@pytest.mark.parametrize("metadata", [None, "no es JSON", "{}"])
def test_missing_or_invalid_metadata(tmp_path, metadata):
    path = tmp_path / "model.joblib"
    path.write_bytes(MODEL_PATH.read_bytes())
    if metadata is not None:
        path.with_suffix(".metadata.json").write_text(metadata)
    with pytest.raises(RuntimeError, match="metadata"):
        load_model(path)


def test_hash_mismatch_prevents_startup(tmp_path, monkeypatch, caplog):
    path = tmp_path / "model.joblib"
    path.write_bytes(MODEL_PATH.read_bytes() + b"alterado")
    path.with_suffix(".metadata.json").write_bytes(
        MODEL_PATH.with_suffix(".metadata.json").read_bytes()
    )
    monkeypatch.setattr(main, "MODEL_PATH", path)
    with pytest.raises(RuntimeError, match="SHA-256"):
        with TestClient(main.app):
            pytest.fail("La aplicación arrancó con un modelo alterado")
    assert json.loads(caplog.records[-1].message)["event"] == "startup_error"


@pytest.mark.parametrize("probability, expected", [
    (0.0, "LOW"), (np.nextafter(0.30, 0), "LOW"),
    (0.30, "MEDIUM"), (np.nextafter(0.30, 1), "MEDIUM"),
    (np.nextafter(0.60, 0), "MEDIUM"), (0.60, "HIGH"),
    (np.nextafter(0.60, 1), "HIGH"), (1.0, "HIGH"),
])
def test_risk_thresholds(probability, expected):
    assert risk_level(probability) == expected


def test_predict_contract(client, customer):
    response = client.post("/predict", json=customer, headers={"X-Request-ID": "externo"})
    assert response.status_code == 200
    result = response.json()
    assert set(result) == {"prediction", "probability", "risk_level", "model_version", "request_id"}
    assert result["prediction"] in ("Yes", "No")
    assert isinstance(result["probability"], float)
    assert 0 <= result["probability"] <= 1
    assert result["risk_level"] == risk_level(result["probability"])
    assert result["model_version"] == client.get("/health").json()["model_version"]
    assert UUID(result["request_id"]).version == 4
    assert response.headers["X-Request-ID"] == result["request_id"]
    other = client.post("/predict", json=customer)
    assert other.json()["request_id"] != result["request_id"]
    PredictionOutput(**result)


@pytest.mark.parametrize("change", ["missing", "invalid", "extra"])
def test_invalid_input(client, customer, change):
    if change == "missing":
        del customer["tenure"]
    elif change == "invalid":
        customer["SeniorCitizen"] = 2
    else:
        customer["customerID"] = "123"
    response = client.post("/predict", json=customer)
    assert response.status_code == 422
    assert UUID(response.headers["X-Request-ID"]).version == 4


@pytest.mark.parametrize("total_charges", [600.0, None])
def test_end_to_end(client, customer, total_charges):
    customer["TotalCharges"] = total_charges
    pipeline = joblib.load(MODEL_PATH)
    data = pd.DataFrame([customer], columns=pipeline.feature_names_in_)
    data["TotalCharges"] = data["TotalCharges"].astype(float)
    expected_prediction = "Yes" if pipeline.predict(data)[0] == 1 else "No"
    positive_index = list(pipeline.classes_).index(1)
    expected_probability = pipeline.predict_proba(data)[0, positive_index]
    # El pedido no depende del orden de las claves del JSON.
    response = client.post("/predict", json=dict(reversed(list(customer.items()))))
    assert response.status_code == 200
    assert response.json()["prediction"] == expected_prediction
    assert response.json()["probability"] == pytest.approx(expected_probability)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    metadata = json.loads(MODEL_PATH.with_suffix(".metadata.json").read_text())
    assert response.json() == {
        "status": "ok", "model_loaded": True,
        "model_name": metadata["model_name"], "model_version": metadata["model_version"],
    }


def test_request_logs(customer, caplog):
    with caplog.at_level(logging.INFO, logger=main.LOGGER.name):
        with TestClient(main.app) as client:
            response = client.post("/predict", json=customer)
            invalid = client.post("/predict", json=dict(customer, customerID="valor-privado"))
    startup, successful, rejected = [
        json.loads(record.message) for record in caplog.records if record.name == main.LOGGER.name
    ]
    assert startup["event"] == "startup"
    assert startup["model_name"]
    result = response.json()
    assert successful["request_id"] == result["request_id"]
    assert successful["endpoint"] == "/predict"
    assert successful["method"] == "POST"
    assert successful["status_code"] == 200
    assert successful["latency_ms"] >= 0
    assert successful["model_version"] == startup["model_version"] == result["model_version"]
    assert successful["prediction"] == result["prediction"]
    assert successful["risk_level"] == result["risk_level"]
    assert rejected["status_code"] == 422
    assert rejected["request_id"] == invalid.headers["X-Request-ID"]
    assert "valor-privado" not in caplog.text
    assert "MonthlyCharges" not in caplog.text


def test_internal_error_is_logged_without_input(client, customer, monkeypatch, caplog):
    def fail(_data):
        raise ValueError("detalle-privado")

    monkeypatch.setattr(main.app.state.pipeline, "predict", fail)
    response = client.post("/predict", json=customer)
    assert response.status_code == 500
    assert response.json() == {"detail": "Error interno del servicio."}
    event = json.loads(caplog.records[-1].message)
    assert event["request_id"] == response.headers["X-Request-ID"]
    assert event["status_code"] == 500
    assert event["error_type"] == "ValueError"
    assert "detalle-privado" not in caplog.text


def test_docs(client):
    assert client.get("/docs").status_code == 200


def test_not_found_has_request_id(client):
    response = client.get("/inexistente")
    assert response.status_code == 404
    assert UUID(response.headers["X-Request-ID"]).version == 4
