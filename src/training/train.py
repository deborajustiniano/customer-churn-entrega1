from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/raw/customer_churn_historical.csv")
RESULTS_PATH = Path("reports/model_comparison.csv")
CONFUSION_PATH = Path("reports/confusion_matrices.csv")
MODEL_PATH = Path("models/churn_pipeline.joblib")
METADATA_PATH = MODEL_PATH.with_suffix(".metadata.json")
MODEL_NAME = "customer-churn"
RANDOM_STATE = 42


def build_preprocessor(numeric_features, categorical_features):
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_model(name, pipeline, x_train, x_test, y_train, y_test):
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    counts = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    return metrics, counts, pipeline


def file_hash(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def training_provenance(data_path):
    pointer = data_path.with_suffix(data_path.suffix + ".dvc")
    entry, = yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"]
    algorithm = entry["hash"]
    expected_hash = entry[algorithm]
    if entry["path"] != data_path.name or file_hash(data_path, algorithm) != expected_hash:
        raise ValueError("El dataset no coincide con su puntero DVC.")

    return {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_dirty": bool(subprocess.check_output(
            ["git", "--no-optional-locks", "status", "--porcelain"], text=True
        ).strip()),
        "dataset_dvc": {"path": data_path.as_posix(), "algorithm": algorithm, "hash": expected_hash},
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def save_model(pipeline, provenance, registered_model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_PATH.parent) as directory:
        temporary_model = Path(directory) / MODEL_PATH.name
        temporary_metadata = Path(directory) / METADATA_PATH.name
        joblib.dump(pipeline, temporary_model)
        metadata = {
            **provenance,
            "model_name": registered_model.name,
            "model_version": str(registered_model.version),
            "run_id": registered_model.run_id,
            "joblib_sha256": file_hash(temporary_model, "sha256"),
        }
        temporary_metadata.write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        temporary_model.replace(MODEL_PATH)
        temporary_metadata.replace(METADATA_PATH)


def main():
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    required_variables = ["MLFLOW_TRACKING_URI"]
    if tracking_uri.startswith(("http://", "https://")):
        required_variables.extend(("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"))
    missing_variables = [name for name in required_variables if not os.environ.get(name)]
    if missing_variables:
        raise ValueError("Faltan variables de entorno: " + ", ".join(missing_variables))

    # MLflow toma el usuario y la contraseña del entorno.
    provenance = training_provenance(DATA_PATH)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    mlflow.set_experiment(MODEL_NAME)

    df = pd.read_csv(DATA_PATH)

    # customerID identifica al cliente, por eso no lo uso para entrenar el modelo
    x = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    numeric_features = x.select_dtypes(include="number").columns.tolist()
    categorical_features = x.select_dtypes(exclude="number").columns.tolist()

    models = {
        "DummyClassifier": DummyClassifier(strategy="most_frequent"),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE,
            class_weight="balanced",
        ),
    }

    results = []
    confusion_results = []
    trained_pipelines = {}
    run_ids = {}

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("model", model),
            ]
        )
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_param("model", name)
            mlflow.log_params(model.get_params())
            mlflow.log_params({"test_size": 0.20, "split_random_state": RANDOM_STATE})
            metrics, counts, trained_pipeline = evaluate_model(
                name, pipeline, x_train, x_test, y_train, y_test
            )
            mlflow.log_metrics({key: value for key, value in metrics.items() if key != "model"})
            mlflow.log_dict(counts, "confusion_matrix.json")
            mlflow.log_dict(provenance, "training_provenance.json")
            # La entrada conserva las 19 columnas originales, antes de procesarlas.
            signature = infer_signature(x_test, trained_pipeline.predict(x_test))
            input_example = x_test.head(3).copy()
            # Guardo también el preprocesamiento para poder repetir la predicción.
            mlflow.sklearn.log_model(
                trained_pipeline,
                artifact_path="pipeline",
                signature=signature,
                input_example=input_example,
            )
            run_ids[name] = run.info.run_id
        results.append(metrics)
        confusion_results.append({"model": name, **counts})
        trained_pipelines[name] = trained_pipeline

    results_df = pd.DataFrame(results).sort_values("roc_auc", ascending=False)
    metric_columns = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    results_df[metric_columns] = results_df[metric_columns].round(4)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False)
    pd.DataFrame(confusion_results).set_index("model").loc[results_df["model"]].to_csv(
        CONFUSION_PATH
    )

    # se selecciona por ROC-AUC porque permite comparar la capacidad general
    # de separar clientes con y sin churn sin depender de un unico umbral.
    selected_name = results_df.iloc[0]["model"]
    # Registro el pipeline de la ejecución ganadora, sin volver a entrenarlo.
    registered_model = mlflow.register_model(
        model_uri=f"runs:/{run_ids[selected_name]}/pipeline",
        name=MODEL_NAME,
    )
    save_model(trained_pipelines[selected_name], provenance, registered_model)

    print(results_df.to_string(index=False))
    print(f"\nModelo seleccionado: {selected_name}")
    print(f"Pipeline guardado en: {MODEL_PATH}")
    print(f"Versión registrada en MLflow: {registered_model.version}")


if __name__ == "__main__":
    main()
