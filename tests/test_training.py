from datetime import datetime, timedelta
import hashlib
import json
import subprocess
from types import SimpleNamespace

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.training import train


def test_evaluate_model_confusion_counts():
    x_train = pd.DataFrame({"value": [1, 2, 3]})
    x_test = pd.DataFrame({"value": [4, 5, 6, 7]})
    y_test = [0, 0, 0, 1]
    metrics, counts, _ = train.evaluate_model(
        "baseline", DummyClassifier(strategy="most_frequent"),
        x_train, x_test, [0, 0, 1], y_test,
    )
    assert counts == {"tn": 3, "fp": 0, "fn": 1, "tp": 0}
    assert metrics["accuracy"] == 0.75
    assert metrics["recall"] == 0


def test_model_metadata(tmp_path, monkeypatch):
    data = tmp_path / "historical.csv"
    data.write_bytes(b"Churn\nYes\n")
    dvc_hash = hashlib.md5(data.read_bytes()).hexdigest()
    data.with_suffix(".csv.dvc").write_text(
        f"outs:\n- path: historical.csv\n  hash: md5\n  md5: {dvc_hash}\n",
        encoding="utf-8",
    )
    model_path = tmp_path / "model.joblib"
    metadata_path = tmp_path / "model.metadata.json"
    monkeypatch.setattr(train, "MODEL_PATH", model_path)
    monkeypatch.setattr(train, "METADATA_PATH", metadata_path)
    registered_model = SimpleNamespace(
        name="customer-churn", version=3, run_id="a" * 32,
    )
    x = pd.DataFrame({"value": [1, 2, 3]})
    pipeline = DummyClassifier().fit(x, [0, 0, 1])
    train.save_model(pipeline, train.training_provenance(data), registered_model)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["model_name"] == "customer-churn"
    assert metadata["model_version"] == "3"
    assert metadata["run_id"] == registered_model.run_id
    assert metadata["git_commit"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True
    ).strip()
    assert isinstance(metadata["git_dirty"], bool)
    assert metadata["dataset_dvc"] == {
        "path": data.as_posix(), "algorithm": "md5", "hash": dvc_hash,
    }
    assert metadata["joblib_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert datetime.fromisoformat(metadata["trained_at_utc"]).utcoffset() == timedelta(0)
    assert joblib.load(model_path).predict(x).tolist() == [0, 0, 0]

    data.write_bytes(b"Churn\nNo\n")
    with pytest.raises(ValueError, match="no coincide con su puntero DVC"):
        train.training_provenance(data)
