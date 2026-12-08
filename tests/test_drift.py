import json
import os
import subprocess
import sys

import pandas as pd
import pytest

from src.api.schemas import CustomerInput

pytest.importorskip("evidently", reason="Instalá requirements-monitoring.txt")

from monitoring.generate_drift_report import (
    BATCH_SIZE, DATA_PATH, MONTHLY_CHARGE_INCREASE, SCENARIO, SEED,
    build_batches,
)


def test_batches_are_deterministic_and_use_api_features():
    historical = pd.read_csv(DATA_PATH)
    reference, current = build_batches(historical)
    repeated_reference, repeated_current = build_batches(historical)
    pd.testing.assert_frame_equal(reference, repeated_reference)
    pd.testing.assert_frame_equal(current, repeated_current)
    assert reference.index.intersection(current.index).empty
    for batch in (reference, current):
        assert len(batch) == BATCH_SIZE
        assert list(batch) == list(CustomerInput.model_fields)
        assert {"customerID", "Churn"}.isdisjoint(batch.columns)
        assert batch["TotalCharges"].isna().any()
        pd.testing.assert_series_equal(batch["TotalCharges"], historical.loc[batch.index, "TotalCharges"])

    original_rows = historical.loc[current.index, current.columns]
    pd.testing.assert_frame_equal(
        current.drop(columns="MonthlyCharges"), original_rows.drop(columns="MonthlyCharges")
    )
    pd.testing.assert_series_equal(
        current["MonthlyCharges"], original_rows["MonthlyCharges"] + MONTHLY_CHARGE_INCREASE,
    )


def test_report_identifies_drift_with_missing_total_charges(tmp_path):
    outputs = [tmp_path / "first", tmp_path / "second"]
    for seed, output in enumerate(outputs, start=1):
        subprocess.run(
            [sys.executable, "-B", "-c",
             "import sys; from pathlib import Path; "
             "from monitoring.generate_drift_report import generate_report; "
             "generate_report(Path(sys.argv[1]), Path(sys.argv[2]))",
             str(DATA_PATH), str(output)],
            env=dict(os.environ, PYTHONHASHSEED=str(seed)),
            check=True,
        )
    first, second = [(output / "drift_summary.json").read_bytes() for output in outputs]
    assert first == second

    html = (outputs[0] / "drift_report.html").read_text(encoding="utf-8")
    assert SCENARIO in html
    summary = json.loads(first)
    assert summary["scenario"] == SCENARIO
    assert summary["seed"] == SEED
    assert summary["reference_rows"] == summary["simulated_rows"] == BATCH_SIZE
    assert summary["dataset_drift"] is False
    assert summary["dataset_drift_threshold"] == 0.5
    columns = {entry["variable"]: entry for entry in summary["columns"]}
    assert columns.keys() == CustomerInput.model_fields.keys()
    assert len(summary["columns"]) == 19
    assert list(columns) == sorted(columns)
    flagged = {name for name, result in columns.items() if result["drift_detected"]}
    assert summary["drifted_columns"] == sorted(flagged) == ["Contract", "MonthlyCharges"]
    assert summary["drifted_column_share"] == round(2 / 19, 6)
    for entry in columns.values():
        assert entry["method"]
        assert isinstance(entry["score"], float)
        assert isinstance(entry["threshold"], float)
        assert isinstance(entry["drift_detected"], bool)
    for name in flagged:
        assert columns[name]["threshold"] == 0.1
