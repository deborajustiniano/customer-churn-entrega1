import json
import os
from pathlib import Path
import re

import pandas as pd


DATA_PATH = Path("data/raw/customer_churn_historical.csv")
REPORT_DIR = Path("reports/drift")
SEED = 42
BATCH_SIZE = 2000
MONTHLY_CONTRACT_WEIGHT = 4
MONTHLY_CHARGE_INCREASE = 15.0
NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
SCENARIO = "lote de producción simulado con fines académicos"
SUMMARY_PRECISION = 6


def build_batches(historical):
    features = historical.drop(columns=["customerID", "Churn"])
    reference = features.sample(n=BATCH_SIZE, random_state=SEED)
    remaining = features.drop(index=reference.index)
    # Cambia la composición del lote sin editar el contrato de un cliente.
    weights = remaining["Contract"].eq("Month-to-month").map(
        {True: MONTHLY_CONTRACT_WEIGHT, False: 1}
    )
    current = remaining.sample(n=BATCH_SIZE, weights=weights, random_state=SEED + 1)
    current["MonthlyCharges"] += MONTHLY_CHARGE_INCREASE
    return reference, current


def generate_report(data_path=DATA_PATH, output_dir=REPORT_DIR):
    # El reporte se genera localmente, sin enviar telemetría.
    os.environ.setdefault("EVIDENTLY_DISABLE_TELEMETRY", "1")
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset
    from evidently.options.agg_data import RenderOptions
    from evidently.report import Report

    reference, current = build_batches(pd.read_csv(data_path))
    mapping = ColumnMapping(
        numerical_features=NUMERIC_COLUMNS,
        categorical_features=[c for c in reference if c not in NUMERIC_COLUMNS],
    )
    report = Report(metrics=[DataDriftPreset()], options=[RenderOptions(raw_data=False)])
    report.run(reference_data=reference, current_data=current, column_mapping=mapping)
    metrics = {entry["metric"]: entry["result"] for entry in report.as_dict()["metrics"]}
    dataset = metrics["DatasetDriftMetric"]
    columns = [
        {
            "variable": name,
            "method": result["stattest_name"],
            "score": round(result["drift_score"], SUMMARY_PRECISION),
            "threshold": round(result["stattest_threshold"], SUMMARY_PRECISION),
            # La decisión se toma con la precisión original de Evidently.
            "drift_detected": result["drift_detected"],
        }
        for name, result in sorted(metrics["DataDriftTable"]["drift_by_columns"].items())
    ]
    summary = {
        "scenario": SCENARIO,
        "seed": SEED,
        "reference_rows": len(reference),
        "simulated_rows": len(current),
        "simulation": {
            "month_to_month_sampling_weight": MONTHLY_CONTRACT_WEIGHT,
            "other_contracts_sampling_weight": 1,
            "monthly_charges_increase": MONTHLY_CHARGE_INCREASE,
            "reference_month_to_month_share": reference["Contract"].eq("Month-to-month").mean(),
            "simulated_month_to_month_share": current["Contract"].eq("Month-to-month").mean(),
            "reference_monthly_charges_mean": reference["MonthlyCharges"].mean(),
            "simulated_monthly_charges_mean": current["MonthlyCharges"].mean(),
        },
        "dataset_drift": dataset["dataset_drift"],
        "dataset_drift_threshold": round(dataset["drift_share"], SUMMARY_PRECISION),
        "drifted_column_share": round(dataset["share_of_drifted_columns"], SUMMARY_PRECISION),
        "drifted_columns": [item["variable"] for item in columns if item["drift_detected"]],
        "columns": columns,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    html_path = output_dir / "drift_report.html"
    # La aclaración queda visible dentro del HTML autónomo.
    banner = (
        f'<p style="font: bold 1rem sans-serif; margin: 1rem">Data Drift — {SCENARIO}. '
        f'Muestreo de contratos mensuales con peso {MONTHLY_CONTRACT_WEIGHT}:1 '
        f'y aumento de {MONTHLY_CHARGE_INCREASE:g} en MonthlyCharges.</p>'
    )
    html, count = re.subn(
        r"(<body\b[^>]*>)", lambda match: match[0] + banner,
        report.get_html(), count=1, flags=re.IGNORECASE,
    )
    if count != 1:
        raise RuntimeError("No se pudo identificar el lote simulado en el reporte HTML.")
    html_path.write_text(html, encoding="utf-8")
    serialized = json.dumps(
        summary, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True,
    )
    (output_dir / "drift_summary.json").write_bytes((serialized + "\n").encode("utf-8"))


if __name__ == "__main__":
    generate_report()
