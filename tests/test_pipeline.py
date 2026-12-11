import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_clean_data_exists_and_has_required_columns():
    path = ROOT / "data" / "processed" / "nyc_311_clean.csv"
    assert path.exists(), "Run py src/acquire.py first"
    data = pd.read_csv(path)
    for column in ("text", "agency", "complaint_type", "borough", "status"):
        assert column in data.columns
    assert len(data) >= 100
    assert data["text"].str.strip().str.len().gt(0).all()
    assert data["agency"].nunique() >= 2
    forbidden = {"latitude", "longitude", "incident_address", "street_name"}
    assert forbidden.isdisjoint(set(data.columns))


def test_model_and_metrics_exist():
    assert (ROOT / "models" / "agency_router.joblib").exists()
    metrics_path = ROOT / "reports" / "metrics.json"
    assert metrics_path.exists()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert 0 <= metrics["model_accuracy"] <= 1
    assert 0 <= metrics["model_macro_f1"] <= 1
    assert metrics["test_rows"] > 0


def test_provenance_is_explicit():
    provenance = json.loads(
        (ROOT / "data" / "PROVENANCE.json").read_text(encoding="utf-8")
    )
    assert "official_resource" in provenance
    assert isinstance(provenance["data_is_synthetic"], bool)
