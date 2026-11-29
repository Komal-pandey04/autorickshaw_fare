"""Sanity checks on the submitted artifacts (predictions, findings, CI file).

Only reads files that are committed to git, so these run in CI without DVC data.
"""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_holdout_predictions_cover_every_record():
    preds = pd.read_csv(ROOT / "predictions" / "holdout_predictions.csv")
    holdout = pd.read_csv(ROOT / "data" / "raw" / "holdout_features.csv")

    assert list(preds.columns) == ["record_id", "prediction"]
    assert preds["record_id"].is_unique, "duplicate record_ids in predictions"
    assert set(preds["record_id"]) == set(holdout["record_id"]), \
        "prediction record_ids do not match the holdout file"
    assert not preds["prediction"].isna().any(), "NaN predictions found"
    assert (preds["prediction"] > 0).all(), "non-positive predictions found"


def test_findings_have_details_for_every_present_problem():
    findings = yaml.safe_load((ROOT / "reports" / "findings.yaml").read_text(encoding="utf-8"))

    for name, issue in findings["data_issues"].items():
        if issue.get("present") is True:
            null_keys = [k for k, v in issue.items() if k != "present" and v is None]
            assert not null_keys, f"{name} is present but has null fields: {null_keys}"

    assert findings["monitoring"]["decision"] in ("promote", "keep")


def test_ci_file_starts_with_on_key():
    ci_text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    first_line = ci_text.splitlines()[0]
    assert first_line.startswith("on:"), f"ci.yml first line is {first_line!r}, expected 'on:'"
