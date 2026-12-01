import csv
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

from chimera_agent_baseline.baselines.data import CLINICAL_FILES, FEATURE_FILE, LABEL_FILES
from chimera_agent_baseline.neural.train_clinical_survival import load_clinical_task3_records, train_and_export


def _write_case(root, index, *, labelled=True):
    case_id = f"T3-{index:03d}"
    directory = root / "task3" / "agent_input" / case_id
    directory.mkdir(parents=True)
    (directory / "structured-prompt.json").write_text(
        json.dumps(
            {
                "task": 3,
                "case_id": case_id,
                "age": 50 + index,
                "psa": 5 + index * 2,
            }
        )
    )
    (directory / CLINICAL_FILES[3]).write_text(json.dumps({"surgical_pathology_report": None}))
    # Deliberately invalid: any embedding read would invalidate the run.
    (directory / FEATURE_FILE).write_text("this is not valid JSON")
    if labelled:
        (directory / LABEL_FILES[3]).write_text(
            json.dumps(
                {
                    "months_to_recurrence": 5 + index if index % 2 == 0 else 30 + index,
                    "event": int(index % 2 == 0),
                }
            )
        )
    return directory


def test_report_only_export_ignores_embeddings_and_keeps_targets_separate(tmp_path, monkeypatch):
    for index in range(10):
        _write_case(tmp_path, index)
    _write_case(tmp_path, 10, labelled=False)
    original_open = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.name != FEATURE_FILE, "Report-only training must never open embeddings"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    output = tmp_path / "new_model"
    metadata = train_and_export(tmp_path, output, seeds=[42, 2026, 3401])

    assert {path.name for path in output.iterdir()} == {
        "model.joblib",
        "metadata.json",
        "feature_schema.json",
        "training",
    }
    assert metadata["predictor_type"] == "task3_elastic_net_cox_v1"
    assert metadata["modalities"] == []
    assert metadata["n_training_cases"] == 10
    assert metadata["n_events"] == 5
    assert metadata["skipped_unlabelled"] == 1
    assert metadata["joblib_roundtrip_verified"]
    assert metadata["event_horizon_months"] in [12, 24, 60]
    assert 0 <= metadata["event_threshold"] <= 1
    with (output / "training" / "features.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    assert len(rows[0]) == 24  # Case ID plus the 23 raw features.
    assert "event" not in rows[0] and "time_months" not in rows[0]
    assert rows[0]["positive_margin"] == ""
    folds = json.loads((output / "training" / "folds.json").read_text())["splits"]
    assert len(folds) == 15
    for seed in (42, 2026, 3401):
        selected = [fold for fold in folds if fold["seed"] == seed]
        assert sorted(index for fold in selected for index in fold["validation_indices"]) == list(range(10))
        for fold in selected:
            assert set(fold["train_indices"]).isdisjoint(fold["validation_indices"])
    dataset = load_clinical_task3_records(tmp_path)
    prediction = joblib.load(output / "model.joblib").predict(dataset.records)
    assert np.isfinite(prediction["months"]).all()
    assert prediction["risks"].shape == (10, 3)


def test_export_rejects_existing_directory_without_reading_data(tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    with pytest.raises(FileExistsError, match="must be new"):
        train_and_export(tmp_path / "missing_data", output)
    assert not list(output.iterdir())


def test_report_only_loader_validates_outcomes_and_case_ids(tmp_path):
    directory = _write_case(tmp_path, 1)
    (directory / LABEL_FILES[3]).write_text('{"months_to_recurrence": 10, "event": true}')
    with pytest.raises(ValueError, match="integer 0 or 1"):
        load_clinical_task3_records(tmp_path)
    (directory / LABEL_FILES[3]).write_text('{"months_to_recurrence": 10, "event": 1}')
    (directory / CLINICAL_FILES[3]).write_text('{"case_id": "wrong"}')
    with pytest.raises(ValueError, match="case_id does not match"):
        load_clinical_task3_records(tmp_path)
