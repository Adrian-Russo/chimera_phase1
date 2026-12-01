import json

import numpy as np
import pytest

from chimera_agent_baseline.baselines.data import load_task_records
from chimera_agent_baseline.neural.train import validate_task2_predictions


def _write_task2_case(root, *, label="active_treatment", prompt=None, clinical=None, features=None):
    case_dir = root / "task2" / "agent_input" / "T2-test"
    case_dir.mkdir(parents=True)
    (case_dir / "structured-prompt.json").write_text(
        json.dumps(prompt or {"case_id": "T2-test", "task": 2, "age": 68, "psa": 8.2})
    )
    (case_dir / "prostate-treatment-decision-clinical-data.json").write_text(json.dumps(clinical or {}))
    (case_dir / "prostate-modality-level-neural-representations.json").write_text(
        json.dumps(features or {"MRI image": [[0.1, 0.2]], "Biopsy slide": [], "Prostatectomy slide": []})
    )
    (case_dir / "prostate-treatment-decision.json").write_text(json.dumps(label))
    return case_dir


def test_task2_training_case_is_schema_validated(tmp_path):
    _write_task2_case(tmp_path)
    dataset = load_task_records(tmp_path, task=2)
    assert dataset.case_ids == ["T2-test"]
    assert dataset.labels == ["active_treatment"]
    assert dataset.records[0]["clinical"]["task"] == 2


def test_task2_training_rejects_invalid_label(tmp_path):
    _write_task2_case(tmp_path, label="surgery")
    with pytest.raises(ValueError, match="invalid Task 2 training case"):
        load_task_records(tmp_path, task=2)


def test_task2_training_rejects_task_mismatch(tmp_path):
    prompt = {"case_id": "T2-test", "task": 1, "age": 68, "psa": 8.2}
    _write_task2_case(tmp_path, prompt=prompt)
    with pytest.raises(ValueError, match="invalid Task 2 training case"):
        load_task_records(tmp_path, task=2)


def test_task2_training_requires_clinical_contract(tmp_path):
    case_dir = _write_task2_case(tmp_path)
    (case_dir / "prostate-treatment-decision-clinical-data.json").unlink()
    with pytest.raises(ValueError, match="missing required Task 2 clinical data"):
        load_task_records(tmp_path, task=2)


def test_task2_prediction_decoder_enforces_output_schema():
    classes = ["active_surveillance", "active_treatment"]
    assert validate_task2_predictions(classes, np.asarray([1, 0])) == [
        "active_treatment",
        "active_surveillance",
    ]
    with pytest.raises(ValueError, match="outside"):
        validate_task2_predictions(classes, np.asarray([2]))
    with pytest.raises(ValueError):
        validate_task2_predictions(["surgery"], np.asarray([0]))
