import json

import pytest

from chimera_agent_baseline.baselines.data import load_task_records
from chimera_agent_baseline.baselines.models import _flat_clinical


def _valid_clinical():
    return {
        "radiology_report": (
            "Prostate volume: 40 cc. PSA density: 0.2 ng/mL/cc. PI-RADS: 4. "
            "AI model-predicted probability of clinically significant prostate cancer (0–1): 0.8."
        ),
        "pathology_report": (
            "The patient underwent one biopsy session. At biopsy, Gleason 3+4 "
            "(ISUP grade group 2, AI model-predicted ISUP 2) was identified; "
            "no cribriform pattern, intraductal carcinoma or perineural invasion were identified."
        ),
        "surgical_pathology_report": (
            "The robot-assisted radical prostatectomy specimen showed Gleason 3+4 "
            "(ISUP grade group 2), pathological stage pT2. There was no extraprostatic extension; "
            "surgical margins were negative; the seminal vesicles were not invaded; "
            "lymphovascular invasion was absent; no lymph nodes were removed."
        ),
        "previous_notes": "A single free-text historical note.",
        "family_history": "There is no family history of prostate or breast cancer.",
    }


def _valid_features():
    return {
        "MRI image": [[0.1] * 1024],
        "Biopsy slide": None,
        "Prostatectomy slide": [[0.2] * 960],
    }


def _write_task3_case(root, *, prompt=None, clinical=None, features=None, label=None):
    case_dir = root / "task3" / "agent_input" / "T3-test"
    case_dir.mkdir(parents=True)
    prompt_payload = prompt or {
        "case_id": "T3-test",
        "task": 3,
        "age": 68,
        "psa": 8.0,
        "dre": (
            "Digital rectal examination was abnormal. "
            "The clinical T-stage derived from digital rectal examination was cT2."
        ),
        "active_treatment_prior_to_surgery": None,
    }
    (case_dir / "structured-prompt.json").write_text(json.dumps(prompt_payload))
    (case_dir / "prostate-time-to-recurrence-or-last-follow-up-clinical-data.json").write_text(
        json.dumps(_valid_clinical() if clinical is None else clinical)
    )
    (case_dir / "prostate-modality-level-neural-representations.json").write_text(
        json.dumps(_valid_features() if features is None else features)
    )
    (case_dir / "prostate-time-to-recurrence-or-last-follow-up.json").write_text(
        json.dumps(label or {"months_to_recurrence": 36.0, "event": 1})
    )
    return case_dir


def test_task3_training_loads_validated_clinical_data_and_typed_features(tmp_path):
    _write_task3_case(tmp_path)

    dataset = load_task_records(tmp_path, task=3)

    assert dataset.case_ids == ["T3-test"]
    assert dataset.labels == [{"time": 36.0, "event": 1}]
    assert dataset.records[0]["extended_clinical"] == _valid_clinical()
    flattened = _flat_clinical(dataset.records[0])
    assert flattened["t3_clinical_t_stage"] == "cT2"
    assert flattened["t3_biopsy_latest_grade_group"] == 2
    assert flattened["t3_nodal_status"] == "not_assessed"
    assert flattened["t3_previous_note_count"] == 1
    assert "dre" not in flattened


@pytest.mark.parametrize(
    "label",
    [
        {"months_to_recurrence": 12.0, "event": 2},
        {"months_to_recurrence": 0.0, "event": 1},
        {"months_to_recurrence": float("nan"), "event": 1},
        {"months_to_recurrence": "12", "event": 1},
        {"months_to_recurrence": 12.0, "event": "1"},
    ],
)
def test_task3_training_rejects_invalid_survival_labels(tmp_path, label):
    _write_task3_case(tmp_path, label=label)

    with pytest.raises(ValueError, match="invalid Task 3 training case"):
        load_task_records(tmp_path, task=3)


def test_task3_training_rejects_wrong_embedding_dimension(tmp_path):
    features = _valid_features()
    features["MRI image"] = [[0.1] * 8]
    _write_task3_case(tmp_path, features=features)

    with pytest.raises(ValueError, match="dimension 8; expected 1024"):
        load_task_records(tmp_path, task=3)


def test_task3_training_requires_clinical_contract(tmp_path):
    case_dir = _write_task3_case(tmp_path)
    (case_dir / "prostate-time-to-recurrence-or-last-follow-up-clinical-data.json").unlink()

    with pytest.raises(ValueError, match="missing required Task 3 clinical data"):
        load_task_records(tmp_path, task=3)


def test_task3_training_rejects_task_or_case_id_mismatch(tmp_path):
    prompt = {"case_id": "different-case", "task": 2, "age": 68, "psa": 8.0}
    _write_task3_case(tmp_path, prompt=prompt)

    with pytest.raises(ValueError, match="invalid Task 3 training case"):
        load_task_records(tmp_path, task=3)
