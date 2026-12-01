"""Load labelled CHIMERA cases without exposing labels to the agent runtime."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from chimera_agent_baseline.input.schema import (
    NeuralRepresentations,
    validate_clinical_data,
    validate_structured_prompt,
)
from chimera_agent_baseline.baselines.labels import Task2DecisionFile

LABEL_FILES = {
    1: "prostate-biopsy-decision.json",
    2: "prostate-treatment-decision.json",
    3: "prostate-time-to-recurrence-or-last-follow-up.json",
}
CLINICAL_FILES = {
    1: "prostate-biopsy-decision-clinical-data.json",
    2: "prostate-treatment-decision-clinical-data.json",
    3: "prostate-time-to-recurrence-or-last-follow-up-clinical-data.json",
}
FEATURE_FILE = "prostate-modality-level-neural-representations.json"
MODALITIES = ("MRI image", "Biopsy slide", "Prostatectomy slide")
MODALITIES_BY_TASK = {
    1: ("MRI image",),
    2: ("MRI image", "Biopsy slide"),
    3: MODALITIES,
}
MODALITY_DIMENSIONS = {"MRI image": 1024, "Biopsy slide": 960, "Prostatectomy slide": 960}


class _Task3TrainingOutcome(BaseModel):
    """Strict offline-only validation for the censored Task 3 target."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    months_to_recurrence: float
    event: Literal[0, 1]

    @field_validator("months_to_recurrence", mode="before")
    @classmethod
    def validate_time(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("months_to_recurrence must be a JSON number")
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError("months_to_recurrence must be positive and finite")
        return value

    @field_validator("event", mode="before")
    @classmethod
    def validate_event(cls, value: Any) -> Any:
        if type(value) is not int or value not in (0, 1):
            raise ValueError("event must be the integer 0 or 1")
        return value


@dataclass
class TaskDataset:
    records: list[dict[str, Any]]
    labels: list[Any]
    case_ids: list[str]
    skipped_unlabelled: int


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _normalise_features(raw: dict[str, Any] | None) -> dict[str, list[list[float]]]:
    raw = raw or {}
    return {name: raw.get(name) or [] for name in MODALITIES}


def _validate_task2_training_case(
    case_dir: Path,
    prompt: dict[str, Any],
    raw_features: dict[str, Any] | None,
    raw_label: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[list[float]]], str]:
    """Validate the complete Task 2 training contract before extraction.

    Clinical documents are not currently used as neural features, but they are
    still validated here so malformed organizer inputs fail before a training
    run creates artifacts from a partially valid case.
    """

    prompt = validate_structured_prompt(prompt, task=2)

    clinical_path = case_dir / CLINICAL_FILES[2]
    if not clinical_path.exists():
        raise ValueError(f"{case_dir}: missing required Task 2 clinical data file {clinical_path.name}")
    extended_clinical = validate_clinical_data(_read_json(clinical_path), task=2)

    parsed_features = NeuralRepresentations.model_validate(raw_features or {})
    features = _normalise_features(parsed_features.model_dump(mode="json", by_alias=True))

    decision = Task2DecisionFile.model_validate(raw_label).root
    return prompt, extended_clinical, features, decision


def _validate_task3_features(features: dict[str, list[list[float]]], case_dir: Path) -> None:
    for modality, vectors in features.items():
        expected_dimension = MODALITY_DIMENSIONS[modality]
        for index, vector in enumerate(vectors):
            if len(vector) != expected_dimension:
                raise ValueError(
                    f"{case_dir}: {modality} vector {index} has dimension {len(vector)}; expected {expected_dimension}"
                )
            if any(not math.isfinite(float(value)) for value in vector):
                raise ValueError(f"{case_dir}: {modality} vector {index} contains a non-finite value")


def _validate_task3_training_case(
    case_dir: Path,
    prompt: dict[str, Any],
    raw_features: dict[str, Any] | None,
    raw_label: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, list[list[float]]], dict[str, float | int]]:
    """Validate and load the full Task 3 contract used by preprocessing."""

    prompt = validate_structured_prompt(prompt, task=3)
    prompt_case_id = str(prompt["case_id"])
    if prompt_case_id != case_dir.name:
        raise ValueError(f"case_id {prompt_case_id!r} does not match directory {case_dir.name!r}")

    clinical_path = case_dir / CLINICAL_FILES[3]
    if not clinical_path.exists():
        raise ValueError(f"{case_dir}: missing required Task 3 clinical data file {clinical_path.name}")
    extended_clinical = validate_clinical_data(_read_json(clinical_path), task=3)
    clinical_case_id = extended_clinical.get("case_id")
    if clinical_case_id is not None and str(clinical_case_id) != prompt_case_id:
        raise ValueError(f"clinical case_id {clinical_case_id!r} does not match prompt case_id {prompt_case_id!r}")

    parsed_features = NeuralRepresentations.model_validate(raw_features or {})
    features = _normalise_features(parsed_features.model_dump(mode="json", by_alias=True))
    _validate_task3_features(features, case_dir)

    outcome = _Task3TrainingOutcome.model_validate(raw_label)
    label = {"time": float(outcome.months_to_recurrence), "event": int(outcome.event)}
    return prompt, extended_clinical, features, label


def load_task_records(data_root: str | Path, task: int) -> TaskDataset:
    """Load only labelled cases from ``task<N>/agent_input/<case>``.

    Unlabelled release cases are counted and skipped. Ground-truth files are
    never read by the inference loader or MCP server; this loader is confined
    to the offline training package.
    """
    cases_dir = Path(data_root) / f"task{task}" / "agent_input"
    if not cases_dir.is_dir():
        raise FileNotFoundError(cases_dir)

    records: list[dict[str, Any]] = []
    labels: list[Any] = []
    case_ids: list[str] = []
    skipped = 0
    for case_dir in sorted(p for p in cases_dir.iterdir() if p.is_dir()):
        prompt_path = case_dir / "structured-prompt.json"
        label_path = case_dir / LABEL_FILES[task]
        if not prompt_path.exists():
            continue
        if not label_path.exists():
            skipped += 1
            continue

        prompt = _read_json(prompt_path)
        features_path = case_dir / FEATURE_FILE
        raw_features = _read_json(features_path) if features_path.exists() else None
        label = _read_json(label_path)
        extended_clinical: dict[str, Any] = {}
        if task == 2:
            try:
                prompt, extended_clinical, features, label = _validate_task2_training_case(
                    case_dir, prompt, raw_features, label
                )
            except Exception as exc:
                raise ValueError(f"{case_dir}: invalid Task 2 training case: {exc}") from exc
        elif task == 3:
            try:
                prompt, extended_clinical, features, label = _validate_task3_training_case(
                    case_dir, prompt, raw_features, label
                )
            except Exception as exc:
                raise ValueError(f"{case_dir}: invalid Task 3 training case: {exc}") from exc
        else:
            features = _normalise_features(raw_features)

        case_id = str(prompt.get("case_id") or case_dir.name)
        records.append(
            {
                "case_id": case_id,
                "clinical": prompt,
                "extended_clinical": extended_clinical,
                "features": features,
            }
        )
        labels.append(label)
        case_ids.append(case_id)

    if not records:
        raise ValueError(f"No labelled Task {task} cases found in {cases_dir}")
    return TaskDataset(records, labels, case_ids, skipped)
