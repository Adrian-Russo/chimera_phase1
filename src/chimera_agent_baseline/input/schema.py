"""Pydantic contracts for the three CHIMERA-Agent input interfaces.

The official data dictionary specifies the core fields, while the training
release contains additional EHR display fields.  Models therefore validate
known fields but allow and preserve additions made in later challenge phases.
Clinical documents and modality embeddings are nullable because missing
modalities are part of the challenge design.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class InputModel(BaseModel):
    """Forward-compatible base for organizer-provided input records."""

    model_config = ConfigDict(extra="allow")


class NoteSection(InputModel):
    s: str
    t: str


class Vitals(InputModel):
    weight: str | None = None
    height: str | None = None
    bmi: str | None = None
    bp: str | None = None
    hr: str | None = None
    smoking: str | None = None
    last_dental: str | None = None
    flu_vax: str | None = None


class PreviousNote(InputModel):
    date: str
    author: str
    text: str


class PSAMeasurement(InputModel):
    date: str
    val: float


class LaboratoryResult(InputModel):
    name: str
    val: str
    date: str
    flag: str


class Task1StructuredPrompt(InputModel):
    case_id: str
    task: Literal[1]
    psa: float
    age: int

    psap: float | None = None
    psav: float | None = None
    psad: float | None = None
    vol: float | None = None
    pirads: str | None = None
    dre: str | None = None
    ct: str | None = None
    cspca: float | None = Field(default=None, ge=0.0, le=1.0)
    bx: str | None = None
    pmhx: list[str] = Field(default_factory=list)

    id: str | None = None
    pid: str | None = None
    months: int | None = None
    medhx: str | None = None
    meds: str | None = None
    notes: str | None = None
    allergies: list[str] = Field(default_factory=list)
    vitals: Vitals | None = None
    enc_dept: str | None = None
    enc_date: str | None = None
    enc_ref: str | None = None
    enc_type: str | None = None
    note_sections: list[NoteSection] = Field(default_factory=list)
    occupation: str | None = None
    marital: str | None = None
    living: str | None = None
    next_of_kin: str | None = None
    recent_other: list[str] = Field(default_factory=list)
    alcohol: str | None = None
    exercise: str | None = None
    ipss: str | None = None
    admin: str | None = None
    mri_hospital: str | None = None

    # Pathology placeholders also occur in Task 1 release records.
    bx_isup: int | None = None
    bx_gl_prim: int | None = None
    bx_gl_sec: int | None = None
    bx_gl_tert: int | None = None
    bx_isup_pred: int | None = None
    cores_positive: int | None = None
    cores_total: int | None = None
    max_core_pct: float | None = None
    growth_pattern: str | None = None
    high_risk_patterns: str | None = None
    tumor_location: str | None = None
    pni: str | bool | None = None
    lvi: str | bool | None = None
    active_treatment_flag: int | None = None


class Task2StructuredPrompt(Task1StructuredPrompt):
    task: Literal[2]


class Task3StructuredPrompt(InputModel):
    case_id: str
    task: Literal[3]
    age: int
    # Test-phase records can omit PSA or explicitly contain null. Preserve that
    # missingness; the saved Cox predictor applies its training-set imputation.
    psa: float | None = None
    dre: str | None = None
    active_treatment_prior_to_surgery: str | None = None


class Task1ClinicalData(InputModel):
    radiology_report: str | None = None
    previous_notes: list[PreviousNote] | None = None
    psa_trend: list[PSAMeasurement] | None = None
    laboratory_results: list[LaboratoryResult] | None = None
    family_history: str | None = None


class Task2ClinicalData(Task1ClinicalData):
    pathology_report: str | None = None


class Task3ClinicalData(InputModel):
    radiology_report: str | None = None
    pathology_report: str | None = None
    surgical_pathology_report: str | None = None
    # The current Task 3 release uses free text; accept structured notes too.
    previous_notes: str | list[PreviousNote] | None = None
    family_history: str | None = None


Vector = list[float]
ModalityVectors = list[Vector] | None


class NeuralRepresentations(InputModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    mri_image: ModalityVectors = Field(default=None, alias="MRI image")
    biopsy_slide: ModalityVectors = Field(default=None, alias="Biopsy slide")
    prostatectomy_slide: ModalityVectors = Field(default=None, alias="Prostatectomy slide")


STRUCTURED_PROMPT_MODELS: dict[int, type[InputModel]] = {
    1: Task1StructuredPrompt,
    2: Task2StructuredPrompt,
    3: Task3StructuredPrompt,
}

CLINICAL_DATA_MODELS: dict[int, type[InputModel]] = {
    1: Task1ClinicalData,
    2: Task2ClinicalData,
    3: Task3ClinicalData,
}


def validate_structured_prompt(payload: dict[str, Any], task: int) -> dict[str, Any]:
    """Validate and return a JSON-compatible prompt while preserving extras."""

    model = STRUCTURED_PROMPT_MODELS[task].model_validate(payload)
    return model.model_dump(mode="json", exclude_unset=True)


def validate_clinical_data(payload: dict[str, Any], task: int) -> dict[str, Any]:
    """Validate nullable clinical documents and preserve organizer additions."""

    model = CLINICAL_DATA_MODELS[task].model_validate(payload)
    return model.model_dump(mode="json", exclude_unset=True)
