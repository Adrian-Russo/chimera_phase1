"""Deterministic typed clinical-feature extraction for CHIMERA Task 3.

The Task 3 training release stores the clinically decisive values inside a
small set of templated free-text reports.  This module converts those reports
into a stable, typed patient-level contract shared by offline training and
runtime preprocessing.  Reported values are preserved when they conflict;
the corresponding conflict flags are additional features rather than silent
"corrections" of the source data.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FindingStatus = Literal["present", "absent", "unknown"]
MarginStatus = Literal["positive", "negative", "unknown"]
NodalStatus = Literal["positive", "negative", "not_assessed", "unknown"]
DREStatus = Literal["normal", "abnormal", "unknown"]
HistoryStatus = Literal["positive", "negative", "unknown"]
PriorTreatmentStatus = Literal["reported", "none", "unknown"]

KNOWN_CONFLICT_FLAGS = (
    "biopsy_session_count_mismatch",
    "biopsy_gleason_grade_group",
    "biopsy_cribriform_mixed",
    "biopsy_intraductal_mixed",
    "biopsy_perineural_invasion_mixed",
    "surgical_gleason_grade_group",
    "surgical_stage_epe",
    "surgical_stage_svi",
)

_NUMBER = r"[0-9]+(?:\.[0-9]+)?"
_BIOPSY_GRADE_RE = re.compile(
    r"Gleason\s+(?P<primary>[0-9])\+(?P<secondary>[0-9])"
    r"(?:\s+with tertiary pattern\s+(?P<tertiary>[0-9]))?\s+"
    r"\(ISUP grade group\s+(?P<grade_group>[0-9])"
    r"(?:,\s*AI model-predicted ISUP\s+(?P<ai_grade_group>[0-9]))?\)",
    re.IGNORECASE,
)
_SURGICAL_GRADE_RE = re.compile(
    r"Gleason\s+(?P<primary>[0-9])\+(?P<secondary>[0-9])"
    r"(?:\s+with tertiary pattern\s+(?P<tertiary>[0-9]))?\s+"
    r"\(ISUP grade group\s+(?P<grade_group>[0-9])\),\s*"
    r"pathological stage\s+(?P<pt_stage>pT[0-9A-Za-z]+)\.",
    re.IGNORECASE,
)


class Task3DerivedFeatures(BaseModel):
    """Typed representation of the Task 3 reports and availability state."""

    model_config = ConfigDict(extra="forbid")

    dre_status: DREStatus = "unknown"
    clinical_t_stage: str = "unknown"
    prior_treatment_status: PriorTreatmentStatus = "unknown"
    prior_radiotherapy: bool = False
    prior_cryotherapy: bool = False

    radiology_report_available: bool = False
    radiology_report_parsed: bool = False
    prostate_volume_cc: float | None = Field(default=None, gt=0)
    psa_density_ng_ml_cc: float | None = Field(default=None, ge=0)
    pirads_max: int | None = Field(default=None, ge=1, le=5)
    pirads_lesion_count: int = Field(default=0, ge=0)
    ai_cspca_probability: float | None = Field(default=None, ge=0, le=1)

    biopsy_report_available: bool = False
    biopsy_session_count_reported: int | None = Field(default=None, ge=1)
    biopsy_session_count_parsed: int = Field(default=0, ge=0)
    biopsy_grade_reported_missing: bool = False
    biopsy_latest_gleason_primary: int | None = Field(default=None, ge=0, le=5)
    biopsy_latest_gleason_secondary: int | None = Field(default=None, ge=0, le=5)
    biopsy_latest_gleason_tertiary: int | None = Field(default=None, ge=0, le=5)
    biopsy_latest_grade_group: int | None = Field(default=None, ge=0, le=5)
    biopsy_max_grade_group: int | None = Field(default=None, ge=0, le=5)
    biopsy_latest_ai_grade_group: int | None = Field(default=None, ge=0, le=5)
    biopsy_cribriform: FindingStatus = "unknown"
    biopsy_intraductal: FindingStatus = "unknown"
    biopsy_perineural_invasion: FindingStatus = "unknown"

    surgical_report_available: bool = False
    surgical_report_parsed: bool = False
    surgical_gleason_primary: int | None = Field(default=None, ge=0, le=5)
    surgical_gleason_secondary: int | None = Field(default=None, ge=0, le=5)
    surgical_gleason_tertiary: int | None = Field(default=None, ge=0, le=5)
    surgical_grade_group_reported: int | None = Field(default=None, ge=1, le=5)
    surgical_grade_group_derived: int | None = Field(default=None, ge=1, le=5)
    surgical_pt_stage: str = "unknown"
    extraprostatic_extension: FindingStatus = "unknown"
    surgical_margin: MarginStatus = "unknown"
    seminal_vesicle_invasion: FindingStatus = "unknown"
    lymphovascular_invasion: FindingStatus = "unknown"
    nodal_status: NodalStatus = "unknown"

    previous_notes_available: bool = False
    previous_note_count: int = Field(default=0, ge=0)
    family_history_available: bool = False
    family_history_status: HistoryStatus = "unknown"

    mri_embedding_available: bool = False
    mri_embedding_count: int = Field(default=0, ge=0)
    biopsy_embedding_available: bool = False
    biopsy_embedding_count: int = Field(default=0, ge=0)
    prostatectomy_embedding_available: bool = False
    prostatectomy_embedding_count: int = Field(default=0, ge=0)

    conflict_flags: list[str] = Field(default_factory=list)

    def as_model_features(self) -> dict[str, float | str]:
        """Return stable flat values suitable for ``DictVectorizer``.

        Nullable numeric values are omitted and paired with explicit report or
        modality availability fields.  Categorical unknown/not-assessed values
        remain distinct categories.  Every known conflict has a fixed numeric
        indicator so folds retain a consistent semantic contract.
        """

        payload = self.model_dump(exclude={"conflict_flags"})
        features: dict[str, float | str] = {}
        for key, value in payload.items():
            if value is None:
                continue
            if isinstance(value, bool):
                features[f"t3_{key}"] = float(value)
            elif isinstance(value, (int, float)):
                features[f"t3_{key}"] = float(value)
            elif isinstance(value, str):
                features[f"t3_{key}"] = value
        flags = set(self.conflict_flags)
        for flag in KNOWN_CONFLICT_FLAGS:
            features[f"t3_conflict_{flag}"] = float(flag in flags)
        features["t3_conflict_count"] = float(len(flags))
        return features


def _nonempty_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _extract_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    return float(match.group(1)) if match else None


def _reported_session_count(text: str) -> int | None:
    match = re.search(r"underwent\s+(one|[0-9]+)\s+biopsy session", text, flags=re.IGNORECASE)
    if not match:
        return None
    return 1 if match.group(1).lower() == "one" else int(match.group(1))


def _grade_group_from_gleason(primary: int, secondary: int) -> int | None:
    total = primary + secondary
    if total <= 6:
        return 1
    if primary == 3 and secondary == 4:
        return 2
    if primary == 4 and secondary == 3:
        return 3
    if total == 8:
        return 4
    if total >= 9:
        return 5
    return None


def _finding_evidence(text: str, term: str) -> tuple[FindingStatus, bool]:
    escaped = re.escape(term)
    positive = bool(
        re.search(
            rf"\b{escaped}\b(?:(?:,|\s+and\s+)[^.]*?)?\s+(?:was|were)\s+present\b",
            text,
            flags=re.IGNORECASE,
        )
    )
    negative = bool(
        re.search(
            rf"\bno\b[^.]*?\b{escaped}\b",
            text,
            flags=re.IGNORECASE,
        )
    )
    status: FindingStatus = "present" if positive else "absent" if negative else "unknown"
    return status, positive and negative


def _document_count(value: Any) -> int:
    if isinstance(value, str):
        return int(bool(value.strip()))
    if isinstance(value, list):
        return len(value)
    if isinstance(value, dict):
        return 1
    return 0


def _history_status(value: Any) -> HistoryStatus:
    text = _nonempty_text(value).lower()
    if not text or "unknown" in text:
        return "unknown"
    if "no family history" in text or "no known family history" in text:
        return "negative"
    if "family history" in text:
        return "positive"
    return "unknown"


def _modality_count(features: dict[str, Any], name: str) -> int:
    vectors = features.get(name)
    return len(vectors) if isinstance(vectors, list) else 0


def extract_task3_features(
    prompt: dict[str, Any],
    clinical: dict[str, Any] | None,
    modalities: dict[str, Any] | None = None,
) -> Task3DerivedFeatures:
    """Parse one Task 3 case into a deterministic typed feature contract."""

    clinical = clinical or {}
    modalities = modalities or {}
    conflicts: list[str] = []

    dre = _nonempty_text(prompt.get("dre"))
    ct_match = re.search(r"clinical T-stage[^.]*?\b(cT[0-9A-Za-z]+)\b", dre, flags=re.IGNORECASE)
    clinical_t_stage = ct_match.group(1) if ct_match else "unknown"
    if not dre:
        dre_status: DREStatus = "unknown"
    elif re.search(r"\bwas normal\b", dre, flags=re.IGNORECASE):
        dre_status = "normal"
    elif re.search(r"\bwas abnormal\b|palpable nodule|\bfirm\b", dre, flags=re.IGNORECASE):
        dre_status = "abnormal"
    else:
        dre_status = "unknown"

    prior_treatment = _nonempty_text(prompt.get("active_treatment_prior_to_surgery"))
    prior_treatment_lower = prior_treatment.lower()
    if not prior_treatment or prior_treatment_lower in {"unknown", "not known"}:
        prior_treatment_status: PriorTreatmentStatus = "unknown"
    elif prior_treatment_lower in {"no", "none", "false", "0"}:
        prior_treatment_status = "none"
    else:
        prior_treatment_status = "reported"

    radiology = _nonempty_text(clinical.get("radiology_report"))
    volume = _extract_float(rf"Prostate volume:\s*({_NUMBER})\s*cc", radiology)
    density = _extract_float(rf"PSA density:\s*({_NUMBER})\s*ng/mL/cc", radiology)
    probability = _extract_float(
        rf"probability of clinically significant prostate cancer\s*\(0\s*[–-]\s*1\)\s*:\s*({_NUMBER})",
        radiology,
    )
    pirads_match = re.search(r"PI-RADS:\s*([0-9,\s]+)\.", radiology, flags=re.IGNORECASE)
    pirads_values = [int(value) for value in re.findall(r"[0-9]+", pirads_match.group(1))] if pirads_match else []
    valid_pirads = [value for value in pirads_values if 1 <= value <= 5]
    if probability is not None and not 0 <= probability <= 1:
        probability = None

    biopsy = _nonempty_text(clinical.get("pathology_report"))
    biopsy_matches = list(_BIOPSY_GRADE_RE.finditer(biopsy))
    biopsy_grades = [int(match.group("grade_group")) for match in biopsy_matches]
    biopsy_latest = biopsy_matches[-1] if biopsy_matches else None
    biopsy_reported_sessions = _reported_session_count(biopsy)
    biopsy_grade_missing = bool(re.search(r"Gleason pattern and ISUP report missing", biopsy, flags=re.IGNORECASE))
    if (
        biopsy_reported_sessions is not None
        and biopsy_reported_sessions != len(biopsy_matches)
        and not biopsy_grade_missing
    ):
        conflicts.append("biopsy_session_count_mismatch")
    if any(
        _grade_group_from_gleason(int(match.group("primary")), int(match.group("secondary")))
        != int(match.group("grade_group"))
        for match in biopsy_matches
    ):
        conflicts.append("biopsy_gleason_grade_group")
    cribriform, cribriform_mixed = _finding_evidence(biopsy, "cribriform pattern")
    intraductal, intraductal_mixed = _finding_evidence(biopsy, "intraductal carcinoma")
    perineural, perineural_mixed = _finding_evidence(biopsy, "perineural invasion")
    if cribriform_mixed:
        conflicts.append("biopsy_cribriform_mixed")
    if intraductal_mixed:
        conflicts.append("biopsy_intraductal_mixed")
    if perineural_mixed:
        conflicts.append("biopsy_perineural_invasion_mixed")

    surgical = _nonempty_text(clinical.get("surgical_pathology_report"))
    surgical_match = _SURGICAL_GRADE_RE.search(surgical)
    surgical_primary = int(surgical_match.group("primary")) if surgical_match else None
    surgical_secondary = int(surgical_match.group("secondary")) if surgical_match else None
    surgical_reported_gg = int(surgical_match.group("grade_group")) if surgical_match else None
    surgical_derived_gg = (
        _grade_group_from_gleason(surgical_primary, surgical_secondary)
        if surgical_primary is not None and surgical_secondary is not None
        else None
    )
    surgical_pt = surgical_match.group("pt_stage") if surgical_match else "unknown"
    if surgical_reported_gg is not None and surgical_derived_gg != surgical_reported_gg:
        conflicts.append("surgical_gleason_grade_group")

    if "Extraprostatic extension was present" in surgical:
        epe: FindingStatus = "present"
    elif "There was no extraprostatic extension" in surgical:
        epe = "absent"
    else:
        epe = "unknown"
    if "surgical margins were positive" in surgical:
        margin: MarginStatus = "positive"
    elif "surgical margins were negative" in surgical:
        margin = "negative"
    else:
        margin = "unknown"
    if "seminal vesicles were invaded" in surgical:
        svi: FindingStatus = "present"
    elif "seminal vesicles were not invaded" in surgical:
        svi = "absent"
    else:
        svi = "unknown"
    if "lymphovascular invasion was present" in surgical:
        lvi: FindingStatus = "present"
    elif "lymphovascular invasion was absent" in surgical:
        lvi = "absent"
    else:
        lvi = "unknown"
    if "lymph node metastasis was present" in surgical:
        nodal: NodalStatus = "positive"
    elif "there was no lymph node metastasis" in surgical:
        nodal = "negative"
    elif "no lymph nodes were removed" in surgical:
        nodal = "not_assessed"
    else:
        nodal = "unknown"

    if (surgical_pt.startswith("pT2") and epe == "present") or (surgical_pt == "pT3a" and epe == "absent"):
        conflicts.append("surgical_stage_epe")
    if (surgical_pt in {"pT2", "pT2a", "pT2b", "pT2c", "pT3a"} and svi == "present") or (
        surgical_pt == "pT3b" and svi == "absent"
    ):
        conflicts.append("surgical_stage_svi")

    previous_notes = clinical.get("previous_notes")
    previous_note_count = _document_count(previous_notes)
    mri_count = _modality_count(modalities, "MRI image")
    biopsy_embedding_count = _modality_count(modalities, "Biopsy slide")
    prostatectomy_count = _modality_count(modalities, "Prostatectomy slide")

    return Task3DerivedFeatures(
        dre_status=dre_status,
        clinical_t_stage=clinical_t_stage,
        prior_treatment_status=prior_treatment_status,
        prior_radiotherapy="radiotherap" in prior_treatment_lower,
        prior_cryotherapy="cryotherap" in prior_treatment_lower,
        radiology_report_available=bool(radiology),
        radiology_report_parsed=bool(radiology)
        and all(value is not None for value in (volume, density, probability))
        and bool(valid_pirads),
        prostate_volume_cc=volume,
        psa_density_ng_ml_cc=density,
        pirads_max=max(valid_pirads) if valid_pirads else None,
        pirads_lesion_count=len(valid_pirads),
        ai_cspca_probability=probability,
        biopsy_report_available=bool(biopsy),
        biopsy_session_count_reported=biopsy_reported_sessions,
        biopsy_session_count_parsed=len(biopsy_matches),
        biopsy_grade_reported_missing=biopsy_grade_missing,
        biopsy_latest_gleason_primary=int(biopsy_latest.group("primary")) if biopsy_latest else None,
        biopsy_latest_gleason_secondary=int(biopsy_latest.group("secondary")) if biopsy_latest else None,
        biopsy_latest_gleason_tertiary=(
            int(biopsy_latest.group("tertiary"))
            if biopsy_latest and biopsy_latest.group("tertiary") is not None
            else None
        ),
        biopsy_latest_grade_group=int(biopsy_latest.group("grade_group")) if biopsy_latest else None,
        biopsy_max_grade_group=max(biopsy_grades) if biopsy_grades else None,
        biopsy_latest_ai_grade_group=(
            int(biopsy_latest.group("ai_grade_group"))
            if biopsy_latest and biopsy_latest.group("ai_grade_group") is not None
            else None
        ),
        biopsy_cribriform=cribriform,
        biopsy_intraductal=intraductal,
        biopsy_perineural_invasion=perineural,
        surgical_report_available=bool(surgical),
        surgical_report_parsed=surgical_match is not None,
        surgical_gleason_primary=surgical_primary,
        surgical_gleason_secondary=surgical_secondary,
        surgical_gleason_tertiary=(
            int(surgical_match.group("tertiary"))
            if surgical_match and surgical_match.group("tertiary") is not None
            else None
        ),
        surgical_grade_group_reported=surgical_reported_gg,
        surgical_grade_group_derived=surgical_derived_gg,
        surgical_pt_stage=surgical_pt,
        extraprostatic_extension=epe,
        surgical_margin=margin,
        seminal_vesicle_invasion=svi,
        lymphovascular_invasion=lvi,
        nodal_status=nodal,
        previous_notes_available=previous_note_count > 0,
        previous_note_count=previous_note_count,
        family_history_available=bool(_nonempty_text(clinical.get("family_history"))),
        family_history_status=_history_status(clinical.get("family_history")),
        mri_embedding_available=mri_count > 0,
        mri_embedding_count=mri_count,
        biopsy_embedding_available=biopsy_embedding_count > 0,
        biopsy_embedding_count=biopsy_embedding_count,
        prostatectomy_embedding_available=prostatectomy_count > 0,
        prostatectomy_embedding_count=prostatectomy_count,
        conflict_flags=sorted(set(conflicts)),
    )
