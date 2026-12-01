"""Report-only survival features, with conservative English/Chinese fallbacks.

Fallbacks read the surgical pathology report only and fill unknown values.
They neither infer negative findings from silence nor inspect follow-up notes.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from chimera_agent_baseline.baselines.task3_features import extract_task3_features
from chimera_agent_baseline.neural.compact_survival import FEATURE_NAMES, numeric_features

REPORT_FEATURE_NAMES = FEATURE_NAMES + (
    "surgical_gleason_primary",
    "surgical_gleason_secondary",
    "surgical_gleason_tertiary",
    "surgical_grade_group_conflict",
)

REPORT_FEATURE_SCHEMA_VERSION = "report23.v2"
REPORT_FEATURE_DEFINITIONS = dict(
    zip(
        REPORT_FEATURE_NAMES,
        (
            "Age in years from structured clinical input.",
            "log1p of nonnegative PSA from structured clinical input.",
            "Reported surgical ISUP grade group, or grade derived from explicit Gleason patterns.",
            "Ordinal pathological T stage: pT2=2, pT3a=3, pT3b=3.5, pT4=4.",
            "Explicit surgical margin involvement: positive=1, negative=0.",
            "Explicit extraprostatic extension: present=1, absent=0.",
            "Explicit seminal vesicle invasion: present=1, absent=0.",
            "Explicit lymphovascular invasion: present=1, absent=0.",
            "Explicit nodal metastasis or pN category: positive=1, negative=0.",
            "Nodal assessment documented=1; explicitly not assessed/no nodes removed/pNx=0.",
            "Maximum reported biopsy grade group across documented sessions.",
            "Biopsy cribriform finding: explicitly present=1, explicitly absent=0.",
            "Biopsy intraductal carcinoma: explicitly present=1, explicitly absent=0.",
            "Biopsy perineural invasion: explicitly present=1, explicitly absent=0.",
            "Ordinal clinical T stage from structured DRE text.",
            "Prior treatment explicitly reported=1; explicitly none=0.",
            "Nonempty surgical pathology report supplied=1, otherwise=0.",
            "Nonempty biopsy pathology report supplied=1, otherwise=0.",
            "log1p of explicitly reported nonnegative PSA density.",
            "Explicit surgical primary Gleason pattern.",
            "Explicit surgical secondary Gleason pattern.",
            "Explicit tertiary Gleason pattern, or documented/template-defined absence=0.",
            "Reported ISUP disagrees with derived Gleason grade=1; explicit agreement=0.",
        ),
        strict=True,
    )
)
REPORT_MISSING_VALUE_RULES = {
    "default": "Unknown, unmentioned, ambiguous, and unparsed values remain NaN before training-fold imputation.",
    "binary_findings": "Zero requires an explicit negative statement; silence never means absence.",
    "availability": "Report availability is an observed input property: missing or empty report is zero.",
    "positive_nodes": "Unassessed nodes remain NaN; nodes_assessed separately records explicit nonassessment as zero.",
    "tertiary": (
        "Zero requires explicit absence or the parsed CHIMERA release template beginning "
        "'The robot-assisted radical prostatectomy specimen showed', whose optional tertiary slot is omitted. "
        "Omission from other free-text reports remains NaN."
    ),
    "grade_conflict": "NaN unless both reported ISUP and explicit Gleason-derived grade can be compared.",
    "fallback": "Fill unknown surgical values only; never overwrite existing parsed values or inspect previous_notes.",
}
REPORT_FEATURE_SCHEMA = {
    "version": REPORT_FEATURE_SCHEMA_VERSION,
    "feature_names": list(REPORT_FEATURE_NAMES),
    "definitions": REPORT_FEATURE_DEFINITIONS,
    "missing_value_rules": REPORT_MISSING_VALUE_RULES,
    "image_embeddings_used": False,
}

_UNCERTAIN = re.compile(
    r"\b(?:unknown|uncertain|indeterminate|equivocal|suspicious|cannot exclude|pending|unavailable"
    r"|not (?:assessed|evaluated|reported|documented|available|provided))\b"
    r"|无法确定|不确定|可疑|待定|未评估|未送检|待报告",
    re.IGNORECASE,
)
_GLEASON = re.compile(
    r"\bGleason\s*(?:(?:score|grade|评分)\s*)?(?:[:：=]|为)?\s*([1-5])\s*\+\s*([1-5])",
    re.IGNORECASE,
)
_GRADE_GROUP = re.compile(
    r"\b(?:ISUP\s*(?:grade\s*group|分级|分组)?|grade\s*group)\s*(?:[:：=]|为)?\s*([1-5])\b",
    re.IGNORECASE,
)
_TERTIARY = re.compile(
    r"(?:\btertiary\s+(?:Gleason\s+)?pattern|第三型|第三模式|三级模式)\s*(?:(?:is|of)\s*|[:：=]|为)?\s*([1-5])",
    re.IGNORECASE,
)
_NO_TERTIARY = re.compile(
    r"\b(?:no|without)\s+tertiary\s+(?:Gleason\s+)?pattern"
    r"(?:\s+(?:(?:is|was)\s+)?(?:identified|seen|detected|present))?\s*$"
    r"|\btertiary\s+(?:Gleason\s+)?pattern\s*[:：]?\s*(?:(?:is|was)\s+)?"
    r"(?:none|absent|not identified|not seen|not detected|0)\s*$"
    r"|(?:无|未见)(?:第三型|第三模式|三级模式)\s*$",
    re.IGNORECASE,
)
_RELEASE_TEMPLATE = re.compile(r"\bThe robot-assisted radical prostatectomy specimen showed\s+Gleason\b", re.IGNORECASE)
_NEGATIVE_PREFIX = re.compile(
    r"(?:\bno(?:\s+evidence\s+of)?|\bwithout|\bnegative\s+for|未见|未发现|未累及|无)\s*$", re.IGNORECASE
)
_POSITIVE_PREFIX = re.compile(r"(?:\bpositive\s+for|\bevidence\s+of|可见|发现|见)\s*$", re.IGNORECASE)
_NEGATIVE_SUFFIX = re.compile(
    r"^[\s:：]*(?:(?:is|are|was|were)\s+)?"
    r"(?:not\s+(?:present|identified|seen|involved|invaded|detected)\b|negative\b|absent\b|uninvolved\b"
    r"|free\b|clear\b|阴性|未见(?:癌|肿瘤)?(?:侵犯|浸润)?|未受侵|未侵犯|未累及)",
    re.IGNORECASE,
)
_POSITIVE_SUFFIX = re.compile(
    r"^[\s:：]*(?:(?:is|are|was|were)\s+)?"
    r"(?:present\b|positive\b|involved\b|invaded\b|identified\b|detected\b|阳性|受侵|侵犯|可见(?:癌|肿瘤)?侵犯)",
    re.IGNORECASE,
)
_ANATOMICAL_TERM = re.compile(r"(?:surgical\s+)?margins?|seminal\s+vesicles?|切缘|精囊", re.IGNORECASE)
_ANATOMICAL_NEGATIVE_PREFIX = re.compile(
    r"(?:\b(?:no|without)\s+(?:involvement|invasion)\s+of|未累及|未侵犯|未侵及)\s*$", re.IGNORECASE
)
_ANATOMICAL_POSITIVE_PREFIX = re.compile(r"(?:\b(?:involvement|invasion)\s+of|累及|侵犯|侵及)\s*$", re.IGNORECASE)
_ANATOMICAL_NEGATIVE_SUFFIX = re.compile(
    r"^[\s:：]*(?:(?:is|are|was|were)\s+)?"
    r"(?:not\s+(?:involved|invaded)\b|negative\b|uninvolved\b|free\b|clear\b|阴性"
    r"|未见(?:癌|肿瘤)(?:侵犯|浸润)?|未受侵|未侵犯|未累及)",
    re.IGNORECASE,
)
_ANATOMICAL_POSITIVE_SUFFIX = re.compile(
    r"^[\s:：]*(?:(?:is|are|was|were)\s+)?"
    r"(?:positive\b|involved\b|invaded\b|阳性|受侵|侵犯|可见(?:癌|肿瘤)?侵犯)",
    re.IGNORECASE,
)
_FINDING_TERMS = {
    "positive_margin": r"\b(?:surgical\s+)?margins?\b|切缘",
    "extraprostatic_extension": (
        r"\b(?:extraprostatic extension|extracapsular extension|EPE)\b"
        r"|包膜外侵犯|包膜外浸润|前列腺外侵犯"
    ),
    "seminal_vesicle_invasion": r"\b(?:seminal vesicle invasion|seminal vesicles?|SVI)\b|精囊侵犯|精囊浸润|精囊",
    "lymphovascular_invasion": r"\b(?:lymphovascular invasion|LVI)\b|淋巴血管侵犯|脉管侵犯",
    "positive_nodes": r"\blymph node metastas(?:is|es)\b|淋巴结转移",
}


def _clauses(text: str) -> list[str]:
    return re.split(r"[.;,；。，\n]|\band\b", text, flags=re.IGNORECASE)


def _unambiguous_matches(pattern: re.Pattern, text: str) -> set[tuple[str, ...]]:
    return {
        match.groups()
        for clause in _clauses(text)
        if not _UNCERTAIN.search(clause)
        for match in pattern.finditer(clause)
    }


def _binary_finding(text: str, term: str) -> float:
    """Require a directly attached positive/negative phrase in the same clause."""
    values = set()
    for clause in _clauses(text):
        if _UNCERTAIN.search(clause):
            continue
        for match in re.finditer(term, clause, flags=re.IGNORECASE):
            before, after = clause[: match.start()], clause[match.end() :]
            if _ANATOMICAL_TERM.fullmatch(match.group()):
                # An organ/margin being present or identified does not mean
                # cancer invades it; organ absence does not establish SVI=0.
                negative = _ANATOMICAL_NEGATIVE_PREFIX.search(before) or _ANATOMICAL_NEGATIVE_SUFFIX.search(after)
                positive = _ANATOMICAL_POSITIVE_PREFIX.search(before) or _ANATOMICAL_POSITIVE_SUFFIX.search(after)
            else:
                negative = _NEGATIVE_PREFIX.search(before) or _NEGATIVE_SUFFIX.search(after)
                positive = _POSITIVE_PREFIX.search(before) or _POSITIVE_SUFFIX.search(after)
            if negative:
                values.add(0.0)
            elif positive:
                values.add(1.0)
    return values.pop() if len(values) == 1 else float("nan")


def _derived_grade(primary: float, secondary: float) -> float:
    if np.isnan(primary) or np.isnan(secondary):
        return float("nan")
    total = primary + secondary
    if total <= 6:
        return 1.0
    if total == 7:
        return 2.0 if primary == 3 else 3.0
    return 4.0 if total == 8 else 5.0


def _surgical_fallback(text: str) -> dict[str, float]:
    """Extract a small set of explicit surgical facts, leaving ambiguity missing."""
    result = {name: _binary_finding(text, term) for name, term in _FINDING_TERMS.items()}
    pairs = _unambiguous_matches(_GLEASON, text)
    if len(pairs) == 1:
        primary, secondary = next(iter(pairs))
        result["surgical_gleason_primary"] = float(primary)
        result["surgical_gleason_secondary"] = float(secondary)
    inferred = _derived_grade(
        result.get("surgical_gleason_primary", np.nan), result.get("surgical_gleason_secondary", np.nan)
    )
    groups = _unambiguous_matches(_GRADE_GROUP, text)
    reported = float(next(iter(groups))[0]) if len(groups) == 1 else float("nan")
    result["surgical_grade_group"] = reported if np.isfinite(reported) else inferred
    if np.isfinite(reported) and np.isfinite(inferred):
        result["surgical_grade_group_conflict"] = float(reported != inferred)

    tertiary = {
        match.groups()
        for clause in _clauses(text)
        if not _UNCERTAIN.search(clause)
        for match in _TERTIARY.finditer(clause)
        if not _NEGATIVE_PREFIX.search(clause[: match.start()]) and not _NEGATIVE_SUFFIX.search(clause[match.end() :])
    }
    absent_tertiary = any(_NO_TERTIARY.search(c) for c in _clauses(text) if not _UNCERTAIN.search(c))
    if len(tertiary) == 1 and not absent_tertiary:
        result["surgical_gleason_tertiary"] = float(next(iter(tertiary))[0])
    elif absent_tertiary and not tertiary:
        result["surgical_gleason_tertiary"] = 0.0

    stages = _unambiguous_matches(re.compile(r"\bpT([0-4])([a-c]?)\b", re.IGNORECASE), text)
    if len(stages) == 1:
        main, suffix = next(iter(stages))
        result["surgical_pt_stage"] = float(main) + (0.5 if main == "3" and suffix.lower() == "b" else 0.0)
    nodes = _unambiguous_matches(re.compile(r"\bpN([0-3x])\b", re.IGNORECASE), text)
    if len(nodes) == 1:
        category = next(iter(nodes))[0].lower()
        result["nodes_assessed"] = float(category != "x")
        result["positive_nodes"] = float(category != "0") if category != "x" else float("nan")
    elif np.isfinite(result["positive_nodes"]):
        result["nodes_assessed"] = 1.0
    elif re.search(r"\bno lymph nodes were removed\b|未行淋巴结清扫|未取淋巴结|淋巴结未送检", text, re.IGNORECASE):
        result["nodes_assessed"] = 0.0
    return result


def report_numeric_features(records: list[dict[str, Any]]) -> np.ndarray:
    """Return 23 clinical columns without fitting statistics or using outcomes.

    Only the known release template defines omission of its optional tertiary
    slot as zero. Other free-text omissions remain NaN. Explicit extracted
    values take precedence over fallback patterns, including conflicting GG.
    """
    # Restrict even the shared parser to model inputs. Embeddings, previous
    # notes, arbitrary record fields, and outcome-like fields are not passed.
    records = [
        {
            "clinical": {
                key: record["clinical"].get(key) for key in ("age", "psa", "dre", "active_treatment_prior_to_surgery")
            },
            "extended_clinical": {
                key: (record.get("extended_clinical") or {}).get(key)
                for key in ("radiology_report", "pathology_report", "surgical_pathology_report")
            },
        }
        for record in records
    ]
    base = numeric_features(records)
    additions = np.full((len(records), 4), np.nan, dtype=np.float64)
    for index, record in enumerate(records):
        derived = extract_task3_features(record["clinical"], record.get("extended_clinical"), record.get("features"))
        if derived.surgical_gleason_primary is not None:
            additions[index, 0] = derived.surgical_gleason_primary
        if derived.surgical_gleason_secondary is not None:
            additions[index, 1] = derived.surgical_gleason_secondary
        surgical = (record.get("extended_clinical") or {}).get("surgical_pathology_report")
        surgical = surgical.strip() if isinstance(surgical, str) else ""
        if derived.surgical_gleason_tertiary is not None:
            additions[index, 2] = derived.surgical_gleason_tertiary
        elif derived.surgical_report_parsed and _RELEASE_TEMPLATE.search(surgical):
            additions[index, 2] = 0.0
        if derived.surgical_report_parsed:
            additions[index, 3] = float("surgical_gleason_grade_group" in derived.conflict_flags)
    result = np.column_stack((base, additions))
    for index, record in enumerate(records):
        surgical = (record.get("extended_clinical") or {}).get("surgical_pathology_report")
        if not isinstance(surgical, str) or not surgical.strip():
            continue
        for name, value in _surgical_fallback(surgical).items():
            column = REPORT_FEATURE_NAMES.index(name)
            if np.isnan(result[index, column]):
                result[index, column] = value
    return result
