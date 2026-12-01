import json

import numpy as np
import pytest

from chimera_agent_baseline.neural.compact_survival import FEATURE_NAMES, numeric_features
from chimera_agent_baseline.neural.report_survival_features import (
    REPORT_FEATURE_NAMES,
    REPORT_FEATURE_SCHEMA,
    report_numeric_features,
)


def _record(report=None):
    return {
        "clinical": {"task": 3, "age": 65, "psa": 8},
        "extended_clinical": {"surgical_pathology_report": report},
        "features": {},
    }


def test_report_features_preserve_compact_columns_and_original_conflicting_grades():
    record = _record(
        "The specimen showed Gleason 4+3 with tertiary pattern 5 (ISUP grade group 4), pathological stage pT3a."
    )
    result = report_numeric_features([record])

    assert len(REPORT_FEATURE_NAMES) == 23
    assert REPORT_FEATURE_NAMES[:19] == FEATURE_NAMES
    assert result.shape == (1, 23)
    np.testing.assert_array_equal(result[:, :19], numeric_features([record]))
    assert result[0, FEATURE_NAMES.index("surgical_grade_group")] == 4
    np.testing.assert_array_equal(result[0, 19:], [4, 3, 5, 1])


def test_tertiary_absence_is_distinct_from_missing_or_unparsed_report():
    records = [
        _record(
            "The robot-assisted radical prostatectomy specimen showed "
            "Gleason 3+4 (ISUP grade group 2), pathological stage pT2."
        ),
        _record(),
        _record("Surgical report is pending."),
    ]
    result = report_numeric_features(records)

    np.testing.assert_array_equal(result[0, 19:], [3, 4, 0, 0])
    assert np.isnan(result[1:, 19:]).all()


def test_report_features_accept_an_empty_batch():
    assert report_numeric_features([]).shape == (0, 23)


@pytest.mark.parametrize(
    "report",
    [
        "Gleason score 4+3=7. Surgical margins negative. No seminal vesicle invasion.",
        "Gleason 评分 4+3=7，切缘阴性，未见精囊侵犯。",
    ],
)
def test_common_english_and_chinese_fallbacks_preserve_unknowns(report):
    values = dict(zip(REPORT_FEATURE_NAMES, report_numeric_features([_record(report)])[0], strict=True))

    assert values["surgical_gleason_primary"] == 4
    assert values["surgical_gleason_secondary"] == 3
    assert values["surgical_grade_group"] == 3
    assert values["positive_margin"] == 0
    assert values["seminal_vesicle_invasion"] == 0
    assert np.isnan(values["surgical_gleason_tertiary"])
    assert np.isnan(values["surgical_grade_group_conflict"])
    assert np.isnan(values["extraprostatic_extension"])
    assert np.isnan(values["positive_nodes"])


def test_explicit_positive_findings_and_nodal_nonassessment_are_distinct():
    report = "Gleason score 3+4=7. ISUP grade group 2. pT3b pNx. Margins positive. SVI present. EPE absent."
    values = dict(zip(REPORT_FEATURE_NAMES, report_numeric_features([_record(report)])[0], strict=True))

    assert values["surgical_pt_stage"] == 3.5
    assert values["positive_margin"] == 1
    assert values["seminal_vesicle_invasion"] == 1
    assert values["extraprostatic_extension"] == 0
    assert values["nodes_assessed"] == 0
    assert np.isnan(values["positive_nodes"])
    assert values["surgical_grade_group_conflict"] == 0


@pytest.mark.parametrize("ending", ["No tertiary pattern.", "Tertiary pattern absent.", "无第三型。"])
def test_explicit_tertiary_absence_is_zero_outside_release_template(ending):
    report = "Gleason score 4+3=7. " + ending
    assert report_numeric_features([_record(report)])[0, 21] == 0


def test_tertiary_and_group_conflict_are_extracted_without_template():
    report = "Gleason score 4+3=7 with tertiary pattern 5. ISUP grade group 4."
    result = report_numeric_features([_record(report)])[0]

    np.testing.assert_array_equal(result[19:], [4, 3, 5, 1])
    assert result[FEATURE_NAMES.index("surgical_grade_group")] == 4


def test_template_like_free_text_omission_does_not_imply_absent_tertiary():
    report = "Gleason 3+4 (ISUP grade group 2), pathological stage pT2."
    assert np.isnan(report_numeric_features([_record(report)])[0, 21])


def test_ambiguous_and_contradictory_fallback_findings_stay_unknown():
    report = "Margins positive. Margins negative. Cannot exclude seminal vesicle invasion. Gleason score pending."
    result = report_numeric_features([_record(report)])[0]

    assert np.isnan(result[FEATURE_NAMES.index("positive_margin")])
    assert np.isnan(result[FEATURE_NAMES.index("seminal_vesicle_invasion")])
    assert np.isnan(result[19:]).all()


def test_fallback_does_not_overwrite_an_existing_explicit_template_value():
    report = (
        "The robot-assisted radical prostatectomy specimen showed Gleason 4+3 "
        "(ISUP grade group 4), pathological stage pT2. surgical margins were negative. Margins positive."
    )
    result = report_numeric_features([_record(report)])[0]

    assert result[FEATURE_NAMES.index("positive_margin")] == 0
    assert result[FEATURE_NAMES.index("surgical_grade_group")] == 4
    assert result[22] == 1


def test_embeddings_followup_notes_and_unrelated_record_fields_cannot_change_features():
    reference = _record("Gleason score 3+4=7. Margins negative.")
    contaminated = _record("Gleason score 3+4=7. Margins negative.")
    contaminated["features"] = {"MRI image": [[float("inf")]], "Prostatectomy slide": [[float("nan")]]}
    contaminated["extended_clinical"]["previous_notes"] = (
        "Gleason score 5+5=10. Margins positive. Recurrence at 8 months."
    )
    contaminated["outcome"] = {"time": 8, "event": 1}

    np.testing.assert_array_equal(report_numeric_features([reference]), report_numeric_features([contaminated]))


def test_report_schema_is_json_serializable_and_defines_all_23_columns():
    schema = json.loads(json.dumps(REPORT_FEATURE_SCHEMA))

    assert schema["feature_names"] == list(REPORT_FEATURE_NAMES)
    assert set(schema["definitions"]) == set(REPORT_FEATURE_NAMES)
    assert schema["image_embeddings_used"] is False


@pytest.mark.parametrize(
    ("report", "field"),
    [
        ("Seminal vesicles are present in the specimen.", "seminal_vesicle_invasion"),
        ("Seminal vesicles identified.", "seminal_vesicle_invasion"),
        ("Seminal vesicles absent from the specimen.", "seminal_vesicle_invasion"),
        ("Surgical margins identified.", "positive_margin"),
        ("Surgical margins not identified.", "positive_margin"),
        ("可见精囊。", "seminal_vesicle_invasion"),
        ("未见精囊。", "seminal_vesicle_invasion"),
    ],
)
def test_anatomical_presence_and_absence_do_not_imply_cancer_involvement(report, field):
    result = report_numeric_features([_record(report)])[0]
    assert np.isnan(result[REPORT_FEATURE_NAMES.index(field)])


@pytest.mark.parametrize(
    "report",
    [
        "No tertiary pattern information is available.",
        "No tertiary pattern assessment performed.",
        "No tertiary pattern documented.",
        "无第三型资料。",
        "No tertiary pattern 5.",
        "Tertiary pattern 5 not identified.",
        "Tertiary pattern 5 not assessed.",
        "未见第三型5。",
    ],
)
def test_tertiary_information_absence_or_specific_pattern_negation_does_not_imply_no_tertiary(report):
    assert np.isnan(report_numeric_features([_record(report)])[0, 21])


@pytest.mark.parametrize(
    ("report", "field", "expected"),
    [
        ("Seminal vesicles are invaded.", "seminal_vesicle_invasion", 1),
        ("Seminal vesicles not invaded.", "seminal_vesicle_invasion", 0),
        ("No invasion of seminal vesicles.", "seminal_vesicle_invasion", 0),
        ("SVI identified.", "seminal_vesicle_invasion", 1),
        ("SVI not identified.", "seminal_vesicle_invasion", 0),
        ("Surgical margins negative.", "positive_margin", 0),
        ("未累及切缘。", "positive_margin", 0),
        ("精囊受侵。", "seminal_vesicle_invasion", 1),
    ],
)
def test_explicit_cancer_involvement_statements_remain_parsable(report, field, expected):
    result = report_numeric_features([_record(report)])[0]
    assert result[REPORT_FEATURE_NAMES.index(field)] == expected
