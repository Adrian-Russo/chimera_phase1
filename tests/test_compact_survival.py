import numpy as np
import pytest

from chimera_agent_baseline.neural.compact_survival import (
    CompactClinicalSurvival,
    numeric_features,
    survival_summary,
)


def _record(age=65, psa=8):
    return {"clinical": {"task": 3, "age": age, "psa": psa}, "extended_clinical": {}, "features": {}}


def test_breslow_ties_include_same_time_censoring_in_the_risk_set():
    records = [_record() for _ in range(5)]
    targets = np.asarray([[10, 1], [10, 1], [10, 0], [20, 0], [30, 1]])

    predictor = CompactClinicalSurvival().fit(records, targets)

    np.testing.assert_array_equal(predictor.baseline_event_times_, [10, 30])
    np.testing.assert_allclose(predictor.baseline_cumulative_hazard_, [2 / 5, 2 / 5 + 1])
    prediction = predictor.predict([_record()])
    np.testing.assert_allclose(prediction["risks"], [[1 - np.exp(-0.4), 1 - np.exp(-0.4), 1 - np.exp(-1.4)]])


def test_tied_event_fit_is_invariant_to_input_order():
    records = [_record(age=50 + index * 3, psa=2 + index * 5) for index in range(7)]
    targets = np.asarray([[10, 1], [10, 0], [10, 1], [22, 0], [40, 1], [60, 0], [80, 0]])
    permutation = [2, 1, 6, 0, 5, 3, 4]
    first = CompactClinicalSurvival(alpha=0.1).fit(records, targets)
    second = CompactClinicalSurvival(alpha=0.1).fit([records[i] for i in permutation], targets[permutation])

    np.testing.assert_allclose(first.coef_, second.coef_, atol=1e-7)
    np.testing.assert_allclose(first.predict(records)["months"], second.predict(records)["months"], atol=1e-6)


def test_missing_clinical_findings_remain_missing_and_prediction_is_finite():
    records = [_record(age=55 + i * 5, psa=2 + i * 3) for i in range(5)]
    targets = np.asarray([[10, 1], [20, 0], [30, 1], [50, 0], [80, 0]])
    raw = numeric_features(records)
    assert raw.shape == (5, 19)
    assert np.isnan(raw[:, 4]).all()  # Unknown margins do not become negative margins.
    predictor = CompactClinicalSurvival().fit(records, targets)
    medians_before = predictor.medians_.copy()
    result = predictor.predict([_record(age=None, psa=None), _record(age=95, psa=1000)])

    assert result["survival"].shape == (2, 151)
    assert result["risks"].shape == (2, 3)
    assert np.isfinite(result["months"]).all()
    assert np.all((result["months"] > 0) & (result["months"] <= 150))
    assert np.all(np.diff(result["survival"], axis=1) <= 0)
    assert np.all(np.diff(result["risks"], axis=1) >= 0)
    np.testing.assert_array_equal(predictor.medians_, medians_before)


def test_survival_summary_caps_surviving_mass_at_150_months():
    summary = survival_summary(np.ones((2, 151)))
    np.testing.assert_array_equal(summary["months"], [150, 150])
    np.testing.assert_array_equal(summary["risks"], np.zeros((2, 3)))


def test_all_censored_training_fails_without_inventing_recurrence_events():
    with pytest.raises(ValueError, match="at least one observed event"):
        CompactClinicalSurvival().fit([_record(), _record()], np.asarray([[10, 0], [20, 0]]))
