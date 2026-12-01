import inspect
import io

import joblib
import numpy as np
import pytest
from scipy.special import logsumexp

from chimera_agent_baseline.neural.compact_survival import CompactClinicalSurvival
from chimera_agent_baseline.neural.elastic_net_survival import ElasticNetClinicalSurvival


def _record(age=65, psa=8):
    return {"clinical": {"task": 3, "age": age, "psa": psa}, "extended_clinical": {}, "features": {}}


def _tied_cohort():
    records = [_record(age=50 + index * 3, psa=2 + index * 5) for index in range(7)]
    targets = np.asarray([[10, 1], [10, 0], [10, 1], [22, 0], [40, 1], [60, 0], [80, 0]])
    return records, targets


def _partial_likelihood_gradient(matrix, targets, coefficients):
    """Independent event-wise gradient including all tied follow-up risk rows."""
    gradient = np.zeros(matrix.shape[1])
    scores = matrix @ coefficients
    for index in np.flatnonzero(targets[:, 1] == 1):
        at_risk = targets[:, 0] >= targets[index, 0]
        weights = np.exp(scores[at_risk] - logsumexp(scores[at_risk]))
        gradient += weights @ matrix[at_risk] - matrix[index]
    return gradient / targets[:, 1].sum()


def test_zero_l1_ratio_matches_existing_ridge_cox_with_tied_events():
    records, targets = _tied_cohort()
    ridge = CompactClinicalSurvival(alpha=0.1).fit(records, targets)
    elastic = ElasticNetClinicalSurvival(alpha=0.1, l1_ratio=0.0).fit(records, targets)

    np.testing.assert_allclose(elastic.coef_, ridge.coef_, atol=1e-7)
    for key, value in ridge.predict(records).items():
        np.testing.assert_allclose(elastic.predict(records)[key], value, atol=1e-6)


def test_l1_penalty_selects_features_and_satisfies_kkt_conditions():
    rng = np.random.default_rng(81)
    records = [_record(age=90 - 2 * index, psa=float(rng.uniform(2, 15))) for index in range(20)]
    targets = np.asarray([[3 + 2 * index, int(index % 3 != 0)] for index in range(20)])
    predictor = ElasticNetClinicalSurvival(alpha=0.2, l1_ratio=1.0).fit(records, targets)
    matrix = predictor._matrix(records)
    gradient = _partial_likelihood_gradient(matrix, targets, predictor.coef_)
    active = predictor.coef_ != 0

    assert predictor.coef_[0] > 0  # Earlier recurrence is associated with older age in this synthetic cohort.
    assert predictor.coef_[1] == 0  # A varying, unrelated PSA feature is removed, not just constant columns.
    assert 0 < np.count_nonzero(active) < matrix.shape[1]
    np.testing.assert_allclose(gradient[active] + 0.2 * np.sign(predictor.coef_[active]), 0, atol=1e-6)
    assert np.all(np.abs(gradient[~active]) <= 0.2 + 1e-6)
    assert predictor.kkt_violation_ < 1e-6


def test_mixed_elastic_penalty_meets_kkt_and_is_invariant_to_tied_row_order():
    records, targets = _tied_cohort()
    predictor = ElasticNetClinicalSurvival(alpha=0.15, l1_ratio=0.4).fit(records, targets)
    permutation = [2, 1, 6, 0, 5, 3, 4]
    reordered = ElasticNetClinicalSurvival(alpha=0.15, l1_ratio=0.4).fit(
        [records[index] for index in permutation], targets[permutation]
    )
    gradient = _partial_likelihood_gradient(predictor._matrix(records), targets, predictor.coef_)
    gradient += 0.15 * 0.6 * predictor.coef_
    active = predictor.coef_ != 0

    np.testing.assert_allclose(gradient[active] + 0.15 * 0.4 * np.sign(predictor.coef_[active]), 0, atol=1e-6)
    assert np.all(np.abs(gradient[~active]) <= 0.15 * 0.4 + 1e-6)
    np.testing.assert_allclose(predictor.coef_, reordered.coef_, atol=1e-7)


def test_missing_clinical_values_and_joblib_round_trip_produce_finite_predictions():
    records, targets = _tied_cohort()
    predictor = ElasticNetClinicalSurvival(alpha=0.1, l1_ratio=0.5).fit(records, targets)
    medians_before = predictor.medians_.copy()
    buffer = io.BytesIO()
    joblib.dump(predictor, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    query = [_record(age=None, psa=None), _record(age=95, psa=10000)]
    expected = predictor.predict(query)

    assert expected["survival"].shape == (2, 151)
    assert expected["risks"].shape == (2, 3)
    assert np.all(np.diff(expected["survival"], axis=1) <= 0)
    assert np.all(np.diff(expected["risks"], axis=1) >= 0)
    for name, prediction in restored.predict(query).items():
        assert np.isfinite(prediction).all()
        np.testing.assert_array_equal(prediction, expected[name])
    np.testing.assert_array_equal(predictor.medians_, medians_before)


@pytest.mark.parametrize(("alpha", "l1_ratio"), [(0, 0.5), (-1, 0.5), (np.nan, 0.5), (1, -0.1), (1, 1.1)])
def test_invalid_penalties_are_rejected(alpha, l1_ratio):
    records, targets = _tied_cohort()
    with pytest.raises(ValueError):
        ElasticNetClinicalSurvival(alpha=alpha, l1_ratio=l1_ratio).fit(records, targets)


def test_all_censored_training_is_rejected():
    with pytest.raises(ValueError, match="at least one observed event"):
        ElasticNetClinicalSurvival().fit([_record(), _record()], np.asarray([[10, 0], [20, 0]]))


def test_report23_features_survive_joblib_round_trip_without_dimension_drift():
    from chimera_agent_baseline.neural.report_survival_features import REPORT_FEATURE_NAMES, report_numeric_features

    records, targets = _tied_cohort()
    predictor = ElasticNetClinicalSurvival(alpha=0.1, l1_ratio=0.5, feature_set="report23").fit(records, targets)
    assert predictor.feature_names_ == REPORT_FEATURE_NAMES
    assert len(predictor.feature_names_) == len(predictor.coef_) == 23
    np.testing.assert_array_equal(predictor._values(records), report_numeric_features(records))
    expected = predictor.predict(records)
    buffer = io.BytesIO()
    joblib.dump(predictor, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    assert restored.feature_set == "report23"
    for name, values in restored.predict(records).items():
        np.testing.assert_array_equal(values, expected[name])


class UnreadableEmbeddings:
    def __bool__(self):
        raise AssertionError("The clinical-only model must not inspect embedding presence")

    def get(self, *args, **kwargs):
        raise AssertionError("The clinical-only model must not inspect embedding content")


@pytest.mark.parametrize("feature_set", ["compact19", "report23"])
def test_training_and_prediction_are_invariant_to_arbitrary_embedding_contents(feature_set):
    records, targets = _tied_cohort()
    variants = [
        None,
        {},
        {"MRI image": [[1.0]], "Biopsy slide": [[float("nan")]], "Prostatectomy slide": "invalid embedding"},
        UnreadableEmbeddings(),
    ]
    altered = [{**record, "features": variants[index % len(variants)]} for index, record in enumerate(records)]
    original_model = ElasticNetClinicalSurvival(alpha=0.1, l1_ratio=0.5, feature_set=feature_set).fit(records, targets)
    changed_model = ElasticNetClinicalSurvival(alpha=0.1, l1_ratio=0.5, feature_set=feature_set).fit(altered, targets)

    np.testing.assert_array_equal(original_model.coef_, changed_model.coef_)
    np.testing.assert_array_equal(original_model._values(records), original_model._values(altered))
    for name, values in original_model.predict(records).items():
        np.testing.assert_array_equal(original_model.predict(altered)[name], values)
        np.testing.assert_array_equal(changed_model.predict(altered)[name], values)


def test_breslow_baseline_counts_tied_events_and_same_time_censoring_correctly():
    records = [_record() for _ in range(5)]
    targets = np.asarray([[10, 1], [10, 1], [10, 0], [20, 0], [30, 1]])
    predictor = ElasticNetClinicalSurvival(alpha=0.1, l1_ratio=0.5).fit(records, targets)

    np.testing.assert_array_equal(predictor.baseline_event_times_, [10, 30])
    np.testing.assert_allclose(predictor.baseline_cumulative_hazard_, [2 / 5, 2 / 5 + 1])
    np.testing.assert_allclose(
        predictor.predict([_record()])["risks"], [[1 - np.exp(-0.4), 1 - np.exp(-0.4), 1 - np.exp(-1.4)]]
    )


@pytest.mark.parametrize(("horizon", "risk_index"), [(12.0, 0), (24.0, 1), (60.0, 2)])
def test_predict_one_requires_only_clinical_inputs_and_honors_the_saved_event_policy(horizon, risk_index):
    records, targets = _tied_cohort()
    predictor = ElasticNetClinicalSurvival(alpha=0.1, l1_ratio=0.5, feature_set="report23").fit(records, targets)
    query = records[0]
    expected = predictor.predict([query])
    threshold = float(expected["risks"][0, risk_index])
    result = predictor.predict_one(
        query["clinical"], query["extended_clinical"], event_horizon_months=horizon, event_threshold=threshold
    )

    assert "features" not in inspect.signature(predictor.predict_one).parameters
    assert result == {
        "task": 3,
        "event": 1,
        "event_probability": threshold,
        "event_threshold": threshold,
        "event_horizon_months": horizon,
        "months_to_recurrence": float(expected["months"][0]),
        "bcr_risk_1y": float(expected["risks"][0, 0]),
        "bcr_risk_2y": float(expected["risks"][0, 1]),
        "bcr_risk_5y": float(expected["risks"][0, 2]),
    }
    assert 0 <= result["months_to_recurrence"] <= 150
    assert predictor.predict_one(query["clinical"], event_horizon_months=horizon, event_threshold=0)["event"] == 1
    assert predictor.predict_one(query["clinical"], event_horizon_months=horizon, event_threshold=1)["event"] == 0


@pytest.mark.parametrize(
    ("horizon", "threshold"),
    [(0, 0.5), (48, 0.5), (120, 0.5), (np.nan, 0.5), (12, -0.1), (24, 1.1), (60, np.inf)],
)
def test_predict_one_rejects_invalid_event_policy(horizon, threshold):
    with pytest.raises(ValueError):
        ElasticNetClinicalSurvival().predict_one({}, event_horizon_months=horizon, event_threshold=threshold)
