import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from chimera_agent_baseline.neural.piecewise_survival import PiecewiseSurvival, expand_person_period


def _record(age=65, psa=8):
    return {"clinical": {"task": 3, "age": age, "psa": psa}, "extended_clinical": {}, "features": {}}


def test_partial_censored_intervals_retain_all_observed_person_months():
    features = np.asarray([[5.0], [18.0], [25.0]])
    expanded, rates, exposures = expand_person_period(features, np.asarray([5.0, 18.0, 25.0]), np.zeros(3))

    np.testing.assert_array_equal(expanded, [[5, 0], [18, 0], [18, 1], [25, 0], [25, 1], [25, 2]])
    np.testing.assert_array_equal(exposures, [5, 12, 6, 12, 12, 1])
    np.testing.assert_array_equal(rates, np.zeros(6))
    assert exposures.sum() == 5 + 18 + 25


@pytest.mark.parametrize(
    ("event_time", "expected_bin", "last_exposure"),
    [(3, 0, 3), (12, 0, 12), (12.5, 1, 0.5), (24, 1, 12), (36, 2, 12), (150, 5, 30)],
)
def test_event_contributes_once_in_its_observed_interval(event_time, expected_bin, last_exposure):
    expanded, rates, exposures = expand_person_period(np.asarray([[8.0]]), [event_time], [1])

    event_counts = rates * exposures
    assert event_counts.sum() == 1
    assert expanded[np.flatnonzero(event_counts)[0], -1] == expected_bin
    assert exposures[-1] == last_exposure
    assert exposures.sum() == event_time


def test_events_after_150_months_are_administratively_censored():
    _, rates, exposures = expand_person_period(np.asarray([[1.0]]), [180], [1])
    assert exposures.sum() == 150
    assert np.count_nonzero(rates) == 0


def test_weighted_poisson_fit_matches_constant_rate_person_time_likelihood():
    records = [_record() for _ in range(3)]
    # Four observed intervals, two events, and exactly 35 person-months.
    targets = np.asarray([[5, 1], [10, 1], [20, 0]])
    with threadpool_limits(limits=1):
        predictor = PiecewiseSurvival(min_samples_leaf=100).fit(records, targets)
        result = predictor.predict([_record()])

    rate = 2 / 35
    np.testing.assert_allclose(result["survival"][0], np.exp(-rate * np.arange(151)), rtol=1e-6)
    np.testing.assert_allclose(result["months"], [-np.expm1(-150 * rate) / rate], rtol=1e-6)


def test_missing_features_produce_finite_monotone_survival_and_risks():
    records = [_record(age=45 + i, psa=2 + (i % 5) * 8) for i in range(30)]
    targets = np.asarray([[8 + 3 * i, int(i % 3 == 0)] for i in range(30)])
    with threadpool_limits(limits=1):
        predictor = PiecewiseSurvival(max_iter=15).fit(records, targets)
        result = predictor.predict([_record(age=None, psa=None), _record(age=90, psa=500)])

    assert result["survival"].shape == (2, 151)
    assert result["risks"].shape == (2, 3)
    assert all(np.all(np.isfinite(value)) for value in result.values())
    assert np.all((result["months"] > 0) & (result["months"] <= 150))
    assert np.all((result["survival"] >= 0) & (result["survival"] <= 1))
    assert np.all((result["risks"] >= 0) & (result["risks"] <= 1))
    np.testing.assert_array_equal(result["survival"][:, 0], np.ones(2))
    assert np.all(np.diff(result["survival"], axis=1) <= 0)
    assert np.all(np.diff(result["risks"], axis=1) >= 0)
    np.testing.assert_allclose(result["risks"], 1 - result["survival"][:, [12, 24, 60]])
    np.testing.assert_array_equal(result["score"], -result["months"])


def test_no_observed_events_does_not_invent_recurrences():
    predictor = PiecewiseSurvival().fit([_record(), _record()], [{"time": 5, "event": 0}, {"time": 20, "event": 0}])
    result = predictor.predict([_record()])

    np.testing.assert_array_equal(result["months"], [150])
    np.testing.assert_array_equal(result["survival"], np.ones((1, 151)))
    np.testing.assert_array_equal(result["risks"], np.zeros((1, 3)))


@pytest.mark.parametrize("targets", [[[0, 1]], [[np.inf, 1]], [[5, 2]], [[5, np.nan]]])
def test_invalid_targets_are_rejected(targets):
    with pytest.raises(ValueError):
        PiecewiseSurvival().fit([_record()], np.asarray(targets))
