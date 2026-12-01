import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from scipy.special import expit

from chimera_agent_baseline.evaluation.survival_metrics import metrics
from chimera_agent_baseline.neural.elastic_net_survival import ElasticNetClinicalSurvival, horizon_ranking_pairs


def test_horizon_pairs_exclude_early_censoring_and_weight_horizons_equally():
    matrix = np.eye(4)
    targets = np.array([[5, 1], [10, 0], [20, 1], [70, 0]])
    differences, weights = horizon_ranking_pairs(matrix, targets)
    # 12m: (0,2),(0,3), later horizons: (0,3),(2,3). Censored row 1 never participates.
    np.testing.assert_array_equal(differences[:, 1], 0)
    pairs = {(int(np.argmax(d)), int(np.argmin(d))): w for d, w in zip(differences, weights)}
    assert pairs == {(0, 2): 0.125, (0, 3): 0.5, (2, 3): 0.375}
    beta = np.array([0.2, -0.7, 0.8, 0.1])
    numerical = approx_derivative(lambda b: weights @ np.logaddexp(0, -(differences @ b)), beta).ravel()
    np.testing.assert_allclose(numerical, -(differences.T @ (weights * expit(-(differences @ beta)))), atol=1e-8)


def test_auc_uses_negative_months_and_does_not_label_early_censoring_negative():
    targets = np.array([[5, 1], [8, 0], [20, 1], [70, 0]])
    result = metrics(targets, [10, 1, 40, 80])
    assert result["observable_time_dependent_auc"] == dict.fromkeys(("12m", "24m", "36m", "60m"), 1.0)
    assert result["horizon_counts"]["12m"]["excluded_early_censoring"] == 1
    assert metrics(targets, [1, 1, 1, 1])["mean_observable_time_dependent_auc"] == 0.5
    assert metrics(np.array([[8, 0], [70, 0]]), [10, 20])["mean_observable_time_dependent_auc"] is None


def test_ranking_fit_remains_clinical_only_and_rmst_is_monotone():
    records = [{"clinical": {"age": 90 - i, "psa": 3 + i}, "features": {}} for i in range(12)]
    targets = np.array([[5 + i * 7, int(i % 3 == 0)] for i in range(12)])
    model = ElasticNetClinicalSurvival(alpha=1, l1_ratio=0.01, ranking_weight=1).fit(records, targets)
    result = model.predict(records)
    order = np.argsort(result["score"])
    assert np.all(np.diff(result["months"][order]) <= 0)
    assert model.kkt_violation_ < 1e-5
    np.testing.assert_allclose(
        metrics(targets, result["months"])["mean_observable_time_dependent_auc"],
        metrics(targets, result["months"] * 2 + 7)["mean_observable_time_dependent_auc"],
    )


@pytest.mark.parametrize("weight", [-1, np.nan, np.inf])
def test_bad_ranking_weights_are_rejected(weight):
    with pytest.raises(ValueError, match="ranking_weight"):
        ElasticNetClinicalSurvival(ranking_weight=weight).fit([{"clinical": {}}], np.array([[5, 1]]))
