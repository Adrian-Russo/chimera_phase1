import io

import joblib
import numpy as np
import pytest
from scipy.optimize import check_grad

from chimera_agent_baseline.neural.ranking_survival import (
    RankingSurvival,
    _comparable_pairs,
    _ranking_objective,
)


def _record(age=65, psa=8, case_id="ignored"):
    return {
        "clinical": {"task": 3, "age": age, "psa": psa, "case_id": case_id},
        "extended_clinical": {},
        "features": {},
    }


def _cohort():
    records = [_record(age=80 - i * 4, psa=15 - i, case_id=str(i)) for i in range(8)]
    targets = np.asarray([[2, 0], [5, 1], [5, 1], [8, 0], [15, 1], [30, 0], [60, 0], [90, 0]])
    return records, targets


def test_comparable_pairs_require_observed_earlier_event_and_exclude_ties():
    targets = np.asarray([[2, 0], [5, 1], [5, 1], [8, 0], [10, 1]])

    early, late = _comparable_pairs(targets)

    assert list(zip(early, late, strict=True)) == [(1, 3), (1, 4), (2, 3), (2, 4)]
    assert 0 not in early and 3 not in early  # Censoring is never treated as an early recurrence.
    assert 3 in late  # Later censored follow-up still establishes an observable ordering.


def test_ranking_objective_analytic_gradient_matches_finite_differences():
    differences = np.asarray([[1.0, -2.0], [-0.3, 0.8], [0.4, 1.2]])
    beta = np.asarray([0.3, -0.8])
    error = check_grad(
        lambda value: _ranking_objective(value, differences, 0.1)[0],
        lambda value: _ranking_objective(value, differences, 0.1)[1],
        beta,
    )
    assert error < 1e-6


def test_ranking_fit_is_invariant_to_case_order_and_ignores_case_ids():
    records, targets = _cohort()
    permutation = [2, 1, 6, 0, 5, 3, 7, 4]
    first = RankingSurvival().fit(records, targets)
    shuffled_records = [
        {**records[i], "clinical": {**records[i]["clinical"], "case_id": "changed"}} for i in permutation
    ]
    second = RankingSurvival().fit(shuffled_records, targets[permutation])

    np.testing.assert_allclose(first.coef_, second.coef_, atol=1e-7)
    first_output, second_output = first.predict(records), second.predict(records)
    for key in first_output:
        np.testing.assert_allclose(first_output[key], second_output[key], atol=1e-6)
    assert first_output["score"][1] > first_output["score"][-1]
    assert first_output["months"][1] < first_output["months"][-1]


def test_missing_features_and_joblib_round_trip_produce_finite_monotonic_predictions():
    records, targets = _cohort()
    predictor = RankingSurvival().fit(records, targets)
    medians_before = predictor.clinical_imputer_.statistics_.copy()
    buffer = io.BytesIO()
    joblib.dump(predictor, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    test_records = [_record(age=None, psa=None), _record(age=99, psa=10000)]
    first, second = predictor.predict(test_records), restored.predict(test_records)

    assert first["survival"].shape == (2, 151)
    assert first["risks"].shape == (2, 3)
    assert np.all(np.diff(first["survival"], axis=1) <= 0)
    assert np.all(np.diff(first["risks"], axis=1) >= 0)
    assert np.all((first["months"] > 0) & (first["months"] <= 150))
    for key in first:
        assert np.isfinite(first[key]).all()
        np.testing.assert_array_equal(first[key], second[key])
    np.testing.assert_array_equal(predictor.clinical_imputer_.statistics_, medians_before)
    assert predictor.predict([])["survival"].shape == (0, 151)


def test_image_pca_is_optional_and_handles_missing_prediction_modality():
    records, targets = _cohort()
    rng = np.random.default_rng(9)
    for record in records:
        record["features"] = {"MRI image": [rng.normal(size=1024).tolist()]}
    predictor = RankingSurvival(pca_components=4).fit(records, targets)

    assert predictor.n_features_in_ == 19 + 4
    assert predictor.image_transformer_.pcas_["MRI image"].n_samples_ == len(records)
    assert predictor.image_pca_slices_["Biopsy slide"] == slice(4, 4)
    assert predictor.image_missing_seen_["MRI image"] is False
    assert predictor.image_missing_seen_["Biopsy slide"] is True
    assert np.isfinite(predictor.predict([_record()])["months"]).all()


def test_unseen_missing_modality_uses_neutral_pc_mean_without_changing_known_patterns():
    records, targets = _cohort()
    rng = np.random.default_rng(12)
    for index, record in enumerate(records):
        record["features"] = {
            "MRI image": [(10.0 + rng.normal(size=1024)).tolist()],
            "Biopsy slide": [(5.0 + rng.normal(size=960)).tolist()] if index % 2 else [],
            "Prostatectomy slide": [(20.0 + rng.normal(size=960)).tolist()],
        }
    predictor = RankingSurvival(pca_components=4).fit(records, targets)
    query = [_record(), records[1]]
    raw_images = predictor.image_transformer_.transform(query)
    previous_scaled_images = predictor.image_scaler_.transform(raw_images)
    corrected_images = predictor._matrix(query)[:, 19:]

    for modality in ("MRI image", "Prostatectomy slide"):
        columns = predictor.image_pca_slices_[modality]
        assert not predictor.image_missing_seen_[modality]
        assert np.linalg.norm(previous_scaled_images[0, columns]) > 1.0
        np.testing.assert_array_equal(corrected_images[0, columns], np.zeros(4))
    biopsy = predictor.image_pca_slices_["Biopsy slide"]
    assert predictor.image_missing_seen_["Biopsy slide"]
    np.testing.assert_array_equal(corrected_images[0, biopsy], previous_scaled_images[0, biopsy])
    np.testing.assert_array_equal(corrected_images[1], previous_scaled_images[1])

    training_images = predictor.image_scaler_.transform(predictor.image_transformer_.transform(records))
    np.testing.assert_array_equal(predictor._matrix(records)[:, 19:], training_images)
    buffer = io.BytesIO()
    joblib.dump(predictor, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)
    np.testing.assert_array_equal(restored._matrix(query), predictor._matrix(query))


@pytest.mark.parametrize("targets", [[[5, 0], [10, 0]], [[5, 0], [10, 1]], [[5, 1], [5, 0]]])
def test_training_without_observable_ordering_rejects_invented_comparisons(targets):
    with pytest.raises(ValueError, match="at least one comparable pair"):
        RankingSurvival().fit([_record(), _record()], np.asarray(targets))
