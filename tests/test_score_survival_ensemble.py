import io
import json

import joblib
import numpy as np
import pytest

from chimera_agent_baseline.neural.score_survival_ensemble import ScoreSurvivalEnsemble


class StaticComponent:
    def __init__(self, months=30.0, risks=(0.1, 0.2, 0.3)):
        self.months = months
        self.risks = risks

    def predict(self, records):
        self.last_records = records
        return {
            "months": np.full(len(records), self.months),
            "risks": np.tile(self.risks, (len(records), 1)),
            "score": np.full(len(records), 999.0),  # The ensemble must derive its own score.
        }


class InvalidComponent:
    def __init__(self, result):
        self.result = result

    def predict(self, records):
        return self.result


def test_runtime_loads_saved_ensemble_and_uses_saved_event_policy(tmp_path):
    from chimera_agent_baseline.neural.runtime import NeuralPredictor

    ensemble = ScoreSurvivalEnsemble(
        [StaticComponent(20.0, (0.2, 0.4, 0.6)), StaticComponent(100.0, (0.0, 0.2, 0.4))],
        [0.25, 0.75],
    )
    metadata = {
        "task": 3,
        "predictor_type": "score_survival_ensemble_v1",
        "bin_edges_months": [12.0, 24.0, 60.0],
        "event_horizon_months": 24.0,
        "event_threshold": 0.2,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    joblib.dump(ensemble, tmp_path / "preprocessor.joblib")

    runtime = NeuralPredictor(tmp_path)
    prediction = runtime.predict({"age": 70}, {"MRI image": [[1.0]], "unpermitted": [[2.0]]})

    assert prediction == ensemble.predict_one({}, {}, event_horizon_months=24.0, event_threshold=0.2)
    assert prediction["event"] == 1
    assert prediction["months_to_recurrence"] == 80.0
    passed = runtime.preprocessor.components[0].last_records[0]
    assert passed["clinical"] == {"age": 70}
    assert "unpermitted" not in passed["features"]
    assert passed["features"]["MRI image"] == [[1.0]]


@pytest.mark.parametrize(
    ("override", "saved_object", "message"),
    [
        ({"task": 1}, None, "only Task 3"),
        ({"bin_edges_months": [12.0, 24.0, 60.0, 120.0]}, None, "risk bins"),
        ({}, {"unrelated": "preprocessor"}, "Expected a ScoreSurvivalEnsemble"),
        ({"predictor_type": "unknown"}, None, "Unsupported predictor_type"),
    ],
)
def test_runtime_rejects_incompatible_ensemble_artifacts(tmp_path, override, saved_object, message):
    from chimera_agent_baseline.neural.runtime import NeuralPredictor

    metadata = {
        "task": 3,
        "predictor_type": "score_survival_ensemble_v1",
        "bin_edges_months": [12.0, 24.0, 60.0],
        "event_horizon_months": 60.0,
        "event_threshold": 0.5,
        **override,
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    joblib.dump(saved_object, tmp_path / "preprocessor.joblib")
    with pytest.raises(ValueError, match=message):
        NeuralPredictor(tmp_path)


def test_convex_mixture_uses_normalized_weights_and_negative_months_for_score():
    ensemble = ScoreSurvivalEnsemble(
        [StaticComponent(20.0, (0.2, 0.4, 0.6)), StaticComponent(100.0, (0.0, 0.2, 0.4))],
        [1.0, 3.0],
    )

    result = ensemble.predict([{}, {}])

    np.testing.assert_allclose(ensemble.weights, [0.25, 0.75])
    np.testing.assert_allclose(result["months"], [80.0, 80.0])
    np.testing.assert_allclose(result["risks"], [[0.05, 0.25, 0.45], [0.05, 0.25, 0.45]])
    np.testing.assert_array_equal(result["score"], -result["months"])


def test_large_finite_weights_normalize_without_overflow_and_empty_batches_are_supported():
    ensemble = ScoreSurvivalEnsemble([StaticComponent(), StaticComponent()], [1e308, 1e308])

    np.testing.assert_array_equal(ensemble.weights, [0.5, 0.5])
    assert ensemble.predict([])["risks"].shape == (0, 3)


@pytest.mark.parametrize("weights", [[0.0], [-1.0], [np.nan], [np.inf], [1.0, 2.0], [[1.0]]])
def test_invalid_weights_are_rejected(weights):
    with pytest.raises(ValueError):
        ScoreSurvivalEnsemble([StaticComponent()], weights)


def test_missing_or_incompatible_components_are_rejected():
    with pytest.raises(ValueError, match="at least one component"):
        ScoreSurvivalEnsemble([], [])
    with pytest.raises(ValueError, match="expose predict"):
        ScoreSurvivalEnsemble([object()], [1.0])


@pytest.mark.parametrize(
    "result",
    [
        None,
        {"months": [10.0]},
        {"months": [[10.0]], "risks": [[0.1, 0.2, 0.3]]},
        {"months": [10.0], "risks": [[0.1, 0.2]]},
        {"months": [-1.0], "risks": [[0.1, 0.2, 0.3]]},
        {"months": [np.inf], "risks": [[0.1, 0.2, 0.3]]},
        {"months": [10.0], "risks": [[0.1, np.nan, 0.3]]},
        {"months": [10.0], "risks": [[-0.1, 0.2, 0.3]]},
        {"months": [10.0], "risks": [[0.1, 0.2, 1.1]]},
        {"months": [10.0], "risks": [[0.3, 0.2, 0.4]]},
    ],
)
def test_bad_component_predictions_are_rejected(result):
    ensemble = ScoreSurvivalEnsemble([InvalidComponent(result)], [1.0])
    with pytest.raises(ValueError, match="component 0"):
        ensemble.predict([{}])


def test_predict_one_preserves_inputs_and_matches_existing_agent_contract():
    component = StaticComponent(30.0, (0.1, 0.2, 0.3))
    ensemble = ScoreSurvivalEnsemble([component], [1.0])
    clinical = {"task": 3, "age": 70, "case_id": "forwarded-to-model"}
    features = {"MRI image": [[1.0]], "new modality": [[2.0]]}
    extended = {"pathology_report": "record text"}

    result = ensemble.predict_one(clinical, features, extended, event_horizon_months=24.0, event_threshold=0.2)

    assert component.last_records[0]["clinical"] is clinical
    assert component.last_records[0]["features"] is features
    assert component.last_records[0]["extended_clinical"] is extended
    assert result == {
        "task": 3,
        "event": 1,
        "event_probability": 0.2,
        "event_threshold": 0.2,
        "event_horizon_months": 24.0,
        "months_to_recurrence": 30.0,
        "bcr_risk_1y": 0.1,
        "bcr_risk_2y": 0.2,
        "bcr_risk_5y": 0.3,
    }


@pytest.mark.parametrize(
    ("horizon", "threshold"),
    [(48.0, 0.5), (120.0, 0.5), (np.nan, 0.5), (12.0, -0.1), (24.0, 1.1), (60.0, np.nan)],
)
def test_predict_one_rejects_unsupported_event_policy(horizon, threshold):
    ensemble = ScoreSurvivalEnsemble([StaticComponent()], [1.0])
    with pytest.raises(ValueError):
        ensemble.predict_one({}, {}, event_horizon_months=horizon, event_threshold=threshold)


def test_ensemble_with_fitted_torch_baseline_round_trips_through_joblib():
    pytest.importorskip("torch")
    from chimera_agent_baseline.neural.task3_baseline_recipe import BaselineTask3

    records = [{"clinical": {"task": 3, "age": 60 + i}, "features": {}} for i in range(4)]
    targets = np.asarray([[5, 1], [15, 0], [30, 1], [60, 0]])
    baseline = BaselineTask3(seed=9, epochs=1).fit(records, targets)
    ensemble = ScoreSurvivalEnsemble([baseline, StaticComponent()], [1.0, 3.0])
    before = ensemble.predict(records)
    buffer = io.BytesIO()
    joblib.dump(ensemble, buffer)
    buffer.seek(0)
    restored = joblib.load(buffer)

    for key, values in restored.predict(records).items():
        np.testing.assert_array_equal(values, before[key])
