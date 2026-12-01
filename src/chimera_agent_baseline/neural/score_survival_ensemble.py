"""Serializable Task 3 mixture with the existing Agent prediction contract.

Components are fitted predictors exposing ``predict(records)`` with continuous
``months`` and cumulative ``risks`` at 12, 24, and 60 months. This wrapper neither
trains components nor reads evaluation labels or deployment artifacts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

RISK_HORIZONS_MONTHS = (12.0, 24.0, 60.0)


def _component_arrays(result: Any, n_records: int, component_index: int) -> tuple[np.ndarray, np.ndarray]:
    prefix = f"Task 3 ensemble component {component_index}"
    if not isinstance(result, Mapping) or "months" not in result or "risks" not in result:
        raise ValueError(f"{prefix} must return a mapping containing months and risks")
    try:
        months = np.asarray(result["months"], dtype=np.float64)
        risks = np.asarray(result["risks"], dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{prefix} months and risks must be numeric arrays") from error
    if months.shape != (n_records,) or risks.shape != (n_records, 3):
        raise ValueError(f"{prefix} requires months [{n_records}] and risks [{n_records}, 3] at 12/24/60 months")
    if not np.isfinite(months).all() or np.any(months < 0.0):
        raise ValueError(f"{prefix} months must be finite and nonnegative")
    if not np.isfinite(risks).all() or np.any((risks < 0.0) | (risks > 1.0)):
        raise ValueError(f"{prefix} risks must be finite and within [0, 1]")
    if np.any(np.diff(risks, axis=1) < 0.0):
        raise ValueError(f"{prefix} cumulative risks must be nondecreasing at 12/24/60 months")
    return months, risks


class ScoreSurvivalEnsemble:
    """Convex mixture of fitted survival predictors, suitable for joblib storage.

    The months and horizon risks use the same normalized weights. Component
    ranking-score scales may differ, so the mixture score is always ``-months``.
    """

    def __init__(self, components: list[Any], weights: list[float]):
        components = list(components)
        if not components:
            raise ValueError("Task 3 ensemble requires at least one component")
        if not all(callable(getattr(component, "predict", None)) for component in components):
            raise ValueError("Every Task 3 ensemble component must expose predict(records)")
        weights_array = np.asarray(weights, dtype=np.float64)
        if weights_array.shape != (len(components),):
            raise ValueError("Task 3 ensemble requires one weight per component")
        if not np.isfinite(weights_array).all() or np.any(weights_array < 0.0):
            raise ValueError("Task 3 ensemble weights must be finite and nonnegative")
        largest_weight = float(weights_array.max())
        if largest_weight <= 0.0:
            raise ValueError("Task 3 ensemble weights must have a positive sum")
        # Scaling first avoids overflowing the sum of otherwise finite weights.
        scaled = weights_array / largest_weight
        self.components = tuple(components)
        self.weights = scaled / scaled.sum()

    def predict(self, records: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
        records = list(records)
        months = np.zeros(len(records), dtype=np.float64)
        risks = np.zeros((len(records), 3), dtype=np.float64)
        for index, (component, weight) in enumerate(zip(self.components, self.weights, strict=True)):
            component_months, component_risks = _component_arrays(component.predict(records), len(records), index)
            months += weight * component_months
            risks += weight * component_risks
        if not np.isfinite(months).all():
            raise ValueError("Task 3 ensemble produced non-finite months")
        # A convex sum can exceed one by machine epsilon when all risks are one.
        risks = np.clip(risks, 0.0, 1.0)
        return {"months": months, "risks": risks, "score": -months}

    def predict_one(
        self,
        clinical: dict[str, Any],
        features: dict[str, list[list[float]]],
        extended_clinical: dict[str, Any] | None = None,
        *,
        event_horizon_months: float,
        event_threshold: float,
    ) -> dict[str, Any]:
        """Produce the Task 3 ``NeuralPredictor.predict`` result for one case.

        The saved candidate's explicit event horizon and threshold are supplied
        by the caller. Input clinical data and modalities are forwarded intact.
        """

        horizon = float(event_horizon_months)
        threshold = float(event_threshold)
        if horizon not in RISK_HORIZONS_MONTHS:
            raise ValueError("Task 3 ensemble event_horizon_months must be 12, 24, or 60")
        if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("Task 3 ensemble event_threshold must be finite and within [0, 1]")
        record = {"clinical": clinical, "features": features, "extended_clinical": extended_clinical}
        result = self.predict([record])
        risks = result["risks"][0]
        probability = float(risks[RISK_HORIZONS_MONTHS.index(horizon)])
        return {
            "task": 3,
            "event": int(probability >= threshold),
            "event_probability": probability,
            "event_threshold": threshold,
            "event_horizon_months": horizon,
            "months_to_recurrence": float(result["months"][0]),
            "bcr_risk_1y": float(risks[0]),
            "bcr_risk_2y": float(risks[1]),
            "bcr_risk_5y": float(risks[2]),
        }
