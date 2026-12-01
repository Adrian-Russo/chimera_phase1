"""A shallow Poisson boosting model for piecewise exponential survival.

Each subject contributes every observed person-month, including a partially
observed final interval. Events beyond the prediction horizon are treated as
administrative censoring at that horizon. This module only defines a candidate
estimator; fitting it does not change any deployed prediction artifacts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted

from chimera_agent_baseline.neural.compact_survival import TIME_GRID_MONTHS, numeric_features

BIN_EDGES_MONTHS = np.asarray([0.0, 12.0, 24.0, 36.0, 60.0, 120.0, 150.0])
RISK_HORIZONS_MONTHS = np.asarray([12.0, 24.0, 60.0])


def _target_arrays(targets: Any) -> tuple[np.ndarray, np.ndarray]:
    """Accept the experiment matrix or the training loader's label dictionaries."""
    if isinstance(targets, np.ndarray):
        values = np.asarray(targets, dtype=float)
    else:
        rows = list(targets)
        values = np.asarray(
            [[row["time"], row["event"]] if isinstance(row, dict) else row for row in rows],
            dtype=float,
        )
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("targets must be a nonempty (n, 2) matrix of time and event")
    times, events = values[:, 0], values[:, 1]
    if not np.all(np.isfinite(times)) or np.any(times <= 0):
        raise ValueError("survival times must be positive and finite")
    if not np.all(np.isin(events, [0, 1])):
        raise ValueError("survival events must be 0 or 1")
    return times, events


def expand_person_period(
    features: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return interval features, event rates, and exposure weights.

    Intervals are (left, right], so an event exactly at 12 months belongs to
    the first interval. The weighted Poisson objective for event / exposure
    is equivalent, up to a parameter-independent term, to the exponential
    survival likelihood ``exposure * rate - event * log(rate)``.
    """
    features = np.asarray(features, dtype=float)
    times, events = _target_arrays(np.column_stack((times, events)))
    if features.ndim != 2 or len(features) != len(times):
        raise ValueError("features and targets must have the same number of rows")
    if np.any(np.isinf(features)):
        raise ValueError("features may contain missing values, but not infinity")

    left = BIN_EDGES_MONTHS[:-1]
    widths = np.diff(BIN_EDGES_MONTHS)
    exposure = np.clip(times[:, None] - left, 0.0, widths)
    subjects, bins = np.nonzero(exposure > 0)
    weights = exposure[subjects, bins]
    event_bins = np.searchsorted(BIN_EDGES_MONTHS[1:], times, side="left")
    counts = (
        (events[subjects] == 1) & (bins == event_bins[subjects]) & (times[subjects] <= BIN_EDGES_MONTHS[-1])
    ).astype(float)
    expanded = np.column_stack((features[subjects], bins.astype(float)))
    return expanded, counts / weights, weights


class PiecewiseSurvival(BaseEstimator):
    """Regularized nonlinear survival model using compact clinical features."""

    def __init__(
        self,
        *,
        seed: int = 42,
        max_leaf_nodes: int = 3,
        l2_regularization: float = 10.0,
        min_samples_leaf: int = 10,
        max_iter: int = 100,
        learning_rate: float = 0.03,
    ) -> None:
        self.seed = seed
        self.max_leaf_nodes = max_leaf_nodes
        self.l2_regularization = l2_regularization
        self.min_samples_leaf = min_samples_leaf
        self.max_iter = max_iter
        self.learning_rate = learning_rate

    def fit(self, records: Sequence[dict[str, Any]], targets: Any) -> PiecewiseSurvival:
        """Fit from training records and (time, event) targets only."""
        times, events = _target_arrays(targets)
        features = self._features(records)
        self.n_features_in_ = features.shape[1]
        # Entirely unreported columns cannot learn a split. Removing them also
        # avoids empty-column binning failures in some sklearn versions.
        self.observed_features_ = np.any(~np.isnan(features), axis=0)
        expanded, rates, exposures = expand_person_period(features[:, self.observed_features_], times, events)
        self.model_ = None
        if np.any(rates > 0):
            self.model_ = HistGradientBoostingRegressor(
                loss="poisson",
                max_leaf_nodes=self.max_leaf_nodes,
                max_iter=self.max_iter,
                learning_rate=self.learning_rate,
                l2_regularization=self.l2_regularization,
                min_samples_leaf=self.min_samples_leaf,
                early_stopping=False,
                random_state=self.seed,
            )
            self.model_.fit(expanded, rates, sample_weight=exposures)
        return self

    @staticmethod
    def _features(records: Sequence[dict[str, Any]]) -> np.ndarray:
        return numeric_features(list(records))

    def predict(self, records: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
        """Return restricted mean time, three cumulative risks, and survival.

        Months integrate the piecewise exponential curve exactly from 0 to
        150, rather than replacing censoring times with recurrence labels.
        Higher ``score`` denotes earlier expected recurrence.
        """
        check_is_fitted(self, attributes=["n_features_in_", "model_"])
        n_records = len(records)
        grid = np.asarray(TIME_GRID_MONTHS, dtype=float)
        if not n_records:
            return {
                "months": np.empty(0),
                "risks": np.empty((0, 3)),
                "score": np.empty(0),
                "survival": np.empty((0, len(grid))),
            }
        features = self._features(records)
        if features.shape != (n_records, self.n_features_in_):
            raise ValueError("prediction features do not match the fitted feature dimension")
        features = features[:, self.observed_features_]
        n_bins = len(BIN_EDGES_MONTHS) - 1
        if self.model_ is None:
            rates = np.zeros((n_records, n_bins))
        else:
            expanded = np.column_stack((np.repeat(features, n_bins, axis=0), np.tile(np.arange(n_bins), n_records)))
            rates = self.model_.predict(expanded).reshape(n_records, n_bins)
            if not np.all(np.isfinite(rates)) or np.any(rates < 0):
                raise ValueError("predicted hazard rates must be finite and nonnegative")

        left = BIN_EDGES_MONTHS[:-1]
        widths = np.diff(BIN_EDGES_MONTHS)
        grid_exposures = np.clip(grid[:, None] - left, 0.0, widths)
        survival = np.exp(-(rates @ grid_exposures.T))
        horizon_exposures = np.clip(RISK_HORIZONS_MONTHS[:, None] - left, 0.0, widths)
        risks = -np.expm1(-(rates @ horizon_exposures.T))

        interval_hazards = rates * widths
        survival_at_left = np.exp(-np.column_stack((np.zeros(n_records), np.cumsum(interval_hazards, axis=1)[:, :-1])))
        interval_integrals = np.broadcast_to(widths, rates.shape).copy()
        np.divide(-np.expm1(-interval_hazards), rates, out=interval_integrals, where=rates > 0)
        months = np.sum(survival_at_left * interval_integrals, axis=1)
        return {"months": months, "risks": risks, "score": -months, "survival": survival}
