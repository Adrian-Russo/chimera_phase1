"""Clinical elastic-net Cox candidate with compact or extended report features.

The objective averages the Breslow negative partial likelihood over observed
events before applying ``alpha * (l1_ratio * |beta|_1 +
(1 - l1_ratio) * |beta|_2**2 / 2)``. No image embeddings or case identifiers
are model features. All preprocessing and baseline hazards use fit inputs only.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

from chimera_agent_baseline.neural.compact_survival import (
    FEATURE_NAMES,
    CompactClinicalSurvival,
    fit_breslow_baseline,
    numeric_features,
)


def horizon_ranking_pairs(matrix: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equally weight observable case/control pairs at 12/24/36/60 months.

    Early censoring supplies neither a case nor a control at that horizon.
    Each available horizon contributes equal total weight, regardless of its
    pair count. These are training-only unweighted-AUC surrogate pairs, not IPCW.
    """
    times, events = targets[:, 0], targets[:, 1]
    weights = np.zeros((len(times), len(times)))
    for horizon in (12.0, 24.0, 36.0, 60.0):
        pairs = ((events == 1) & (times <= horizon))[:, None] & (times > horizon)[None, :]
        if pairs.any():
            weights += pairs / pairs.sum()
    early, late = np.nonzero(weights)
    selected = weights[early, late]
    if len(selected):
        selected /= selected.sum()
    return matrix[early] - matrix[late], selected


class ElasticNetClinicalSurvival(CompactClinicalSurvival):
    """Elastic-net Cox regression with an exact nonsmoothed L1 penalty.

    For positive ``l1_ratio``, beta is represented as u-v with u,v >= 0, giving
    a smooth bound-constrained objective solved by L-BFGS-B. At l1_ratio=0,
    beta is optimized directly using the existing clinical ridge formulation.
    Optional ``ranking_weight`` adds the horizon-balanced logistic ranking
    loss over observable 12/24/36/60-month training pairs. The default zero
    exactly preserves the original Cox objective. Inherited prediction uses
    training-only Breslow curves and the 0..150-month restricted mean.
    """

    def __init__(
        self, alpha: float = 1.0, l1_ratio: float = 0.5, max_iter: int = 500,
        feature_set: str = "compact19", ranking_weight: float = 0.0,
    ):
        super().__init__(alpha=alpha, max_iter=max_iter)
        self.l1_ratio = l1_ratio
        self.feature_set = feature_set
        self.ranking_weight = ranking_weight

    def _values(self, records: Sequence[dict[str, Any]]) -> np.ndarray:
        # Image contents and even modality presence are outside this model's
        # contract. Strip them before either shared report extractor is called.
        clinical_records = [
            {
                "clinical": record["clinical"],
                "extended_clinical": record.get("extended_clinical"),
                "features": {},
            }
            for record in records
        ]
        feature_set = getattr(self, "feature_set", "compact19")
        if feature_set == "compact19":
            return numeric_features(clinical_records)
        if feature_set == "report23":
            from chimera_agent_baseline.neural.report_survival_features import report_numeric_features

            return report_numeric_features(clinical_records)
        raise ValueError("feature_set must be 'compact19' or 'report23'")

    def _matrix(self, records: list[dict[str, Any]]) -> np.ndarray:
        values = self._values(records)
        values = np.where(np.isnan(values), self.medians_, values)
        return (values - self.means_) / self.scales_

    def fit(self, records: Sequence[dict[str, Any]], targets: np.ndarray) -> ElasticNetClinicalSurvival:
        records = list(records)
        targets = np.asarray(targets, dtype=np.float64)
        if not records or targets.shape != (len(records), 2):
            raise ValueError("Expected nonempty records and targets [cases, 2] containing time, event")
        if not np.isfinite(targets).all() or np.any(targets[:, 0] <= 0):
            raise ValueError("Follow-up times must be positive and finite")
        if not np.isin(targets[:, 1], (0, 1)).all() or not np.any(targets[:, 1] == 1):
            raise ValueError("Event labels must be binary, with at least one observed event")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if not np.isfinite(self.l1_ratio) or not 0 <= self.l1_ratio <= 1:
            raise ValueError("l1_ratio must be finite and within [0, 1]")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(self.ranking_weight) or self.ranking_weight < 0:
            raise ValueError("ranking_weight must be nonnegative and finite")

        with threadpool_limits(limits=1):
            values = self._values(records)
            feature_names = FEATURE_NAMES
            if self.feature_set == "report23":
                from chimera_agent_baseline.neural.report_survival_features import REPORT_FEATURE_NAMES

                feature_names = REPORT_FEATURE_NAMES
            medians = np.asarray(
                [np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0 for column in values.T]
            )
            values = np.where(np.isnan(values), medians, values)
            means, scales = values.mean(axis=0), values.std(axis=0)
            scales[scales < 1e-12] = 1.0
            matrix = (values - means) / scales
            if not np.isfinite(matrix).all():
                raise ValueError("Training features must be finite after preprocessing")

            times, events = targets[:, 0], targets[:, 1].astype(bool)
            event_times, counts = np.unique(times[events], return_counts=True)
            risk_sets = [np.flatnonzero(times >= time) for time in event_times]
            event_sum = matrix[events].sum(axis=0)
            n_events = int(events.sum())
            l1_penalty = float(self.alpha * self.l1_ratio)
            l2_penalty = float(self.alpha * (1 - self.l1_ratio))
            differences, pair_weights = horizon_ranking_pairs(matrix, targets)

            def smooth_objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
                eta = matrix @ beta
                loss = -float(event_sum @ beta)
                gradient = -event_sum.copy()
                for count, indices in zip(counts, risk_sets, strict=True):
                    denominator = logsumexp(eta[indices])
                    probabilities = np.exp(eta[indices] - denominator)
                    loss += count * denominator
                    gradient += count * (probabilities @ matrix[indices])
                loss = loss / n_events + 0.5 * l2_penalty * float(beta @ beta)
                gradient = gradient / n_events + l2_penalty * beta
                if self.ranking_weight and len(differences):
                    margins = differences @ beta
                    loss += self.ranking_weight * float(pair_weights @ np.logaddexp(0.0, -margins))
                    gradient -= self.ranking_weight * (differences.T @ (pair_weights * expit(-margins)))
                return loss, gradient

            dimension = matrix.shape[1]
            if l1_penalty == 0:
                result = minimize(
                    smooth_objective,
                    np.zeros(dimension),
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-8},
                )
                coefficients = result.x
            else:

                def split_objective(parts: np.ndarray) -> tuple[float, np.ndarray]:
                    beta = parts[:dimension] - parts[dimension:]
                    loss, gradient = smooth_objective(beta)
                    return (
                        loss + l1_penalty * float(parts.sum()),
                        np.concatenate((gradient + l1_penalty, -gradient + l1_penalty)),
                    )

                result = minimize(
                    split_objective,
                    np.zeros(2 * dimension),
                    jac=True,
                    method="L-BFGS-B",
                    bounds=[(0.0, None)] * (2 * dimension),
                    options={"maxiter": self.max_iter, "ftol": 1e-14, "gtol": 1e-9, "maxls": 50},
                )
                coefficients = result.x[:dimension] - result.x[dimension:]
            if not result.success or not np.isfinite(coefficients).all():
                raise RuntimeError(f"Elastic-net Cox optimization failed: {result.message}")

            _, gradient = smooth_objective(coefficients)
            residuals = np.where(
                coefficients == 0,
                np.maximum(np.abs(gradient) - l1_penalty, 0),
                np.abs(gradient + l1_penalty * np.sign(coefficients)),
            )
            event_times, log_baseline = fit_breslow_baseline(targets, matrix @ coefficients)

        # Fit-state commit is kept together so a rejected refit does not pair a
        # previous coefficient vector with a new preprocessor.
        self.medians_ = medians
        self.means_ = means
        self.scales_ = scales
        self.coef_ = coefficients
        self.baseline_event_times_ = event_times
        self.log_baseline_cumulative_hazard_ = log_baseline
        self.baseline_cumulative_hazard_ = np.exp(log_baseline)
        self.feature_names_ = feature_names
        self.n_records_fit_ = len(records)
        self.n_iter_ = int(result.nit)
        self.kkt_violation_ = float(residuals.max())
        self.n_nonzero_coefficients_ = int(np.count_nonzero(coefficients))
        return self

    def predict_one(
        self,
        clinical: dict[str, Any],
        extended_clinical: dict[str, Any] | None = None,
        *,
        event_horizon_months: float,
        event_threshold: float,
    ) -> dict[str, Any]:
        """Return the Task 3 Agent contract using clinical/report inputs only.

        Months are the existing Breslow restricted mean on 0..150 months.
        The event policy must be supplied explicitly by the artifact loader.
        No embedding input, file loading, or evaluation outcome is required.
        """

        horizons = (12.0, 24.0, 60.0)
        horizon = float(event_horizon_months)
        threshold = float(event_threshold)
        if horizon not in horizons:
            raise ValueError("Task 3 event_horizon_months must be 12, 24, or 60")
        if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError("Task 3 event_threshold must be finite and within [0, 1]")
        prediction = self.predict([{"clinical": clinical, "extended_clinical": extended_clinical}])
        risks = prediction["risks"][0]
        probability = float(risks[horizons.index(horizon)])
        return {
            "task": 3,
            "event": int(probability >= threshold),
            "event_probability": probability,
            "event_threshold": threshold,
            "event_horizon_months": horizon,
            "months_to_recurrence": float(prediction["months"][0]),
            "bcr_risk_1y": float(risks[0]),
            "bcr_risk_2y": float(risks[1]),
            "bcr_risk_5y": float(risks[2]),
        }
