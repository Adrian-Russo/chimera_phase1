"""Regularized survival ranking with compact clinical features and optional PCA.

The ranking objective directly learns which member of a comparable pair should
recur earlier. Censored follow-up times never become recurrence targets. A
training-only Breslow baseline converts the learned score into survival curves
and continuous months for the existing Task 3 output contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from chimera_agent_baseline.baselines.data import MODALITIES_BY_TASK
from chimera_agent_baseline.baselines.models import MultimodalTransformer
from chimera_agent_baseline.neural.compact_survival import (
    FEATURE_NAMES,
    TIME_GRID_MONTHS,
    fit_breslow_baseline,
    numeric_features,
    predict_breslow_survival,
    survival_summary,
)


def _comparable_pairs(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ordered (earlier observed event, later observed follow-up) pairs.

    A later subject may be censored or recurrent. A censored subject cannot be
    the earlier member, and tied times supply no known ordering.
    """

    times, events = targets[:, 0], targets[:, 1]
    return np.nonzero((events[:, None] == 1) & (times[:, None] < times[None, :]))


def _ranking_objective(beta: np.ndarray, differences: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    margins = differences @ beta
    loss = float(np.logaddexp(0.0, -margins).mean()) + 0.5 * alpha * float(beta @ beta)
    gradient = -(differences.T @ expit(-margins)) / len(differences) + alpha * beta
    return loss, gradient


class RankingSurvival:
    """L2 logistic ranking on all comparable training pairs.

    Clinical medians and scaling, optional pooled-embedding PCA, coefficients,
    and the Breslow baseline are fitted solely on ``fit`` inputs. No case ID is
    a model feature. ``alpha`` scales L2 after averaging over comparable pairs.
    ``seed`` is accepted for the common experiment interface; optimization is
    deterministic, and the shared image transformer uses its fixed PCA seed 42.
    """

    def __init__(self, alpha: float = 0.1, pca_components: int = 0, seed: int = 42):
        self.alpha = alpha
        self.pca_components = pca_components
        self.seed = seed

    def fit(self, records: Sequence[dict[str, Any]], targets: np.ndarray) -> RankingSurvival:
        records = list(records)
        targets = np.asarray(targets, dtype=np.float64)
        if not records or targets.shape != (len(records), 2):
            raise ValueError("Expected nonempty records and targets [n_records, 2] containing time, event")
        if not np.isfinite(targets).all() or np.any(targets[:, 0] <= 0):
            raise ValueError("Follow-up times must be positive and finite")
        if not np.isin(targets[:, 1], (0, 1)).all():
            raise ValueError("Event targets must contain only 0 or 1")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if not isinstance(self.pca_components, (int, np.integer)) or self.pca_components < 0:
            raise ValueError("pca_components must be a nonnegative integer")
        if not isinstance(self.seed, (int, np.integer)) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer within [0, 2**32)")
        early, late = _comparable_pairs(targets)
        if not len(early):
            raise ValueError("Ranking requires at least one comparable pair with an earlier observed event")

        with threadpool_limits(limits=1):
            clinical_imputer = SimpleImputer(strategy="median", keep_empty_features=True)
            clinical_scaler = StandardScaler()
            clinical = clinical_imputer.fit_transform(numeric_features(records))
            matrix = clinical_scaler.fit_transform(clinical)
            image_transformer = None
            image_scaler = None
            image_missing_seen = {}
            image_pca_slices = {}
            if self.pca_components:
                image_transformer = MultimodalTransformer(
                    pca_components=int(self.pca_components),
                    include_clinical=False,
                    modalities=MODALITIES_BY_TASK[3],
                )
                images = image_transformer.fit_transform(records)
                offset = 0
                for modality in image_transformer.modalities:
                    pca = image_transformer.pcas_[modality]
                    width = int(pca.n_components_) if pca is not None else 0
                    image_pca_slices[modality] = slice(offset, offset + width)
                    image_missing_seen[modality] = any(not record["features"].get(modality) for record in records)
                    offset += width
                if images.shape[1]:
                    # Standardize PCs so alpha has the same scale for clinical
                    # and imaging coefficients even when raw PC variances differ.
                    image_scaler = StandardScaler()
                    matrix = np.column_stack((matrix, image_scaler.fit_transform(images)))
            if not np.isfinite(matrix).all():
                raise ValueError("Training features contain non-finite values")
            differences = matrix[early] - matrix[late]
            result = minimize(
                _ranking_objective,
                np.zeros(matrix.shape[1]),
                args=(differences, float(self.alpha)),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8},
            )
            if not result.success or not np.isfinite(result.x).all():
                raise RuntimeError(f"Survival ranking optimization failed: {result.message}")
            event_times, log_baseline = fit_breslow_baseline(targets, matrix @ result.x)

        self.clinical_imputer_ = clinical_imputer
        self.clinical_scaler_ = clinical_scaler
        self.image_transformer_ = image_transformer
        self.image_scaler_ = image_scaler
        self.image_missing_seen_ = image_missing_seen
        self.image_pca_slices_ = image_pca_slices
        self.coef_ = result.x
        self.baseline_event_times_ = event_times
        self.log_baseline_cumulative_hazard_ = log_baseline
        self.n_records_fit_ = len(records)
        self.n_comparable_pairs_ = len(early)
        self.n_features_in_ = matrix.shape[1]
        self.clinical_feature_names_ = FEATURE_NAMES
        return self

    def _matrix(self, records: list[dict[str, Any]]) -> np.ndarray:
        clinical = self.clinical_imputer_.transform(numeric_features(records))
        matrix = self.clinical_scaler_.transform(clinical)
        if self.image_transformer_ is not None and self.image_scaler_ is not None:
            images = self.image_transformer_.transform(records)
            # A zero embedding can lie far outside a PCA distribution trained
            # exclusively on present modalities. Such an unseen missing pattern
            # receives the training PC mean (zero after the image scaler), not
            # an extrapolated risk. Missing patterns observed in fit retain their
            # learned representation. Older saved candidates lack these fields
            # and preserve their previous predictions until explicitly refitted.
            for modality, columns in getattr(self, "image_pca_slices_", {}).items():
                if self.image_missing_seen_[modality] or columns.start == columns.stop:
                    continue
                missing = np.asarray([not record["features"].get(modality) for record in records])
                if missing.any():
                    images[missing, columns] = self.image_scaler_.mean_[columns]
            matrix = np.column_stack((matrix, self.image_scaler_.transform(images)))
        if not np.isfinite(matrix).all():
            raise ValueError("Prediction features contain non-finite values")
        return matrix

    def predict(self, records: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
        if not hasattr(self, "coef_"):
            raise RuntimeError("Fit RankingSurvival before prediction")
        records = list(records)
        if not records:
            summary = survival_summary(np.empty((0, len(TIME_GRID_MONTHS))))
            return {**summary, "score": np.empty(0)}
        with threadpool_limits(limits=1):
            score = self._matrix(records) @ self.coef_
            if not np.isfinite(score).all():
                raise ValueError("Non-finite survival ranking scores")
            survival = predict_breslow_survival(self.baseline_event_times_, self.log_baseline_cumulative_hazard_, score)
        return {**survival_summary(survival), "score": score}
