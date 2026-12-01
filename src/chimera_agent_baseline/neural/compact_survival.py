"""Compact clinical Cox candidate with training-only Breslow calibration.

This is an independent experimental predictor; it does not change the deployed
neural artifacts. Unknown findings stay missing until training-fold imputation.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from chimera_agent_baseline.baselines.task3_features import extract_task3_features

TIME_GRID_MONTHS = np.arange(151, dtype=np.float64)
RISK_HORIZONS_MONTHS = np.asarray([12.0, 24.0, 60.0])
FEATURE_NAMES = (
    "age",
    "log1p_psa",
    "surgical_grade_group",
    "surgical_pt_stage",
    "positive_margin",
    "extraprostatic_extension",
    "seminal_vesicle_invasion",
    "lymphovascular_invasion",
    "positive_nodes",
    "nodes_assessed",
    "biopsy_max_grade_group",
    "biopsy_cribriform",
    "biopsy_intraductal",
    "biopsy_perineural_invasion",
    "clinical_t_stage",
    "prior_treatment",
    "surgical_report_available",
    "biopsy_report_available",
    "log1p_psa_density",
)


def _number(value: Any) -> float:
    if value is None or isinstance(value, bool):
        return float("nan")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return value if np.isfinite(value) else float("nan")


def _log_nonnegative(value: Any) -> float:
    value = _number(value)
    return float(np.log1p(value)) if value >= 0 else float("nan")


def _binary(value: str, positive: str, negative: str) -> float:
    return 1.0 if value == positive else 0.0 if value == negative else float("nan")


def _stage(value: str) -> float:
    """Ordinal stage with pT3a and pT3b kept distinct; unknown remains missing."""
    match = re.fullmatch(r"[pc]T([0-4])([a-c]?)", value, flags=re.IGNORECASE)
    if match is None:
        return float("nan")
    main, suffix = int(match.group(1)), match.group(2).lower()
    return float(main + (0.5 if main == 3 and suffix == "b" else 0.0))


def numeric_features(records: list[dict[str, Any]]) -> np.ndarray:
    """Return 19 fixed clinical columns, using NaN for unreported findings.

    No target, identifier, embedding, or cohort-wide statistic is used here.
    Callers must fit any imputer/scaler solely on their training records.
    """
    rows = []
    for record in records:
        prompt = record["clinical"]
        derived = extract_task3_features(prompt, record.get("extended_clinical"), record.get("features"))
        grade_group = derived.surgical_grade_group_reported
        if grade_group is None:
            grade_group = derived.surgical_grade_group_derived
        rows.append(
            [
                _number(prompt.get("age")),
                _log_nonnegative(prompt.get("psa")),
                _number(grade_group),
                _stage(derived.surgical_pt_stage),
                _binary(derived.surgical_margin, "positive", "negative"),
                _binary(derived.extraprostatic_extension, "present", "absent"),
                _binary(derived.seminal_vesicle_invasion, "present", "absent"),
                _binary(derived.lymphovascular_invasion, "present", "absent"),
                _binary(derived.nodal_status, "positive", "negative"),
                (
                    1.0
                    if derived.nodal_status in {"positive", "negative"}
                    else 0.0
                    if derived.nodal_status == "not_assessed"
                    else float("nan")
                ),
                _number(derived.biopsy_max_grade_group),
                _binary(derived.biopsy_cribriform, "present", "absent"),
                _binary(derived.biopsy_intraductal, "present", "absent"),
                _binary(derived.biopsy_perineural_invasion, "present", "absent"),
                _stage(derived.clinical_t_stage),
                _binary(derived.prior_treatment_status, "reported", "none"),
                float(derived.surgical_report_available),
                float(derived.biopsy_report_available),
                _log_nonnegative(derived.psa_density_ng_ml_cc),
            ]
        )
    return np.asarray(rows, dtype=np.float64).reshape(len(records), len(FEATURE_NAMES))


def survival_summary(survival: np.ndarray) -> dict[str, np.ndarray]:
    """Summarize curves on integer months 0..150 with a 150-month tail cap.

    Months approximate E[min(T, 150)] by trapezoidal integration on this fixed
    grid. The remaining survival mass is capped at 150, not extrapolated.
    """
    survival = np.asarray(survival, dtype=np.float64)
    if survival.ndim != 2 or survival.shape[1] != len(TIME_GRID_MONTHS):
        raise ValueError("Expected survival [cases, 151] on the 0..150 month grid")
    if not np.isfinite(survival).all() or np.any((survival < 0) | (survival > 1)):
        raise ValueError("Survival probabilities must be finite and within [0, 1]")
    if np.any(np.diff(survival, axis=1) > 1e-10):
        raise ValueError("Survival probabilities must be nonincreasing")
    months = ((survival[:, :-1] + survival[:, 1:]) * 0.5).sum(axis=1)
    return {
        "months": months,
        "risks": 1.0 - survival[:, RISK_HORIZONS_MONTHS.astype(int)],
        "survival": survival,
        "time_grid": TIME_GRID_MONTHS.copy(),
    }


def fit_breslow_baseline(targets: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit event times and log cumulative baseline hazard on training rows only.

    ``score`` is a Cox log-relative-hazard prediction from those training rows.
    Reuse this for a nonlinear Cox candidate without consulting held-out labels.
    """
    targets = np.asarray(targets, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if score.ndim != 1 or targets.shape != (len(score), 2):
        raise ValueError("Expected targets [cases, 2] and log-relative-hazard score [cases]")
    if not np.isfinite(targets).all() or not np.isfinite(score).all() or np.any(targets[:, 0] <= 0):
        raise ValueError("Breslow calibration requires finite scores and positive finite times")
    if not np.isin(targets[:, 1], [0, 1]).all() or not np.any(targets[:, 1] == 1):
        raise ValueError("Breslow calibration requires binary events and at least one event")
    times, events = targets[:, 0], targets[:, 1].astype(bool)
    event_times, counts = np.unique(times[events], return_counts=True)
    log_increments = np.asarray(
        [np.log(count) - logsumexp(score[times >= time]) for time, count in zip(event_times, counts, strict=True)]
    )
    return event_times, np.logaddexp.accumulate(log_increments)


def predict_breslow_survival(
    event_times: np.ndarray, log_cumulative_hazard: np.ndarray, score: np.ndarray
) -> np.ndarray:
    """Evaluate a fitted Cox baseline at 0..150 months for new log-risk scores."""
    event_times = np.asarray(event_times, dtype=np.float64)
    log_cumulative_hazard = np.asarray(log_cumulative_hazard, dtype=np.float64)
    score = np.asarray(score, dtype=np.float64)
    if (
        event_times.ndim != 1
        or not len(event_times)
        or log_cumulative_hazard.shape != event_times.shape
        or score.ndim != 1
    ):
        raise ValueError("Expected nonempty baseline event times/hazards and one-dimensional scores")
    if not all(np.isfinite(value).all() for value in (event_times, log_cumulative_hazard, score)):
        raise ValueError("Baseline event times, log hazards, and scores must be finite")
    if np.any(np.diff(event_times) <= 0) or np.any(np.diff(log_cumulative_hazard) < 0):
        raise ValueError("Baseline times must increase and cumulative hazards must not decrease")
    indices = np.searchsorted(event_times, TIME_GRID_MONTHS, side="right") - 1
    log_baseline = np.full(len(TIME_GRID_MONTHS), -np.inf)
    observed = indices >= 0
    log_baseline[observed] = log_cumulative_hazard[indices[observed]]
    cumulative_hazard = np.exp(np.minimum(score[:, None] + log_baseline[None, :], 700.0))
    return np.exp(-cumulative_hazard)


class CompactClinicalSurvival:
    """L2 Cox regression with Breslow ties and training-only baseline hazards.

    The negative partial likelihood is divided by the number of events before
    adding ``alpha / 2 * ||beta||²``. Larger alpha means stronger shrinkage.
    Censored cases contribute to risk sets only, never event counts.
    """

    def __init__(self, alpha: float = 1.0, max_iter: int = 500):
        self.alpha = alpha
        self.max_iter = max_iter

    def _matrix(self, records: list[dict[str, Any]]) -> np.ndarray:
        values = numeric_features(records)
        values = np.where(np.isnan(values), self.medians_, values)
        return (values - self.means_) / self.scales_

    def fit(self, records: list[dict[str, Any]], targets: np.ndarray) -> CompactClinicalSurvival:
        targets = np.asarray(targets, dtype=np.float64)
        if targets.shape != (len(records), 2) or not len(records):
            raise ValueError("Expected nonempty records and targets [cases, 2] containing time, event")
        if not np.isfinite(targets).all() or np.any(targets[:, 0] <= 0):
            raise ValueError("Follow-up times must be positive and finite")
        if not np.isin(targets[:, 1], [0, 1]).all() or not np.any(targets[:, 1] == 1):
            raise ValueError("Event labels must be binary, with at least one observed event")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        values = numeric_features(records)
        self.medians_ = np.asarray(
            [np.median(column[np.isfinite(column)]) if np.isfinite(column).any() else 0.0 for column in values.T]
        )
        values = np.where(np.isnan(values), self.medians_, values)
        self.means_ = values.mean(axis=0)
        self.scales_ = values.std(axis=0)
        self.scales_[self.scales_ < 1e-12] = 1.0
        matrix = (values - self.means_) / self.scales_
        times, events = targets[:, 0], targets[:, 1].astype(bool)
        event_times, counts = np.unique(times[events], return_counts=True)
        risk_sets = [np.flatnonzero(times >= time) for time in event_times]
        event_sum = matrix[events].sum(axis=0)
        number_events = int(events.sum())

        def objective(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = matrix @ beta
            loss = -float(event_sum @ beta)
            gradient = -event_sum.copy()
            for count, indices in zip(counts, risk_sets, strict=True):
                log_denominator = logsumexp(eta[indices])
                weights = np.exp(eta[indices] - log_denominator)
                loss += count * log_denominator
                gradient += count * (weights @ matrix[indices])
            return (
                loss / number_events + 0.5 * self.alpha * float(beta @ beta),
                gradient / number_events + self.alpha * beta,
            )

        result = minimize(
            objective,
            np.zeros(matrix.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-8},
        )
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Compact Cox optimization failed: {result.message}")
        self.coef_ = result.x
        self.baseline_event_times_, self.log_baseline_cumulative_hazard_ = fit_breslow_baseline(
            targets, matrix @ self.coef_
        )
        self.baseline_cumulative_hazard_ = np.exp(self.log_baseline_cumulative_hazard_)
        self.feature_names_ = FEATURE_NAMES
        return self

    def predict(self, records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        if not hasattr(self, "coef_"):
            raise RuntimeError("Fit the compact survival predictor before prediction")
        score = self._matrix(records) @ self.coef_
        if not np.isfinite(score).all():
            raise ValueError("Non-finite clinical risk scores")
        summary = survival_summary(
            predict_breslow_survival(self.baseline_event_times_, self.log_baseline_cumulative_hazard_, score)
        )
        return {**summary, "score": score}
