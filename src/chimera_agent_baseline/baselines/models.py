"""Small-data multimodal baselines: PCA fusion, logistic regression, and Cox PH."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_extraction import DictVectorizer
from sklearn.preprocessing import StandardScaler

from chimera_agent_baseline.baselines.data import MODALITIES
from chimera_agent_baseline.baselines.task3_features import extract_task3_features

_DROP_FIELDS = {"case_id", "id", "pid", "task", "note_sections", "notes", "admin", "recent_other"}


def _flat_clinical(record: dict[str, Any]) -> dict[str, float | str]:
    out: dict[str, float | str] = {}
    prompt = record["clinical"]
    is_task3 = prompt.get("task") == 3
    for key, value in prompt.items():
        if key in _DROP_FIELDS or value is None or isinstance(value, (list, dict)):
            continue
        # Task 3 report/DRE prose is converted to the stable typed contract
        # below. Exact-string one-hot encoding does not generalise across sites.
        if is_task3 and key in {"dre", "active_treatment_prior_to_surgery"}:
            continue
        if isinstance(value, bool):
            out[key] = float(value)
        elif isinstance(value, (int, float)):
            out[key] = float(value)
        elif isinstance(value, str) and value.strip():
            out[key] = value.strip()
    if is_task3:
        derived = extract_task3_features(
            prompt,
            record.get("extended_clinical"),
            record.get("features"),
        )
        out.update(derived.as_model_features())
    else:
        out.update(_longitudinal_features(record))
    return out


def _joined_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(_joined_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(_joined_text(item) for item in value)
    return str(value)


def _longitudinal_features(record: dict[str, Any]) -> dict[str, float]:
    """Derive stable, leakage-safe trajectory features from available records.

    Indicators capture management history, progression, adverse pathology,
    and PSA trajectory from clinical text.
    """

    prompt = record.get("clinical") or {}
    extended = record.get("extended_clinical") or {}
    prompt_text = _joined_text(
        {
            "enc_type": prompt.get("enc_type"),
            "notes": prompt.get("notes"),
            "note_sections": prompt.get("note_sections"),
        }
    ).lower()
    pathology = _joined_text(extended.get("pathology_report")).lower()
    previous_notes = extended.get("previous_notes") or []
    if isinstance(previous_notes, str):
        previous_note_count = float(bool(previous_notes.strip()))
    elif isinstance(previous_notes, list):
        previous_note_count = float(len(previous_notes))
    elif isinstance(previous_notes, dict):
        previous_note_count = 1.0
    else:
        previous_note_count = 0.0
    all_text = f"{prompt_text} {pathology} {_joined_text(previous_notes).lower()}"
    psa_trend = extended.get("psa_trend") or []
    psa_values: list[float] = []
    for item in psa_trend:
        try:
            psa_values.append(float(item.get("val")))
        except (AttributeError, TypeError, ValueError):
            continue

    features = {
        "long_prior_pca": float(bool(re.search(r"\bprior (?:prostate cancer|pca) diagnosis\b", all_text))),
        "long_prior_negative_biopsy": float("prior negative biopsy" in all_text),
        "long_surveillance_history": float(bool(re.search(r"\b(?:active )?surveillance\b", all_text))),
        "long_re_evaluation": float("re-evaluation" in prompt_text or "reevaluation" in prompt_text),
        "long_pathology_stable": float(
            bool(re.search(r"\b(?:stable|unchanged).{0,35}(?:grade|gleason|isup|disease)", pathology))
        ),
        "long_pathology_progression": float(
            bool(re.search(r"\b(?:upgrade|upgrading|progression|progressive|increased grade)\b", pathology))
        ),
        "long_cribriform": float("cribriform" in pathology and "no cribriform" not in pathology),
        "long_intraductal": float("intraductal" in pathology and "no intraductal" not in pathology),
        "long_perineural_invasion": float(
            ("perineural invasion" in pathology or re.search(r"\bpni\b", pathology) is not None)
            and "no perineural invasion" not in pathology
        ),
        "long_pathology_timepoints": float(
            len(set(re.findall(r"\b(?:timepoint|specimen|biopsy)\s*(\d+)\b", pathology)))
        ),
        "long_previous_note_count": previous_note_count,
        "long_psa_measurement_count": float(len(psa_values)),
    }
    if psa_values:
        features.update(
            {
                "long_psa_first": psa_values[0],
                "long_psa_last": psa_values[-1],
                "long_psa_delta": psa_values[-1] - psa_values[0],
                "long_psa_range": max(psa_values) - min(psa_values),
                "long_psa_monotonic_fraction": (
                    sum(b >= a for a, b in zip(psa_values, psa_values[1:])) / max(len(psa_values) - 1, 1)
                ),
            }
        )
    return features


def _pool(vectors: list[list[float]], dimension: int) -> np.ndarray:
    if not vectors:
        return np.zeros(dimension * 2 + 2, dtype=np.float32)
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != dimension:
        raise ValueError(f"Expected vectors with dimension {dimension}, got {array.shape}")
    return np.concatenate(
        [array.mean(axis=0), array.max(axis=0), np.asarray([1.0, float(len(array))], dtype=np.float32)]
    )


class MultimodalTransformer(BaseEstimator, TransformerMixin):
    """Vectorise structured fields and reduce pooled frozen embeddings.

    PCA is fitted inside each CV training fold. Missing modalities are encoded
    by explicit presence/count features, avoiding leakage from global fitting.
    """

    dimensions = {"MRI image": 1024, "Biopsy slide": 960, "Prostatectomy slide": 960}

    def __init__(
        self,
        pca_components: int = 16,
        include_clinical: bool = True,
        modalities: tuple[str, ...] = MODALITIES,
    ):
        self.pca_components = pca_components
        self.include_clinical = include_clinical
        self.modalities = modalities

    def fit(self, records: list[dict[str, Any]], y=None):
        if self.include_clinical:
            self.vectorizer_ = DictVectorizer(sparse=False)
            clinical = self.vectorizer_.fit_transform([_flat_clinical(r) for r in records])
            self.clinical_scaler_ = StandardScaler().fit(clinical)
        self.pcas_: dict[str, PCA | None] = {}
        self.embedding_scalers_: dict[str, StandardScaler] = {}
        for modality in self.modalities:
            matrix = np.stack([_pool(r["features"].get(modality) or [], self.dimensions[modality]) for r in records])
            scaler = StandardScaler().fit(matrix)
            scaled = scaler.transform(matrix)
            max_components = min(self.pca_components, len(records) - 1, scaled.shape[1])
            has_variation = bool(np.any(np.var(scaled, axis=0) > 0))
            pca = (
                PCA(n_components=max_components, random_state=42).fit(scaled)
                if max_components > 0 and has_variation
                else None
            )
            self.embedding_scalers_[modality] = scaler
            self.pcas_[modality] = pca
        return self

    def transform(self, records: list[dict[str, Any]]) -> np.ndarray:
        blocks = []
        if self.include_clinical:
            clinical = self.clinical_scaler_.transform(self.vectorizer_.transform([_flat_clinical(r) for r in records]))
            blocks.append(clinical)
        for modality in self.modalities:
            matrix = np.stack([_pool(r["features"].get(modality) or [], self.dimensions[modality]) for r in records])
            scaled = self.embedding_scalers_[modality].transform(matrix)
            pca = self.pcas_[modality]
            blocks.append(pca.transform(scaled) if pca is not None else scaled[:, :0])
        if not blocks:
            raise ValueError("At least one of include_clinical or modalities must be enabled")
        return np.concatenate(blocks, axis=1).astype(np.float64)


def harrell_c_index(times: np.ndarray, events: np.ndarray, risks: np.ndarray) -> float:
    """Harrell's concordance index; larger risk means an earlier event."""
    concordant = 0.0
    comparable = 0
    for i in range(len(times)):
        for j in range(i + 1, len(times)):
            if events[i] and times[i] < times[j]:
                comparable += 1
                concordant += float(risks[i] > risks[j]) + 0.5 * float(risks[i] == risks[j])
            elif events[j] and times[j] < times[i]:
                comparable += 1
                concordant += float(risks[j] > risks[i]) + 0.5 * float(risks[i] == risks[j])
    return float(concordant / comparable) if comparable else float("nan")


class CoxPHModel(BaseEstimator):
    """L2-regularised Cox proportional-hazards model using Breslow ties."""

    def __init__(self, alpha: float = 1.0, max_iter: int = 500):
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, x: np.ndarray, y: np.ndarray):
        times, events = y[:, 0], y[:, 1].astype(bool)
        order = np.argsort(-times)
        xs, es = x[order], events[order]

        def objective(beta: np.ndarray):
            eta = np.clip(xs @ beta, -40, 40)
            exp_eta = np.exp(eta)
            risk_sum = np.cumsum(exp_eta)
            loss = -np.sum(eta[es] - np.log(risk_sum[es])) + 0.5 * self.alpha * np.dot(beta, beta)
            weighted_x = np.cumsum(exp_eta[:, None] * xs, axis=0)
            grad = -np.sum(xs[es] - weighted_x[es] / risk_sum[es, None], axis=0) + self.alpha * beta
            return float(loss), grad

        result = minimize(
            objective,
            np.zeros(x.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        if not result.success:
            raise RuntimeError(f"Cox optimisation failed: {result.message}")
        self.coef_ = result.x
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.coef_
