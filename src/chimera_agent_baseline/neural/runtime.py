"""Load trained predictor artifacts and produce compact tool results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from chimera_agent_baseline.baselines.data import MODALITIES_BY_TASK
from chimera_agent_baseline.neural.model import FusionMLP, hazards_to_expected_time, hazards_to_risks


def _task3_event_policy(metadata: dict[str, Any], edges: np.ndarray) -> tuple[float, float, int]:
    """Return an explicitly saved Task-3 event policy or fail closed.

    A survival artifact without these fields cannot safely infer an event
    label: defaulting to the final 120-month bin made the legacy artifact
    classify every released case as an event.
    """

    required = ("event_horizon_months", "event_threshold")
    missing = [name for name in required if name not in metadata]
    if missing:
        raise ValueError(f"Task 3 metadata must explicitly define {', '.join(missing)}")

    event_horizon_months = float(metadata["event_horizon_months"])
    if not np.isfinite(event_horizon_months) or event_horizon_months <= 0.0:
        raise ValueError("Task 3 metadata event_horizon_months must be positive and finite")
    horizon_matches = np.flatnonzero(np.isclose(edges, event_horizon_months, rtol=0.0, atol=1e-6))
    if len(horizon_matches) != 1:
        raise ValueError("Task 3 metadata event_horizon_months must match one saved risk bin")

    event_threshold = float(metadata["event_threshold"])
    if not np.isfinite(event_threshold) or not 0.0 <= event_threshold <= 1.0:
        raise ValueError("Task 3 metadata event_threshold must be finite and within [0, 1]")
    return event_horizon_months, event_threshold, int(horizon_matches[0])


class NeuralPredictor:
    def __init__(self, artifact_dir: str | Path):
        artifact_dir = Path(artifact_dir)
        self.metadata = json.loads((artifact_dir / "metadata.json").read_text())
        task = int(self.metadata["task"])
        if task == 3:
            _task3_event_policy(self.metadata, np.asarray(self.metadata["bin_edges_months"], dtype=float))
        self.modalities = tuple(self.metadata.get("modalities", MODALITIES_BY_TASK[task]))
        predictor_type = self.metadata.get("predictor_type", "fusion_mlp")
        if predictor_type == "task3_elastic_net_cox_v1":
            from chimera_agent_baseline.neural.elastic_net_survival import ElasticNetClinicalSurvival

            if task != 3 or self.modalities:
                raise ValueError("Clinical Elastic-net Cox requires Task 3 and empty modalities")
            if tuple(self.metadata["bin_edges_months"]) != (12.0, 24.0, 60.0):
                raise ValueError("Clinical Elastic-net Cox risk bins must be 12, 24, and 60 months")
            self.clinical_predictor = joblib.load(artifact_dir / "model.joblib")
            if not isinstance(self.clinical_predictor, ElasticNetClinicalSurvival):
                raise ValueError("Expected an ElasticNetClinicalSurvival in model.joblib")
            return
        if predictor_type == "score_survival_ensemble_v1":
            from chimera_agent_baseline.neural.score_survival_ensemble import (
                RISK_HORIZONS_MONTHS,
                ScoreSurvivalEnsemble,
            )

            if task != 3:
                raise ValueError("Score survival ensemble artifacts support only Task 3")
            if tuple(self.metadata["bin_edges_months"]) != RISK_HORIZONS_MONTHS:
                raise ValueError("Score survival ensemble risk bins must be 12, 24, and 60 months")
            self.preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
            if not isinstance(self.preprocessor, ScoreSurvivalEnsemble):
                raise ValueError("Expected a ScoreSurvivalEnsemble in preprocessor.joblib")
            return
        if predictor_type != "fusion_mlp":
            raise ValueError(f"Unsupported predictor_type: {predictor_type}")
        self.preprocessor = joblib.load(artifact_dir / "preprocessor.joblib")
        checkpoint = torch.load(artifact_dir / "model.pt", map_location="cpu", weights_only=True)
        self.model = FusionMLP(
            input_dim=int(self.metadata["input_dim"]),
            output_dim=int(self.metadata["output_dim"]),
            hidden_dim=int(self.metadata["hidden_dim"]),
            dropout=float(self.metadata["dropout"]),
        )
        self.model.load_state_dict(checkpoint)
        self.model.eval()

    def predict(
        self,
        clinical: dict[str, Any],
        features: dict[str, list[list[float]]],
        extended_clinical: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.metadata.get("predictor_type") == "task3_elastic_net_cox_v1":
            horizon, threshold, _ = _task3_event_policy(
                self.metadata, np.asarray(self.metadata["bin_edges_months"], dtype=float)
            )
            return self.clinical_predictor.predict_one(
                clinical,
                extended_clinical,
                event_horizon_months=horizon,
                event_threshold=threshold,
            )
        features = self.filter_features(features)
        if self.metadata.get("predictor_type") == "score_survival_ensemble_v1":
            horizon, threshold, _ = _task3_event_policy(
                self.metadata, np.asarray(self.metadata["bin_edges_months"], dtype=float)
            )
            return self.preprocessor.predict_one(
                clinical,
                features,
                extended_clinical,
                event_horizon_months=horizon,
                event_threshold=threshold,
            )
        record = {
            "clinical": clinical,
            "extended_clinical": extended_clinical or {},
            "features": features,
        }
        matrix = self.preprocessor.transform([record]).astype(np.float32)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(matrix))

        task = int(self.metadata["task"])
        if task in (1, 2):
            biases = self.metadata.get("class_logit_bias") or [0.0] * logits.shape[-1]
            adjusted_logits = logits + torch.tensor(biases, dtype=logits.dtype)
            probabilities = torch.softmax(adjusted_logits, dim=-1)[0].cpu().numpy()
            classes = self.metadata["classes"]
            best = int(np.argmax(probabilities))
            return {
                "task": task,
                "label": classes[best],
                "confidence": float(probabilities[best]),
                "probabilities": {label: float(probabilities[i]) for i, label in enumerate(classes)},
            }

        edges = np.asarray(self.metadata["bin_edges_months"], dtype=float)
        edge_tensor = torch.as_tensor(edges, dtype=logits.dtype)
        risks = hazards_to_risks(logits)[0].cpu().numpy()
        months = float(hazards_to_expected_time(logits, edge_tensor)[0].cpu())
        if not np.all(np.isfinite(risks)) or not np.isfinite(months):
            raise RuntimeError("Task 3 predictor produced a non-finite survival estimate")
        if np.any(np.diff(risks) < -1e-7) or np.any((risks < 0.0) | (risks > 1.0)):
            raise RuntimeError("Task 3 predictor produced invalid cumulative risks")

        def risk_at(month: float) -> float:
            index = int(np.searchsorted(edges, month, side="left"))
            if index >= len(edges):
                raise ValueError(f"Task 3 predictor has no survival bin covering {month} months")
            return float(risks[index])

        event_horizon_months, event_threshold, horizon_index = _task3_event_policy(self.metadata, edges)
        event_probability = float(risks[horizon_index])
        return {
            "task": 3,
            "event": int(event_probability >= event_threshold),
            "event_probability": event_probability,
            "event_threshold": event_threshold,
            "event_horizon_months": event_horizon_months,
            "months_to_recurrence": months,
            # Internal diagnostics only; the live GC socket remains event/time.
            "bcr_risk_1y": risk_at(12.0),
            "bcr_risk_2y": risk_at(24.0),
            "bcr_risk_5y": risk_at(60.0),
        }

    def filter_features(self, features: dict[str, list[list[float]]]) -> dict[str, list[list[float]]]:
        """Keep only modalities permitted by the saved task contract."""

        return {name: features.get(name) or [] for name in self.modalities}
