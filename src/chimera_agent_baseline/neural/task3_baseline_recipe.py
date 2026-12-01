"""Retrainable comparison model using the deployed Task 3 neural recipe.

The default 114 epochs were selected for the existing deployment. They are a
fixed historical recipe, not an epoch selected by a new outer validation fold.
Every ``fit`` starts from random weights and fits preprocessing only on the
supplied records. No deployed weights or released evaluation labels are read.
Instances can be saved and loaded with ``joblib.dump`` / ``joblib.load``.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from chimera_agent_baseline.baselines.data import MODALITIES_BY_TASK
from chimera_agent_baseline.baselines.models import MultimodalTransformer
from chimera_agent_baseline.evaluation.task3_nested_cv import FixedRecipe, _fixed_epoch_fit, _predict_survival
from chimera_agent_baseline.neural.model import FusionMLP
from chimera_agent_baseline.neural.train import BIN_EDGES_MONTHS, _augment_task3_modality_dropout


@contextmanager
def _cpu_environment(seed: int | None = None) -> Iterator[None]:
    """Limit CPU work to one thread and leave the caller's RNG streams intact."""

    previous_threads = torch.get_num_threads()
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        torch.set_num_threads(1)
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            if seed is not None:
                random.seed(seed)
                np.random.seed(seed)
                # Seed only the CPU generator; no CUDA generators are touched.
                torch.random.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.set_num_threads(previous_threads)


class BaselineTask3:
    """Small, serializable estimator with the existing Task 3 training recipe.

    ``targets`` is an ``[n, 2]`` array with columns ``time_months, event``.
    ``predict`` returns continuous expected months, cumulative risks at
    12/24/60 months, and a concordance score for which larger means earlier
    recurrence. Its month conversion is exactly the deployed conversion.
    Fit and prediction use a single CPU thread. Run independent estimators in
    separate processes when parallelizing: torch thread/RNG controls are global.
    """

    def __init__(self, seed: int = 42, epochs: int = 114):
        if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer within [0, 2**32)")
        if not isinstance(epochs, (int, np.integer)) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        self.seed = int(seed)
        self.epochs = int(epochs)

    def fit(self, records: Sequence[dict[str, Any]], targets: np.ndarray) -> BaselineTask3:
        records = list(records)
        targets = np.asarray(targets, dtype=np.float32)
        if not records or targets.shape != (len(records), 2):
            raise ValueError("fit requires nonempty records and targets with shape [n_records, 2]")
        if not np.all(np.isfinite(targets)) or np.any(targets[:, 0] <= 0):
            raise ValueError("targets must be finite with positive time_months")
        if not np.all(np.isin(targets[:, 1], (0, 1))):
            raise ValueError("event targets must contain only 0 or 1")

        recipe = FixedRecipe(
            hidden_dim=32,
            dropout=0.5,
            pca_components=8,
            learning_rate=1e-3,
            weight_decay=1e-3,
            modality_dropout=0.2,
            epochs=self.epochs,
            gradient_clip_norm=5.0,
        )
        with _cpu_environment(self.seed):
            train_records, train_targets = _augment_task3_modality_dropout(
                records,
                targets,
                probability=recipe.modality_dropout,
                seed=self.seed,
            )
            preprocessor = MultimodalTransformer(
                pca_components=recipe.pca_components,
                modalities=MODALITIES_BY_TASK[3],
            )
            matrix = preprocessor.fit_transform(train_records).astype(np.float32)
            if not np.all(np.isfinite(matrix)):
                raise ValueError("training features contain non-finite values")
            model = FusionMLP(matrix.shape[1], len(BIN_EDGES_MONTHS), recipe.hidden_dim, recipe.dropout)
            _fixed_epoch_fit(
                model,
                matrix,
                train_targets,
                epochs=self.epochs,
                recipe=recipe,
                device=torch.device("cpu"),
            )
            model.eval()
            if not all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters()):
                raise RuntimeError("baseline training produced non-finite model parameters")

        # Commit fitted state only after training succeeds; a failed refit leaves
        # the previous fitted model and transformer together.
        self.preprocessor_ = preprocessor
        self.model_ = model
        self.n_records_fit_ = len(records)
        self.recipe_ = recipe
        self.epoch_source_ = "fixed historical deployment recipe; no new validation-based epoch selection"
        return self

    def predict(self, records: Sequence[dict[str, Any]]) -> dict[str, np.ndarray]:
        if not hasattr(self, "model_"):
            raise RuntimeError("BaselineTask3 must be fitted before prediction")
        records = list(records)
        if not records:
            return {"months": np.empty(0), "risks": np.empty((0, 3)), "score": np.empty(0)}
        with _cpu_environment():
            matrix = self.preprocessor_.transform(records).astype(np.float32)
            if not np.all(np.isfinite(matrix)):
                raise ValueError("prediction features contain non-finite values")
            all_risks, months = _predict_survival(self.model_, matrix, torch.device("cpu"))
        months = months.astype(float)
        return {"months": months, "risks": all_risks[:, :3].astype(float), "score": -months}
