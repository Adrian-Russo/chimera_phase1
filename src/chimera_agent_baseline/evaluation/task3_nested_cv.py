"""Nested, leakage-aware evaluation for the fixed Task 3 neural recipe.

This module deliberately does not train or replace a deployment artifact.  It
uses an event-stratified outer cross-validation loop for evaluation and a
separate inner holdout for checkpoint and event-policy selection.  The outer
validation labels are read only after the fold model and policy are fixed.

The default hyperparameters match the deployed Task 3 recipe.  They are inputs
to this evaluator, not candidates searched by it.  Because those defaults were
previously explored on the released cohort, results on that same cohort remain
development estimates; a clean external cohort is still required for a
confirmatory performance claim.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from chimera_agent_baseline.baselines.data import MODALITIES_BY_TASK, load_task_records
from chimera_agent_baseline.baselines.models import MultimodalTransformer, harrell_c_index
from chimera_agent_baseline.neural.model import (
    FusionMLP,
    discrete_hazard_loss,
    hazards_to_expected_time,
    hazards_to_risks,
)
from chimera_agent_baseline.neural.train import (
    BIN_EDGES_MONTHS,
    _augment_task3_modality_dropout,
    _comparable_time_dependent_auc,
    _optimise_event_policy,
)


@dataclass(frozen=True)
class FixedRecipe:
    """Predeclared Task 3 model and optimisation settings."""

    hidden_dim: int = 32
    dropout: float = 0.5
    pca_components: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    modality_dropout: float = 0.2
    epochs: int = 500
    patience: int = 50
    gradient_clip_norm: float = 5.0


@dataclass(frozen=True)
class NestedFold:
    """Indices and independent random seeds for one nested outer fold."""

    outer_fold: int
    outer_train: tuple[int, ...]
    outer_validation: tuple[int, ...]
    inner_train: tuple[int, ...]
    inner_validation: tuple[int, ...]
    inner_split_seed: int
    inner_fit_seed: int
    inner_dropout_seed: int
    outer_fit_seed: int
    outer_dropout_seed: int


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _count_comparable_pairs(times: np.ndarray, events: np.ndarray) -> int:
    comparable = 0
    for left in range(len(times)):
        for right in range(left + 1, len(times)):
            if (events[left] and times[left] < times[right]) or (events[right] and times[right] < times[left]):
                comparable += 1
    return comparable


def build_nested_folds(
    case_ids: Sequence[str],
    times: np.ndarray,
    events: np.ndarray,
    *,
    outer_folds: int = 5,
    inner_validation_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[list[NestedFold], dict[str, Any]]:
    """Build deterministic event-stratified outer folds and inner holdouts."""

    case_ids = [str(case_id) for case_id in case_ids]
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    if len(case_ids) != len(times) or len(case_ids) != len(events):
        raise ValueError("case IDs, times, and events must have equal length")
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("Task 3 case IDs must be unique")
    if not np.all(np.isfinite(times)) or np.any(times <= 0.0):
        raise ValueError("Task 3 times must be positive and finite")
    if not np.all(np.isin(events, (0, 1))):
        raise ValueError("Task 3 events must contain only 0 and 1")
    if outer_folds != 5:
        raise ValueError("this evaluator requires exactly five outer folds")
    if not 0.0 < inner_validation_fraction < 1.0:
        raise ValueError("inner validation fraction must be strictly between 0 and 1")
    counts = np.bincount(events, minlength=2)
    if np.any(counts < outer_folds):
        raise ValueError(
            "five-fold event stratification requires at least five events and five censored cases; "
            f"got {counts.tolist()}"
        )

    splitter = StratifiedKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    folds: list[NestedFold] = []
    manifest_folds: list[dict[str, Any]] = []
    for outer_fold, (outer_train, outer_validation) in enumerate(
        splitter.split(np.zeros(len(events)), events),
        start=1,
    ):
        inner_split_seed = seed + 10_000 + outer_fold
        inner_splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=inner_validation_fraction,
            random_state=inner_split_seed,
        )
        inner_train_relative, inner_validation_relative = next(
            inner_splitter.split(np.zeros(len(outer_train)), events[outer_train])
        )
        inner_train = outer_train[inner_train_relative]
        inner_validation = outer_train[inner_validation_relative]
        fold = NestedFold(
            outer_fold=outer_fold,
            outer_train=tuple(int(index) for index in outer_train),
            outer_validation=tuple(int(index) for index in outer_validation),
            inner_train=tuple(int(index) for index in inner_train),
            inner_validation=tuple(int(index) for index in inner_validation),
            inner_split_seed=inner_split_seed,
            inner_fit_seed=seed + 20_000 + outer_fold,
            inner_dropout_seed=seed + 30_000 + outer_fold,
            outer_fit_seed=seed + 40_000 + outer_fold,
            outer_dropout_seed=seed + 50_000 + outer_fold,
        )
        _assert_fold_isolation(fold)
        folds.append(fold)
        manifest_folds.append(
            {
                "outer_fold": outer_fold,
                "outer_train_ids": [case_ids[index] for index in fold.outer_train],
                "outer_validation_ids": [case_ids[index] for index in fold.outer_validation],
                "inner_train_ids": [case_ids[index] for index in fold.inner_train],
                "inner_validation_ids": [case_ids[index] for index in fold.inner_validation],
                "seeds": {
                    "inner_split": fold.inner_split_seed,
                    "inner_fit": fold.inner_fit_seed,
                    "inner_modality_dropout": fold.inner_dropout_seed,
                    "outer_fit": fold.outer_fit_seed,
                    "outer_modality_dropout": fold.outer_dropout_seed,
                },
                "counts": {
                    "outer_train": len(fold.outer_train),
                    "outer_validation": len(fold.outer_validation),
                    "outer_validation_events": int(events[list(fold.outer_validation)].sum()),
                    "inner_train": len(fold.inner_train),
                    "inner_validation": len(fold.inner_validation),
                    "inner_validation_events": int(events[list(fold.inner_validation)].sum()),
                },
            }
        )

    validation_indices = [index for fold in folds for index in fold.outer_validation]
    if sorted(validation_indices) != list(range(len(case_ids))):
        raise RuntimeError("outer folds must validate every case exactly once")
    reference_rows = [
        {"case_id": case_id, "time_months": float(time), "event": int(event)}
        for case_id, time, event in zip(case_ids, times, events, strict=True)
    ]
    reference_sha256 = hashlib.sha256(
        json.dumps(reference_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "task3_nested_event_stratified_5fold",
        "seed": seed,
        "outer_folds": outer_folds,
        "inner_validation_fraction": inner_validation_fraction,
        "n_cases": len(case_ids),
        "events": int(events.sum()),
        "censored": int(len(events) - events.sum()),
        "reference_sha256": reference_sha256,
        "folds": manifest_folds,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return folds, manifest


def _assert_fold_isolation(fold: NestedFold) -> None:
    outer_train = set(fold.outer_train)
    outer_validation = set(fold.outer_validation)
    inner_train = set(fold.inner_train)
    inner_validation = set(fold.inner_validation)
    if outer_train & outer_validation:
        raise RuntimeError(f"outer fold {fold.outer_fold} has train/validation overlap")
    if inner_train & inner_validation:
        raise RuntimeError(f"outer fold {fold.outer_fold} has inner train/validation overlap")
    if inner_train | inner_validation != outer_train:
        raise RuntimeError(f"outer fold {fold.outer_fold} inner split does not partition outer training data")
    if (inner_train | inner_validation) & outer_validation:
        raise RuntimeError(f"outer fold {fold.outer_fold} exposes outer validation cases to inner selection")


def _fixed_epoch_fit(
    model: FusionMLP,
    matrix: np.ndarray,
    targets: np.ndarray,
    *,
    epochs: int,
    recipe: FixedRecipe,
    device: torch.device,
) -> None:
    """Fit on an outer-training partition after the epoch is fixed."""

    model.to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=recipe.learning_rate,
        weight_decay=recipe.weight_decay,
    )
    train_x = torch.from_numpy(matrix.astype(np.float32)).to(device)
    train_times = torch.from_numpy(targets[:, 0].astype(np.float32)).to(device)
    train_events = torch.from_numpy(targets[:, 1].astype(np.int64)).to(device)
    edges = torch.from_numpy(BIN_EDGES_MONTHS).to(device)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(train_x)
        loss = discrete_hazard_loss(logits, train_times, train_events, edges)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.gradient_clip_norm)
        optimizer.step()


def _fit_with_inner_early_stopping(
    model: FusionMLP,
    train_matrix: np.ndarray,
    train_targets: np.ndarray,
    validation_matrix: np.ndarray,
    validation_targets: np.ndarray,
    *,
    recipe: FixedRecipe,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int]:
    """Select a checkpoint using inner data; outer labels are not accepted."""

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=recipe.learning_rate,
        weight_decay=recipe.weight_decay,
    )
    train_x = torch.from_numpy(train_matrix.astype(np.float32)).to(device)
    train_times = torch.from_numpy(train_targets[:, 0].astype(np.float32)).to(device)
    train_events = torch.from_numpy(train_targets[:, 1].astype(np.int64)).to(device)
    validation_x = torch.from_numpy(validation_matrix.astype(np.float32)).to(device)
    validation_times = torch.from_numpy(validation_targets[:, 0].astype(np.float32)).to(device)
    validation_events = torch.from_numpy(validation_targets[:, 1].astype(np.int64)).to(device)
    edges = torch.from_numpy(BIN_EDGES_MONTHS).to(device)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch = 0
    stale = 0

    for epoch in range(1, recipe.epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train_x)
        loss = discrete_hazard_loss(logits, train_times, train_events, edges)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.gradient_clip_norm)
        optimizer.step()

        model.eval()
        with torch.inference_mode():
            validation_logits = model(validation_x)
            validation_loss = discrete_hazard_loss(
                validation_logits,
                validation_times,
                validation_events,
                edges,
            ).item()
        if validation_loss < best_loss - 1e-5:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= recipe.patience:
                break
    if best_state is None:
        raise RuntimeError("inner training did not produce a checkpoint")
    return best_state, best_epoch


def _predict_survival(
    model: FusionMLP,
    matrix: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.to(device).eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(matrix.astype(np.float32)).to(device)).cpu()
        risks = hazards_to_risks(logits).numpy()
        months = hazards_to_expected_time(logits, torch.from_numpy(BIN_EDGES_MONTHS)).numpy()
    return risks, months


def _finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_nested_task3(
    *,
    data_root: Path,
    output_dir: Path,
    recipe: FixedRecipe,
    seed: int = 42,
    outer_folds: int = 5,
    inner_validation_fraction: float = 0.25,
    device_name: str = "cpu",
    torch_threads: int = 1,
) -> dict[str, Any]:
    """Run nested Task 3 CV and write only evaluation artifacts."""

    repository_root = Path(__file__).resolve().parents[3]
    protected_artifact_root = (repository_root / "model" / "predictors").resolve()
    resolved_output_dir = output_dir.expanduser().resolve()
    if resolved_output_dir == protected_artifact_root or protected_artifact_root in resolved_output_dir.parents:
        raise ValueError(f"output directory must not be inside deployed artifacts: {protected_artifact_root}")
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing output directory: {output_dir}")
    if recipe.epochs < 1 or recipe.patience < 1:
        raise ValueError("epochs and patience must be positive")
    if recipe.hidden_dim < 1 or recipe.pca_components < 1:
        raise ValueError("hidden dimension and PCA components must be positive")
    if not 0.0 <= recipe.dropout < 1.0:
        raise ValueError("dropout must be within [0, 1)")
    if not 0.0 <= recipe.modality_dropout <= 1.0:
        raise ValueError("modality dropout must be within [0, 1]")
    if recipe.learning_rate <= 0.0 or recipe.weight_decay < 0.0:
        raise ValueError("learning rate must be positive and weight decay must be non-negative")
    if recipe.gradient_clip_norm <= 0.0:
        raise ValueError("gradient clip norm must be positive")
    if torch_threads < 1:
        raise ValueError("torch threads must be positive")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    dataset = load_task_records(data_root, 3)
    targets = np.asarray([[label["time"], label["event"]] for label in dataset.labels], dtype=np.float32)
    times = targets[:, 0].astype(float)
    events = targets[:, 1].astype(int)
    folds, manifest = build_nested_folds(
        dataset.case_ids,
        times,
        events,
        outer_folds=outer_folds,
        inner_validation_fraction=inner_validation_fraction,
        seed=seed,
    )
    manifest["recipe"] = asdict(recipe)
    manifest["bin_edges_months"] = BIN_EDGES_MONTHS.tolist()
    manifest["selection_contract"] = {
        "hyperparameters": "predeclared before outer evaluation; no search is performed",
        "epoch": "selected on the inner validation split only",
        "event_horizon_and_threshold": "selected on the inner validation split only",
        "outer_validation": "used only for final fold predictions and metrics",
    }
    manifest["runtime"] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "torch": torch.__version__,
        "device": str(device),
        "torch_threads": torch_threads,
        "deterministic_algorithms": True,
    }
    # The manifest digest covers the complete split and recipe contract.
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(output_dir / "fold_manifest.json", manifest)

    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    oof_risks = np.full((len(targets), len(BIN_EDGES_MONTHS)), np.nan, dtype=float)
    oof_months = np.full(len(targets), np.nan, dtype=float)
    oof_events = np.full(len(targets), -1, dtype=int)
    oof_horizons = np.full(len(targets), np.nan, dtype=float)
    oof_thresholds = np.full(len(targets), np.nan, dtype=float)
    oof_fold = np.zeros(len(targets), dtype=int)
    oof_epoch = np.zeros(len(targets), dtype=int)
    fold_results: list[dict[str, Any]] = []
    modalities = MODALITIES_BY_TASK[3]

    for fold in folds:
        inner_train = np.asarray(fold.inner_train, dtype=int)
        inner_validation = np.asarray(fold.inner_validation, dtype=int)
        outer_train = np.asarray(fold.outer_train, dtype=int)
        outer_validation = np.asarray(fold.outer_validation, dtype=int)

        inner_records = [dataset.records[index] for index in inner_train]
        inner_targets = targets[inner_train]
        inner_records, inner_targets = _augment_task3_modality_dropout(
            inner_records,
            inner_targets,
            probability=recipe.modality_dropout,
            seed=fold.inner_dropout_seed,
        )
        inner_preprocessor = MultimodalTransformer(
            pca_components=recipe.pca_components,
            modalities=modalities,
        )
        inner_x = inner_preprocessor.fit_transform(inner_records).astype(np.float32)
        inner_validation_x = inner_preprocessor.transform(
            [dataset.records[index] for index in inner_validation]
        ).astype(np.float32)
        _seed_everything(fold.inner_fit_seed)
        inner_model = FusionMLP(inner_x.shape[1], len(BIN_EDGES_MONTHS), recipe.hidden_dim, recipe.dropout)
        inner_state, selected_epoch = _fit_with_inner_early_stopping(
            inner_model,
            inner_x,
            inner_targets,
            inner_validation_x,
            targets[inner_validation],
            recipe=recipe,
            device=device,
        )
        inner_model.load_state_dict(inner_state)
        inner_risks, _ = _predict_survival(inner_model, inner_validation_x, device)
        event_policy = _optimise_event_policy(
            inner_risks[:, :3],
            events[inner_validation],
            BIN_EDGES_MONTHS[:3],
        )

        outer_records = [dataset.records[index] for index in outer_train]
        outer_targets = targets[outer_train]
        outer_records, outer_targets = _augment_task3_modality_dropout(
            outer_records,
            outer_targets,
            probability=recipe.modality_dropout,
            seed=fold.outer_dropout_seed,
        )
        outer_preprocessor = MultimodalTransformer(
            pca_components=recipe.pca_components,
            modalities=modalities,
        )
        outer_x = outer_preprocessor.fit_transform(outer_records).astype(np.float32)
        outer_validation_x = outer_preprocessor.transform(
            [dataset.records[index] for index in outer_validation]
        ).astype(np.float32)
        _seed_everything(fold.outer_fit_seed)
        outer_model = FusionMLP(outer_x.shape[1], len(BIN_EDGES_MONTHS), recipe.hidden_dim, recipe.dropout)
        _fixed_epoch_fit(
            outer_model,
            outer_x,
            outer_targets,
            epochs=selected_epoch,
            recipe=recipe,
            device=device,
        )
        fold_risks, fold_months = _predict_survival(outer_model, outer_validation_x, device)

        horizon = float(event_policy["event_horizon_months"])
        threshold = float(event_policy["event_threshold"])
        horizon_index = int(np.flatnonzero(BIN_EDGES_MONTHS == horizon)[0])
        fold_predicted_events = (fold_risks[:, horizon_index] >= threshold).astype(int)
        oof_risks[outer_validation] = fold_risks
        oof_months[outer_validation] = fold_months
        oof_events[outer_validation] = fold_predicted_events
        oof_horizons[outer_validation] = horizon
        oof_thresholds[outer_validation] = threshold
        oof_fold[outer_validation] = fold.outer_fold
        oof_epoch[outer_validation] = selected_epoch

        fold_c_index = harrell_c_index(
            times[outer_validation],
            events[outer_validation],
            -fold_months,
        )
        fold_results.append(
            {
                "outer_fold": fold.outer_fold,
                "n_outer_validation": len(outer_validation),
                "outer_validation_events": int(events[outer_validation].sum()),
                "outer_validation_comparable_pairs": _count_comparable_pairs(
                    times[outer_validation], events[outer_validation]
                ),
                "selected_epoch": int(selected_epoch),
                "inner_event_policy": event_policy,
                "outer_harrell_c_index": _finite_or_none(fold_c_index),
                "outer_event_accuracy": float(np.mean(fold_predicted_events == events[outer_validation])),
            }
        )

    if np.any(oof_fold == 0) or np.any(oof_epoch == 0):
        raise RuntimeError("not every case received one outer-fold prediction")
    if np.any(~np.isfinite(oof_risks)) or np.any(~np.isfinite(oof_months)):
        raise RuntimeError("outer-fold predictions contain non-finite values")
    if np.any(np.diff(oof_risks, axis=1) < -1e-7):
        raise RuntimeError("outer-fold cumulative risks are not monotonic")

    fold_c_values = [row["outer_harrell_c_index"] for row in fold_results]
    finite_fold_c = np.asarray([value for value in fold_c_values if value is not None], dtype=float)
    horizon_aucs = {
        f"{int(horizon)}m": _finite_or_none(
            _comparable_time_dependent_auc(times, events, oof_risks[:, index], float(horizon))
        )
        for index, horizon in enumerate(BIN_EDGES_MONTHS[:3])
    }
    metrics: dict[str, Any] = {
        "schema_version": 1,
        "kind": "task3_nested_event_stratified_5fold_results",
        "manifest_sha256": manifest["manifest_sha256"],
        "primary_metric": "outer_oof_harrell_c_index_on_negative_predicted_months",
        "metrics": {
            "outer_oof_harrell_c_index": _finite_or_none(harrell_c_index(times, events, -oof_months)),
            "outer_fold_harrell_c_index_mean": (float(finite_fold_c.mean()) if len(finite_fold_c) else None),
            "outer_fold_harrell_c_index_std": (float(finite_fold_c.std()) if len(finite_fold_c) else None),
            "outer_oof_observable_case_auc": horizon_aucs,
            "outer_oof_event_accuracy_with_inner_selected_policy": float(np.mean(oof_events == events)),
            "outer_oof_event_balanced_accuracy_with_inner_selected_policy": float(
                0.5 * (np.mean(oof_events[events == 1] == 1) + np.mean(oof_events[events == 0] == 0))
            ),
            "outer_oof_predicted_event_count": int(oof_events.sum()),
        },
        "fold_results": fold_results,
        "interpretation": {
            "leakage_scope": (
                "Within this run, outer labels do not select preprocessing, epochs, event policy, or hyperparameters."
            ),
            "historical_selection_caveat": (
                "The default recipe was previously explored on this released cohort; nested rerunning cannot undo "
                "that prior human/model selection. Treat this as development evidence until evaluated externally."
            ),
            "event_metric_caveat": (
                "Event policy is a secondary exact-label diagnostic selected independently inside each outer fold; "
                "the primary survival metric is Harrell C-index."
            ),
            "auc_caveat": (
                "Horizon AUCs use only cases observable at each horizon and are not IPCW time-dependent AUCs."
            ),
        },
    }

    with (output_dir / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        fieldnames = [
            "case_id",
            "outer_fold",
            "time_months",
            "event",
            "predicted_months",
            "predicted_event",
            "event_horizon_months",
            "event_threshold",
            "selected_epoch",
            "risk_12m",
            "risk_24m",
            "risk_60m",
            "risk_120m",
        ]
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for index, case_id in enumerate(dataset.case_ids):
            writer.writerow(
                {
                    "case_id": case_id,
                    "outer_fold": int(oof_fold[index]),
                    "time_months": float(times[index]),
                    "event": int(events[index]),
                    "predicted_months": float(oof_months[index]),
                    "predicted_event": int(oof_events[index]),
                    "event_horizon_months": float(oof_horizons[index]),
                    "event_threshold": float(oof_thresholds[index]),
                    "selected_epoch": int(oof_epoch[index]),
                    "risk_12m": float(oof_risks[index, 0]),
                    "risk_24m": float(oof_risks[index, 1]),
                    "risk_60m": float(oof_risks[index, 2]),
                    "risk_120m": float(oof_risks[index, 3]),
                }
            )
    _write_json(output_dir / "metrics.json", metrics)
    return metrics


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-validation-fraction", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--pca-components", type=int, default=8)
    parser.add_argument("--modality-dropout", type=float, default=0.2)
    parser.add_argument("--gradient-clip-norm", type=float, default=5.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    recipe = FixedRecipe(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        pca_components=args.pca_components,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        modality_dropout=args.modality_dropout,
        epochs=args.epochs,
        patience=args.patience,
        gradient_clip_norm=args.gradient_clip_norm,
    )
    metrics = evaluate_nested_task3(
        data_root=args.data_root,
        output_dir=args.output_dir,
        recipe=recipe,
        seed=args.seed,
        outer_folds=args.outer_folds,
        inner_validation_fraction=args.inner_validation_fraction,
        device_name=args.device,
        torch_threads=args.torch_threads,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
