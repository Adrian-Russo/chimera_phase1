"""Train neural classification and censored-survival fusion heads."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import logging
import random
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit

from chimera_agent_baseline.baselines.data import MODALITIES_BY_TASK, load_task_records
from chimera_agent_baseline.baselines.labels import Task2DecisionFile
from chimera_agent_baseline.baselines.models import MultimodalTransformer, harrell_c_index
from chimera_agent_baseline.neural.model import (
    FusionMLP,
    discrete_hazard_loss,
    hazards_to_expected_time,
    hazards_to_risks,
)

log = logging.getLogger(__name__)
BIN_EDGES_MONTHS = np.asarray([12.0, 24.0, 60.0, 120.0], dtype=np.float32)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment_task3_modality_dropout(
    records: list[dict],
    targets: np.ndarray,
    *,
    probability: float,
    seed: int,
) -> tuple[list[dict], np.ndarray]:
    """Add one masked copy per Task 3 training case.

    MRI and prostatectomy embeddings are complete in the 75-case release, but
    missing modalities are intentional on the challenge test set. Augmentation
    exposes the fusion head and fold-local preprocessor to those patterns while
    retaining the unmodified record. Clinical fields are never dropped.
    """

    if not 0.0 <= probability <= 1.0:
        raise ValueError("modality dropout probability must be within [0, 1]")
    if probability == 0.0 or not records:
        return records, targets
    rng = np.random.default_rng(seed)
    masked_records: list[dict] = []
    for record in records:
        available = [name for name in MODALITIES_BY_TASK[3] if record["features"].get(name)]
        selected = [name for name in available if rng.random() < probability]
        if available and not selected:
            selected = [str(rng.choice(available))]
        features = {name: vectors for name, vectors in record["features"].items()}
        for name in selected:
            features[name] = []
        masked_records.append({**record, "features": features})
    return [*records, *masked_records], np.concatenate([targets, targets], axis=0)


def _split(strata: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    return next(splitter.split(np.zeros(len(strata)), strata))


def _class_weights(targets: np.ndarray, class_count: int) -> torch.Tensor:
    counts = np.bincount(targets, minlength=class_count).astype(np.float32)
    return torch.from_numpy(len(targets) / (class_count * np.maximum(counts, 1.0)))


def validate_task2_predictions(classes: list[str], predictions: np.ndarray) -> list[str]:
    """Decode and validate Task 2 predictions against the deployment contract."""

    validated: list[str] = []
    for prediction in predictions:
        class_index = int(prediction)
        if class_index < 0 or class_index >= len(classes):
            raise ValueError(f"Task 2 predicted class index {class_index} outside [0, {len(classes)})")
        validated.append(Task2DecisionFile.model_validate(classes[class_index]).root)
    return validated


def _fit(
    model: FusionMLP,
    x_train: np.ndarray,
    target_train,
    x_val: np.ndarray,
    target_val,
    task: int,
    epochs: int,
    learning_rate: float,
    patience: int,
    device: torch.device,
) -> tuple[dict, int]:
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-3)
    train_x = torch.from_numpy(x_train.astype(np.float32)).to(device)
    val_x = torch.from_numpy(x_val.astype(np.float32)).to(device)
    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    stale = 0

    if task in (1, 2):
        train_y = torch.from_numpy(target_train.astype(np.int64)).to(device)
        val_y = torch.from_numpy(target_val.astype(np.int64)).to(device)
        criterion = torch.nn.CrossEntropyLoss(
            weight=_class_weights(target_train, int(target_train.max()) + 1).to(device)
        )
    else:
        train_times = torch.from_numpy(target_train[:, 0].astype(np.float32)).to(device)
        train_events = torch.from_numpy(target_train[:, 1].astype(np.int64)).to(device)
        val_times = torch.from_numpy(target_val[:, 0].astype(np.float32)).to(device)
        val_events = torch.from_numpy(target_val[:, 1].astype(np.int64)).to(device)
        edges = torch.from_numpy(BIN_EDGES_MONTHS).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(train_x)
        loss = (
            criterion(logits, train_y)
            if task in (1, 2)
            else discrete_hazard_loss(logits, train_times, train_events, edges)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = (
                criterion(val_logits, val_y)
                if task in (1, 2)
                else discrete_hazard_loss(val_logits, val_times, val_events, edges)
            ).item()
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    return best_state, best_epoch


def _optimise_class_biases(
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> tuple[list[float], float]:
    """Tune additive log-probability biases for weighted F1 on OOF data."""

    log_probabilities = np.log(np.clip(probabilities, 1e-8, 1.0))
    best_bias = np.zeros(probabilities.shape[1], dtype=np.float32)
    best_score = float(f1_score(targets, probabilities.argmax(axis=1), average="weighted"))
    # A common additive offset is irrelevant, so fix class zero at 0.
    for tail in itertools.product(np.linspace(-1.5, 1.5, 7), repeat=probabilities.shape[1] - 1):
        bias = np.asarray((0.0, *tail), dtype=np.float32)
        predictions = (log_probabilities + bias).argmax(axis=1)
        score = float(f1_score(targets, predictions, average="weighted"))
        if score > best_score + 1e-12:
            best_score = score
            best_bias = bias
    return best_bias.tolist(), best_score


def _repeated_oof_task2(
    args,
    dataset,
    classes: list[str],
    targets: np.ndarray,
    modalities: tuple[str, ...],
    device: torch.device,
) -> tuple[dict, list[float], np.ndarray]:
    """Generate a development OOF diagnostic for Task 2.

    Each held-out fold also selects its checkpoint, and the final class bias is
    tuned over all OOF labels. Use an outer-isolated evaluator for an unbiased
    performance estimate.
    """

    counts = np.bincount(targets, minlength=len(classes))
    min_class_count = int(counts[counts > 0].min())
    folds = min(int(args.cv_folds), min_class_count)
    if folds < 2:
        raise ValueError("Task 2 repeated CV requires at least two examples in every class")
    repeats = int(args.cv_repeats)
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=args.seed)
    probability_sum = np.zeros((len(targets), len(classes)), dtype=np.float64)
    prediction_count = np.zeros(len(targets), dtype=np.int64)
    fold_scores: list[float] = []

    for fold_index, (train_idx, val_idx) in enumerate(
        splitter.split(np.zeros(len(targets)), targets),
        start=1,
    ):
        _seed_everything(args.seed + fold_index)
        train_records = [dataset.records[i] for i in train_idx]
        val_records = [dataset.records[i] for i in val_idx]
        preprocessor = MultimodalTransformer(pca_components=args.pca_components, modalities=modalities)
        x_train = preprocessor.fit_transform(train_records).astype(np.float32)
        x_val = preprocessor.transform(val_records).astype(np.float32)
        model = FusionMLP(x_train.shape[1], len(classes), args.hidden_dim, args.dropout)
        state, _ = _fit(
            model,
            x_train,
            targets[train_idx],
            x_val,
            targets[val_idx],
            2,
            args.epochs,
            args.learning_rate,
            args.patience,
            device,
        )
        model.load_state_dict(state)
        model.to(device).eval()
        with torch.inference_mode():
            logits = model(torch.from_numpy(x_val).to(device)).cpu()
            probabilities = torch.softmax(logits, dim=-1).numpy()
        probability_sum[val_idx] += probabilities
        prediction_count[val_idx] += 1
        fold_scores.append(float(f1_score(targets[val_idx], probabilities.argmax(axis=1), average="weighted")))

    if np.any(prediction_count != repeats):
        raise RuntimeError("Repeated CV did not produce the expected OOF count for every case")
    oof_probabilities = probability_sum / prediction_count[:, None]
    uncalibrated = float(f1_score(targets, oof_probabilities.argmax(axis=1), average="weighted"))
    class_bias, calibrated = _optimise_class_biases(oof_probabilities, targets)
    report = {
        "evaluation_scope": "development_oof_not_outer_isolated",
        "selection_caveat": ("Validation folds select checkpoints and all OOF labels tune the reported class bias."),
        "folds": folds,
        "repeats": repeats,
        "fold_weighted_f1_mean": float(np.mean(fold_scores)),
        "fold_weighted_f1_std": float(np.std(fold_scores)),
        "oof_weighted_f1": uncalibrated,
        "calibrated_oof_weighted_f1": calibrated,
    }
    return report, class_bias, oof_probabilities


def _write_task2_oof(
    path: Path,
    dataset,
    classes: list[str],
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_bias: list[float],
) -> None:
    adjusted = np.log(np.clip(probabilities, 1e-8, 1.0)) + np.asarray(class_bias)
    predictions = adjusted.argmax(axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        fieldnames = [
            "case_id",
            "true_label",
            "predicted_label",
            *[f"probability_{name}" for name in classes],
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row, case_id in enumerate(dataset.case_ids):
            payload = {
                "case_id": case_id,
                "true_label": classes[int(targets[row])],
                "predicted_label": classes[int(predictions[row])],
            }
            payload.update({f"probability_{name}": float(probabilities[row, i]) for i, name in enumerate(classes)})
            writer.writerow(payload)


def _comparable_time_dependent_auc(
    times: np.ndarray,
    events: np.ndarray,
    risks: np.ndarray,
    horizon_months: float,
) -> float | None:
    """Cumulative/dynamic AUC over cases whose horizon status is observable.

    Recurrences at or before the horizon are cases and patients observed past
    the horizon are controls. Patients censored earlier are excluded. This is
    reported as a transparent secondary diagnostic; the central challenge page
    currently names C-index as the Task 3 leaderboard metric.
    """

    cases = (events == 1) & (times <= horizon_months)
    controls = times > horizon_months
    comparable = cases | controls
    labels = cases[comparable].astype(int)
    if labels.size == 0 or np.unique(labels).size < 2:
        return None
    return float(roc_auc_score(labels, risks[comparable]))


def _bootstrap_c_index_interval(
    times: np.ndarray,
    events: np.ndarray,
    risks: np.ndarray,
    *,
    seed: int,
    replicates: int = 1000,
) -> list[float] | None:
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(replicates):
        sample = rng.integers(0, len(times), size=len(times))
        score = harrell_c_index(times[sample], events[sample], risks[sample])
        if np.isfinite(score):
            values.append(score)
    if not values:
        return None
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def _optimise_event_threshold(
    probabilities: np.ndarray,
    events: np.ndarray,
) -> tuple[float, float, float]:
    """Tune exact-match event accuracy on OOF predictions, never in-sample."""

    probabilities = np.asarray(probabilities, dtype=float)
    events = np.asarray(events, dtype=int)
    if probabilities.ndim != 1 or events.shape != probabilities.shape:
        raise ValueError("Event probabilities and labels must be aligned one-dimensional arrays")
    if not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0.0) | (probabilities > 1.0)):
        raise ValueError("Event probabilities must be finite and within [0, 1]")

    unique = np.unique(probabilities)
    if not len(unique):
        raise ValueError("At least one event probability is required")
    midpoints = (unique[:-1] + unique[1:]) / 2.0
    thresholds = np.concatenate(
        [
            np.asarray([np.nextafter(unique[-1], np.inf)]),
            midpoints,
            np.asarray([np.nextafter(unique[0], -np.inf)]),
        ]
    )
    best: tuple[tuple[float, float, int], float, float, float] | None = None
    observed_events = int(events.sum())
    for threshold in thresholds:
        predictions = probabilities >= threshold
        accuracy = float(accuracy_score(events, predictions))
        balanced = float(balanced_accuracy_score(events, predictions))
        prevalence_gap = abs(int(predictions.sum()) - observed_events)
        key = (accuracy, balanced, -prevalence_gap)
        if best is None or key > best[0]:
            best = (key, float(threshold), accuracy, balanced)
    assert best is not None
    return best[1], best[2], best[3]


def _optimise_event_policy(
    cumulative_risks: np.ndarray,
    events: np.ndarray,
    horizons: np.ndarray,
) -> dict[str, float | int]:
    """Select the risk horizon and threshold on repeat-averaged OOF rows."""

    cumulative_risks = np.asarray(cumulative_risks, dtype=float)
    horizons = np.asarray(horizons, dtype=float)
    if cumulative_risks.ndim != 2 or cumulative_risks.shape[1] != len(horizons):
        raise ValueError("Cumulative risks must provide one column per event horizon")
    candidates: list[tuple[tuple[float, float, int, int], dict[str, float | int]]] = []
    for index, horizon in enumerate(horizons):
        threshold, accuracy, balanced = _optimise_event_threshold(cumulative_risks[:, index], events)
        predicted_count = int(np.sum(cumulative_risks[:, index] >= threshold))
        policy = {
            "event_horizon_index": index,
            "event_horizon_months": float(horizon),
            "event_threshold": threshold,
            "event_accuracy": accuracy,
            "event_balanced_accuracy": balanced,
            "event_predicted_count": predicted_count,
        }
        # Exact agreement is the evaluator's event metric. Balanced accuracy
        # and prevalence agreement break ties without consulting in-sample
        # predictions; the earlier horizon is the deterministic final tie-break.
        key = (accuracy, balanced, -abs(predicted_count - int(np.sum(events))), -index)
        candidates.append((key, policy))
    return max(candidates, key=lambda item: item[0])[1]


def _repeated_oof_task3(
    args,
    dataset,
    targets: np.ndarray,
    modalities: tuple[str, ...],
    device: torch.device,
) -> tuple[dict, float, int, np.ndarray, np.ndarray]:
    """Generate a development OOF diagnostic for the small censored cohort.

    Each held-out fold also selects its checkpoint, and the global OOF labels
    select the event horizon and threshold. Use ``evaluation.task3_nested_cv``
    when outer-fold isolation is required.
    """

    strata = targets[:, 1].astype(int)
    class_counts = np.bincount(strata, minlength=2)
    folds = min(int(args.cv_folds), int(class_counts.min()))
    if folds < 2:
        raise ValueError("Task 3 repeated CV requires at least two events and two censored cases")
    repeats = int(args.cv_repeats)
    splitter = RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=args.seed)
    risk_sum = np.zeros((len(targets), len(BIN_EDGES_MONTHS)), dtype=np.float64)
    month_sum = np.zeros(len(targets), dtype=np.float64)
    prediction_count = np.zeros(len(targets), dtype=np.int64)
    fold_scores: list[float] = []
    best_epochs: list[int] = []
    edge_tensor = torch.from_numpy(BIN_EDGES_MONTHS)

    for fold_index, (train_idx, val_idx) in enumerate(
        splitter.split(np.zeros(len(targets)), strata),
        start=1,
    ):
        _seed_everything(args.seed + fold_index)
        train_records = [dataset.records[i] for i in train_idx]
        val_records = [dataset.records[i] for i in val_idx]
        train_targets = targets[train_idx]
        train_records, train_targets = _augment_task3_modality_dropout(
            train_records,
            train_targets,
            probability=args.modality_dropout,
            seed=args.seed + fold_index,
        )
        preprocessor = MultimodalTransformer(pca_components=args.pca_components, modalities=modalities)
        x_train = preprocessor.fit_transform(train_records).astype(np.float32)
        x_val = preprocessor.transform(val_records).astype(np.float32)
        model = FusionMLP(x_train.shape[1], len(BIN_EDGES_MONTHS), args.hidden_dim, args.dropout)
        state, best_epoch = _fit(
            model,
            x_train,
            train_targets,
            x_val,
            targets[val_idx],
            3,
            args.epochs,
            args.learning_rate,
            args.patience,
            device,
        )
        model.load_state_dict(state)
        model.to(device).eval()
        with torch.inference_mode():
            logits = model(torch.from_numpy(x_val).to(device)).cpu()
            risks = hazards_to_risks(logits).numpy()
            months = hazards_to_expected_time(logits, edge_tensor).numpy()
        risk_sum[val_idx] += risks
        month_sum[val_idx] += months
        prediction_count[val_idx] += 1
        best_epochs.append(best_epoch)
        fold_scores.append(harrell_c_index(targets[val_idx, 0], targets[val_idx, 1], -months))

    if np.any(prediction_count != repeats):
        raise RuntimeError("Repeated Task 3 CV did not predict every case in every repeat")
    oof_risks = risk_sum / prediction_count[:, None]
    oof_months = month_sum / prediction_count
    times = targets[:, 0]
    events = targets[:, 1]
    final_risk = oof_risks[:, -1]
    # The submitted scalar is months, so concordance must be measured on the
    # exact output semantics (shorter predicted time = higher recurrence risk).
    ranking_score = -oof_months
    c_index = harrell_c_index(times, events, ranking_score)
    # Fit the event policy to out-of-fold risks at one, two and five years.
    event_policy = _optimise_event_policy(oof_risks[:, :3], events, BIN_EDGES_MONTHS[:3])
    horizon_aucs = {
        f"{int(horizon)}m": _comparable_time_dependent_auc(
            times,
            events,
            oof_risks[:, index],
            float(horizon),
        )
        for index, horizon in enumerate(BIN_EDGES_MONTHS[:3])
    }
    report = {
        "evaluation_scope": "development_oof_not_outer_isolated",
        "selection_caveat": ("Validation folds select checkpoints and all OOF labels tune the reported event policy."),
        "folds": folds,
        "repeats": repeats,
        "fold_c_index_mean": float(np.nanmean(fold_scores)),
        "fold_c_index_std": float(np.nanstd(fold_scores)),
        "oof_harrell_c_index": c_index,
        "oof_harrell_c_index_95ci": _bootstrap_c_index_interval(
            times,
            events,
            ranking_score,
            seed=args.seed,
        ),
        "oof_final_risk_c_index": harrell_c_index(times, events, final_risk),
        "comparable_time_dependent_auc": horizon_aucs,
        "event_accuracy": event_policy["event_accuracy"],
        "event_balanced_accuracy": event_policy["event_balanced_accuracy"],
        "event_horizon_months": event_policy["event_horizon_months"],
        "event_threshold": event_policy["event_threshold"],
        "event_predicted_count": event_policy["event_predicted_count"],
        "selected_epoch_median": int(max(1, round(float(np.median(best_epochs))))),
    }
    return report, float(event_policy["event_threshold"]), report["selected_epoch_median"], oof_risks, oof_months


def _write_task3_oof(
    path: Path,
    dataset,
    targets: np.ndarray,
    risks: np.ndarray,
    months: np.ndarray,
    event_threshold: float,
    event_horizon_months: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        fieldnames = [
            "case_id",
            "time_months",
            "event",
            "predicted_event",
            "predicted_months",
            "risk_12m",
            "risk_24m",
            "risk_60m",
            "risk_120m",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        horizon_index = int(np.searchsorted(BIN_EDGES_MONTHS, event_horizon_months, side="left"))
        if horizon_index >= risks.shape[1] or BIN_EDGES_MONTHS[horizon_index] != event_horizon_months:
            raise ValueError("Task 3 event horizon must match a saved cumulative-risk column")
        for index, case_id in enumerate(dataset.case_ids):
            writer.writerow(
                {
                    "case_id": case_id,
                    "time_months": float(targets[index, 0]),
                    "event": int(targets[index, 1]),
                    "predicted_event": int(risks[index, horizon_index] >= event_threshold),
                    "predicted_months": float(months[index]),
                    "risk_12m": float(risks[index, 0]),
                    "risk_24m": float(risks[index, 1]),
                    "risk_60m": float(risks[index, 2]),
                    "risk_120m": float(risks[index, 3]),
                }
            )


def train_task(args, task: int) -> dict:
    device = torch.device(args.device)
    dataset = load_task_records(args.data_root, task)
    labels = np.asarray(dataset.labels, dtype=object)
    if task in (1, 2):
        classes = sorted(set(labels.tolist()))
        class_to_index = {label: index for index, label in enumerate(classes)}
        targets = np.asarray([class_to_index[label] for label in labels], dtype=np.int64)
        strata = targets
        output_dim = len(classes)
    else:
        targets = np.asarray([[label["time"], label["event"]] for label in dataset.labels], dtype=np.float32)
        strata = targets[:, 1].astype(int)
        classes = None
        output_dim = len(BIN_EDGES_MONTHS)

    repeated_cv = None
    class_logit_bias = [0.0] * output_dim
    if task == 1:
        # Cross-entropy uses inverse-frequency class weights, which gives the
        # fit an equal effective prior. Restore the empirical Task-1 prior at
        # inference. Subtracting the first log-prior is harmless (softmax is
        # shift-invariant) and keeps the saved policy easy to audit.
        class_counts = np.bincount(targets, minlength=output_dim).astype(float)
        log_priors = np.log(class_counts / class_counts.sum())
        class_logit_bias = (log_priors - log_priors[0]).tolist()
    oof_probabilities = None
    task3_oof_risks = None
    task3_oof_months = None
    event_threshold = 0.5
    task3_selected_epoch = None
    modalities = MODALITIES_BY_TASK[task]
    if task == 2:
        repeated_cv, class_logit_bias, oof_probabilities = _repeated_oof_task2(
            args,
            dataset,
            classes,
            targets,
            MODALITIES_BY_TASK[task],
            device,
        )
        log.info("Task 2 repeated OOF evaluation: %s; class_bias=%s", repeated_cv, class_logit_bias)
    elif task == 3:
        (
            repeated_cv,
            event_threshold,
            task3_selected_epoch,
            task3_oof_risks,
            task3_oof_months,
        ) = _repeated_oof_task3(
            args,
            dataset,
            targets,
            modalities,
            device,
        )
        log.info("Task 3 repeated OOF evaluation: %s", repeated_cv)

    train_idx, val_idx = _split(strata, args.seed)
    train_records = [dataset.records[i] for i in train_idx]
    val_records = [dataset.records[i] for i in val_idx]
    train_targets = targets[train_idx]
    if task == 3:
        train_records, train_targets = _augment_task3_modality_dropout(
            train_records,
            train_targets,
            probability=args.modality_dropout,
            seed=args.seed,
        )
    preprocessor = MultimodalTransformer(pca_components=args.pca_components, modalities=modalities)
    x_train = preprocessor.fit_transform(train_records).astype(np.float32)
    x_val = preprocessor.transform(val_records).astype(np.float32)

    model = FusionMLP(x_train.shape[1], output_dim, args.hidden_dim, args.dropout)
    state, best_epoch = _fit(
        model,
        x_train,
        train_targets,
        x_val,
        targets[val_idx],
        task,
        args.epochs,
        args.learning_rate,
        args.patience,
        device,
    )
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        val_logits = model(torch.from_numpy(x_val).to(device)).cpu().numpy()

    if task in (1, 2):
        probabilities = torch.softmax(torch.from_numpy(val_logits), dim=-1).numpy()
        predictions = probabilities.argmax(axis=1)
        metrics = {"accuracy": float(accuracy_score(targets[val_idx], predictions))}
        if task == 1:
            positive = classes.index("yes")
            metrics["f1"] = float(f1_score(targets[val_idx], predictions, pos_label=positive, average="binary"))
            metrics["roc_auc"] = float(roc_auc_score(targets[val_idx] == positive, probabilities[:, positive]))
        else:
            metrics["weighted_f1"] = float(f1_score(targets[val_idx], predictions, average="weighted"))
            validate_task2_predictions(classes, predictions)
            aucs = {}
            for class_index, class_name in enumerate(classes):
                binary = targets[val_idx] == class_index
                if np.unique(binary).size == 2:
                    aucs[class_name] = float(roc_auc_score(binary, probabilities[:, class_index]))
            metrics["roc_auc_ovr_macro"] = float(np.mean(list(aucs.values()))) if aucs else None
            metrics["roc_auc_classes"] = aucs
    else:
        # Use the repeat-averaged out-of-fold estimate for model reporting and
        # epoch selection. A single 19-case split is far too unstable with only
        # 19 recurrence events in the full release.
        metrics = {
            "harrell_c_index": repeated_cv["oof_harrell_c_index"],
            "harrell_c_index_95ci": repeated_cv["oof_harrell_c_index_95ci"],
            "time_dependent_auc": repeated_cv["comparable_time_dependent_auc"],
            "event_accuracy": repeated_cv["event_accuracy"],
            "event_balanced_accuracy": repeated_cv["event_balanced_accuracy"],
        }
        best_epoch = task3_selected_epoch

    # Refit preprocessing on every labelled case, then train the deployable
    # network for the validation-selected number of epochs.
    final_records = dataset.records
    final_targets = targets
    if task == 3:
        final_records, final_targets = _augment_task3_modality_dropout(
            final_records,
            final_targets,
            probability=args.modality_dropout,
            seed=args.seed + 10_000,
        )
    final_preprocessor = MultimodalTransformer(pca_components=args.pca_components, modalities=modalities)
    x_all = final_preprocessor.fit_transform(final_records).astype(np.float32)
    final_model = FusionMLP(x_all.shape[1], output_dim, args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(final_model.parameters(), lr=args.learning_rate, weight_decay=1e-3)
    all_x = torch.from_numpy(x_all).to(device)
    if task in (1, 2):
        all_y = torch.from_numpy(targets).to(device)
        criterion = torch.nn.CrossEntropyLoss(weight=_class_weights(targets, output_dim).to(device))
    else:
        all_times = torch.from_numpy(final_targets[:, 0]).to(device)
        all_events = torch.from_numpy(final_targets[:, 1].astype(np.int64)).to(device)
        edges = torch.from_numpy(BIN_EDGES_MONTHS).to(device)
    final_model.train()
    for _ in range(best_epoch):
        optimizer.zero_grad()
        logits = final_model(all_x)
        loss = (
            criterion(logits, all_y) if task in (1, 2) else discrete_hazard_loss(logits, all_times, all_events, edges)
        )
        loss.backward()
        optimizer.step()

    artifact_dir = Path(args.output_dir) / f"task{task}"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_preprocessor, artifact_dir / "preprocessor.joblib")
    torch.save(
        {key: value.detach().cpu() for key, value in final_model.state_dict().items()},
        artifact_dir / "model.pt",
    )
    metadata = {
        "task": task,
        "input_dim": int(x_all.shape[1]),
        "output_dim": output_dim,
        "hidden_dim": args.hidden_dim,
        "dropout": args.dropout,
        "modality_dropout": args.modality_dropout if task == 3 else None,
        "pca_components": args.pca_components,
        "modalities": list(modalities),
        "classes": classes,
        "bin_edges_months": BIN_EDGES_MONTHS.tolist() if task == 3 else None,
        "best_epoch": best_epoch,
        "validation_size": int(len(val_idx)) if task != 3 else None,
        "evaluation_size": len(dataset.case_ids) if task == 3 else int(len(val_idx)),
        "metrics": metrics,
        "repeated_cv": repeated_cv,
        "metrics_interpretation": (
            "development diagnostic; not an outer-isolated estimate"
            if task in (2, 3)
            else "single development holdout; not a cross-validation estimate"
        ),
        "class_logit_bias": class_logit_bias,
        "class_logit_bias_selection": (
            "restore empirical class prior after inverse-frequency training weights"
            if task == 1
            else "maximize repeated-OOF weighted F1"
            if task == 2
            else None
        ),
        "event_threshold": event_threshold if task == 3 else None,
        "event_horizon_months": repeated_cv["event_horizon_months"] if task == 3 else None,
        "input_schema": (
            "Task2StructuredPrompt+Task2ClinicalData+NeuralRepresentations"
            if task == 2
            else "Task3StructuredPrompt+Task3ClinicalData+NeuralRepresentations"
            if task == 3
            else None
        ),
        "output_schema": (
            "Task2DecisionFile"
            if task == 2
            else "Task3PredictionFile(event,months_to_recurrence)"
            if task == 3
            else None
        ),
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    if task == 2 and oof_probabilities is not None:
        _write_task2_oof(
            artifact_dir / "oof_predictions.csv",
            dataset,
            classes,
            targets,
            oof_probabilities,
            class_logit_bias,
        )
    elif task == 3 and task3_oof_risks is not None and task3_oof_months is not None:
        _write_task3_oof(
            artifact_dir / "oof_predictions.csv",
            dataset,
            targets,
            task3_oof_risks,
            task3_oof_months,
            event_threshold,
            repeated_cv["event_horizon_months"],
        )
    log.info("Task %d saved to %s; metrics=%s", task, artifact_dir, metrics)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="model/predictors")
    parser.add_argument("--tasks", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--pca-components", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=3)
    parser.add_argument(
        "--modality-dropout",
        type=float,
        default=0.15,
        help="Task 3 probability per modality when creating one masked training copy per case",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    _seed_everything(args.seed)
    summaries = {f"task{task}": train_task(args, task) for task in args.tasks}
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "training_summary.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
