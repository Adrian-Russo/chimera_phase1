"""Cross-validation, diagnostics, OOF predictions, and modality ablations."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from chimera_agent_baseline.baselines.data import MODALITIES, MODALITIES_BY_TASK, load_task_records
from chimera_agent_baseline.baselines.models import CoxPHModel, MultimodalTransformer, harrell_c_index

log = logging.getLogger(__name__)

ABLATIONS = {
    "clinical_only": (True, ()),
    "mri_only": (False, ("MRI image",)),
    "biopsy_only": (False, ("Biopsy slide",)),
    "prostatectomy_only": (False, ("Prostatectomy slide",)),
    "all_imaging": (False, MODALITIES),
    "full": (True, MODALITIES),
}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _splits(labels: np.ndarray, max_folds: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    _, counts = np.unique(labels, return_counts=True)
    folds = min(max_folds, int(counts.min()))
    return list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=42).split(np.zeros(len(labels)), labels))


def _classifier(include_clinical: bool, modalities: tuple[str, ...]) -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                MultimodalTransformer(
                    pca_components=16,
                    include_clinical=include_clinical,
                    modalities=modalities,
                ),
            ),
            ("model", LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)),
        ]
    )


def _classification_cv(task: int, dataset, splits, include_clinical=True, modalities=None):
    modalities = MODALITIES_BY_TASK[task] if modalities is None else modalities
    labels = np.asarray(dataset.labels)
    classes = np.unique(labels)
    predictions = np.empty(len(labels), dtype=object)
    probabilities = np.zeros((len(labels), len(classes)), dtype=float)
    fold_ids = np.zeros(len(labels), dtype=int)

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        model = _classifier(include_clinical, modalities)
        train_records = [dataset.records[i] for i in train_idx]
        test_records = [dataset.records[i] for i in test_idx]
        model.fit(train_records, labels[train_idx])
        predictions[test_idx] = model.predict(test_records)
        fold_ids[test_idx] = fold
        fold_probs = model.predict_proba(test_records)
        for column, cls in enumerate(model.named_steps["model"].classes_):
            probabilities[test_idx, np.where(classes == cls)[0][0]] = fold_probs[:, column]

    metrics = {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "class_order": classes.tolist(),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=classes).tolist(),
        "per_class": classification_report(labels, predictions, labels=classes, output_dict=True, zero_division=0),
    }
    if task == 1:
        positive = int(np.where(classes == "yes")[0][0])
        metrics["f1"] = f1_score(labels, predictions, pos_label="yes", average="binary")
        metrics["roc_auc"] = roc_auc_score(labels == "yes", probabilities[:, positive])
    else:
        metrics["weighted_f1"] = f1_score(labels, predictions, average="weighted")
        metrics["roc_auc_ovr_macro"] = roc_auc_score(labels, probabilities, labels=classes, multi_class="ovr")

    rows = []
    for i, case_id in enumerate(dataset.case_ids):
        row = {"case_id": case_id, "fold": int(fold_ids[i]), "true_label": labels[i], "predicted_label": predictions[i]}
        row.update({f"probability_{cls}": float(probabilities[i, j]) for j, cls in enumerate(classes)})
        rows.append(row)
    return _jsonable(metrics), rows


def _classification(task: int, dataset, output_dir: Path) -> dict:
    labels = np.asarray(dataset.labels)
    splits = _splits(labels)
    metrics, rows = _classification_cv(task, dataset, splits)
    metrics.update(
        {
            "n_labelled": len(labels),
            "n_unlabelled_skipped": dataset.skipped_unlabelled,
            "cv_folds": len(splits),
        }
    )
    _write_csv(output_dir / f"task{task}_oof_predictions.csv", rows)

    ablations = {}
    for name, (include_clinical, modalities) in ABLATIONS.items():
        # Skip modalities that are structurally absent for an entire task.
        if modalities and not any(r["features"].get(m) for r in dataset.records for m in modalities):
            continue
        result, _ = _classification_cv(task, dataset, splits, include_clinical, modalities)
        ablations[name] = {
            key: result[key]
            for key in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "f1",
                "weighted_f1",
                "roc_auc",
                "roc_auc_ovr_macro",
            )
            if key in result
        }

    final_model = _classifier(True, MODALITIES_BY_TASK[task]).fit(dataset.records, labels)
    joblib.dump(final_model, output_dir / f"task{task}.joblib")
    return metrics, ablations


def _survival_cv(dataset, y, splits, include_clinical=True, modalities=MODALITIES):
    risks = np.zeros(len(y), dtype=float)
    fold_ids = np.zeros(len(y), dtype=int)
    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        transformer = MultimodalTransformer(
            pca_components=12,
            include_clinical=include_clinical,
            modalities=modalities,
        )
        train_records = [dataset.records[i] for i in train_idx]
        test_records = [dataset.records[i] for i in test_idx]
        x_train = transformer.fit_transform(train_records)
        x_test = transformer.transform(test_records)
        model = CoxPHModel(alpha=10.0).fit(x_train, y[train_idx])
        risks[test_idx] = model.predict(x_test)
        fold_ids[test_idx] = fold
    return harrell_c_index(y[:, 0], y[:, 1], risks), risks, fold_ids


def _survival(dataset, output_dir: Path) -> dict:
    y = np.asarray([[label["time"], label["event"]] for label in dataset.labels], dtype=float)
    splits = _splits(y[:, 1])
    c_index, risks, fold_ids = _survival_cv(dataset, y, splits)
    metrics = {
        "n_labelled": len(y),
        "events": int(y[:, 1].sum()),
        "censored": int(len(y) - y[:, 1].sum()),
        "cv_folds": len(splits),
        "harrell_c_index": c_index,
    }
    rows = [
        {
            "case_id": dataset.case_ids[i],
            "fold": int(fold_ids[i]),
            "time_months": float(y[i, 0]),
            "event": int(y[i, 1]),
            "predicted_log_risk": float(risks[i]),
        }
        for i in range(len(y))
    ]
    _write_csv(output_dir / "task3_oof_predictions.csv", rows)

    ablations = {}
    for name, (include_clinical, modalities) in ABLATIONS.items():
        if modalities and not any(r["features"].get(m) for r in dataset.records for m in modalities):
            continue
        score, _, _ = _survival_cv(dataset, y, splits, include_clinical, modalities)
        ablations[name] = {"harrell_c_index": score}

    transformer = MultimodalTransformer(pca_components=12)
    x = transformer.fit_transform(dataset.records)
    model = CoxPHModel(alpha=10.0).fit(x, y)
    joblib.dump({"features": transformer, "model": model}, output_dir / "task3.joblib")
    return _jsonable(metrics), _jsonable(ablations)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--output-dir", default="artifacts/baselines")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = {}
    all_ablations = {}
    for task in (1, 2, 3):
        dataset = load_task_records(args.data_root, task)
        log.info("Task %d: %d labelled, %d unlabelled skipped", task, len(dataset.labels), dataset.skipped_unlabelled)
        metrics, ablations = _survival(dataset, output_dir) if task == 3 else _classification(task, dataset, output_dir)
        all_metrics[f"task{task}"] = metrics
        all_ablations[f"task{task}"] = ablations
        primary = {key: value for key, value in metrics.items() if key not in {"per_class", "confusion_matrix"}}
        log.info("Task %d primary metrics: %s", task, primary)

    (output_dir / "metrics.json").write_text(json.dumps(all_metrics, indent=2))
    (output_dir / "ablations.json").write_text(json.dumps(all_ablations, indent=2))
    print(json.dumps(all_metrics, indent=2))


if __name__ == "__main__":
    main()
