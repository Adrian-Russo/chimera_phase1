"""Train and export a report-only Task 3 elastic-net Cox predictor.

The loader opens only structured prompts, clinical reports, and offline outcome
labels. Prediction artifacts are separate from training tables and CV outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold

from chimera_agent_baseline.baselines.data import CLINICAL_FILES, LABEL_FILES, TaskDataset, _Task3TrainingOutcome
from chimera_agent_baseline.baselines.models import harrell_c_index
from chimera_agent_baseline.evaluation.survival_metrics import metrics as survival_metrics
from chimera_agent_baseline.input.schema import validate_clinical_data, validate_structured_prompt
from chimera_agent_baseline.neural.compact_survival import FEATURE_NAMES, RISK_HORIZONS_MONTHS, numeric_features
from chimera_agent_baseline.neural.elastic_net_survival import ElasticNetClinicalSurvival
from chimera_agent_baseline.neural.report_survival_features import (
    REPORT_FEATURE_NAMES,
    REPORT_FEATURE_SCHEMA,
    report_numeric_features,
)
from chimera_agent_baseline.neural.train import _optimise_event_policy

CV_FOLDS = 5
DEFAULT_SEEDS = (42, 2026, 3401)
FEATURE_SETS = {
    "compact19": (FEATURE_NAMES, numeric_features),
    "report23": (REPORT_FEATURE_NAMES, report_numeric_features),
}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_clinical_task3_records(data_root: str | Path) -> TaskDataset:
    """Read labelled patient records without opening any embedding file."""
    cases_dir = Path(data_root) / "task3" / "agent_input"
    if not cases_dir.is_dir():
        raise FileNotFoundError(cases_dir)
    records, labels, case_ids = [], [], []
    skipped = 0
    for case_dir in sorted(path for path in cases_dir.iterdir() if path.is_dir()):
        label_path = case_dir / LABEL_FILES[3]
        if not label_path.is_file():
            skipped += 1
            continue
        try:
            prompt = validate_structured_prompt(_json(case_dir / "structured-prompt.json"), task=3)
            case_id = str(prompt["case_id"])
            if case_id != case_dir.name:
                raise ValueError("Structured prompt case_id does not match the patient directory")
            clinical = validate_clinical_data(_json(case_dir / CLINICAL_FILES[3]), task=3)
            if clinical.get("case_id") is not None and str(clinical["case_id"]) != case_id:
                raise ValueError("Clinical report case_id does not match the structured prompt")
            outcome = _Task3TrainingOutcome.model_validate(_json(label_path))
        except Exception as exc:
            raise ValueError(f"{case_dir}: invalid report-only Task 3 training record: {exc}") from exc
        if case_id in case_ids:
            raise ValueError(f"Duplicate Task 3 patient case_id: {case_id}")
        records.append({"case_id": case_id, "clinical": prompt, "extended_clinical": clinical, "features": {}})
        labels.append({"time": float(outcome.months_to_recurrence), "event": int(outcome.event)})
        case_ids.append(case_id)
    if not records:
        raise ValueError(f"No labelled Task 3 cases found in {cases_dir}")
    return TaskDataset(records, labels, case_ids, skipped)


def _c_index(targets: np.ndarray, months: np.ndarray) -> float | None:
    result = harrell_c_index(targets[:, 0], targets[:, 1], -months)
    return float(result) if np.isfinite(result) else None


def _metrics(targets: np.ndarray, months: np.ndarray) -> dict[str, Any]:
    events = targets[:, 1].astype(bool)
    return {
        **survival_metrics(targets, months),
        "pooled_c_index": _c_index(targets, months),
        "event_only_month_mae": float(np.mean(np.abs(months[events] - targets[events, 0]))),
    }


def _write_csv(path: Path, names: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(names)
        writer.writerows(rows)


def train_and_export(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    alpha: float = 10.0,
    l1_ratio: float = 0.01,
    feature_set: str = "report23",
    ranking_weight: float = 0.0,
    seeds: tuple[int, ...] | list[int] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Refit every CV fold and export a final model into a new directory."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Output directory must be new: {output_dir}")
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set: {feature_set}")
    if not np.isfinite(alpha) or alpha <= 0 or not np.isfinite(l1_ratio) or not 0 <= l1_ratio <= 1:
        raise ValueError("alpha must be positive and finite; l1_ratio must be within [0, 1]")
    if not np.isfinite(ranking_weight) or ranking_weight < 0:
        raise ValueError("ranking_weight must be nonnegative and finite")
    seeds = tuple(seeds)
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
    ):
        raise ValueError("seeds must contain distinct integers within [0, 2**32)")
    dataset = load_clinical_task3_records(data_root)
    targets = np.asarray([[label["time"], label["event"]] for label in dataset.labels], dtype=np.float64)
    events = targets[:, 1].astype(int)
    if np.bincount(events, minlength=2).min() < CV_FOLDS:
        raise ValueError("Five-fold stratified CV requires at least five event and five censored cases")
    feature_names, extractor = FEATURE_SETS[feature_set]
    raw_features = extractor(dataset.records)
    output_dir.mkdir(parents=True, exist_ok=False)
    training_dir = output_dir / "training"
    training_dir.mkdir()
    _write_csv(
        training_dir / "features.csv",
        ["case_id", *feature_names],
        (
            [case_id, *("" if np.isnan(value) else float(value) for value in row)]
            for case_id, row in zip(dataset.case_ids, raw_features, strict=True)
        ),
    )
    _write_csv(
        training_dir / "targets.csv",
        ["case_id", "time_months", "event"],
        (
            [case_id, float(target[0]), int(target[1])]
            for case_id, target in zip(dataset.case_ids, targets, strict=True)
        ),
    )

    hyperparameters = {
        "alpha": float(alpha), "l1_ratio": float(l1_ratio), "feature_set": feature_set,
        "ranking_weight": float(ranking_weight),
    }
    month_sum, score_sum = np.zeros(len(events)), np.zeros(len(events))
    risk_sum = np.zeros((len(events), 3))
    fold_scores, per_seed, manifests = [], [], []
    for seed in seeds:
        months, scores = np.zeros(len(events)), np.zeros(len(events))
        risks, coverage = np.zeros((len(events), 3)), np.zeros(len(events), dtype=int)
        splitter = StratifiedKFold(CV_FOLDS, shuffle=True, random_state=seed)
        for fold, (train, validation) in enumerate(splitter.split(np.zeros(len(events)), events), start=1):
            model = ElasticNetClinicalSurvival(**hyperparameters).fit(
                [dataset.records[index] for index in train], targets[train]
            )
            prediction = model.predict([dataset.records[index] for index in validation])
            months[validation], risks[validation], scores[validation] = (
                prediction["months"],
                prediction["risks"],
                prediction["score"],
            )
            coverage[validation] += 1
            fold_metrics = _metrics(targets[validation], prediction["months"])
            fold_scores.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "c_index": fold_metrics["pooled_c_index"],
                    "event_only_month_mae": fold_metrics["event_only_month_mae"],
                }
            )
            manifests.append(
                {"seed": seed, "fold": fold, "train_indices": train.tolist(), "validation_indices": validation.tolist()}
            )
        if not np.all(coverage == 1):
            raise RuntimeError("Every patient must receive exactly one OOF prediction per seed")
        if not all(np.isfinite(value).all() for value in (months, scores, risks)):
            raise RuntimeError("Cross-validation produced non-finite predictions")
        np.savez_compressed(training_dir / f"oof_s{seed}.npz", months=months, risks=risks, risk_score=scores)
        month_sum += months
        score_sum += scores
        risk_sum += risks
        per_seed.append({"seed": seed, **_metrics(targets, months)})

    months, risks, scores = month_sum / len(seeds), risk_sum / len(seeds), score_sum / len(seeds)
    policy = _optimise_event_policy(risks, events, RISK_HORIZONS_MONTHS)
    if not 0 <= policy["event_threshold"] <= 1:
        raise ValueError("Selected event threshold is outside the runtime probability contract")
    event_probabilities = risks[:, int(policy["event_horizon_index"])]
    predicted_events = (event_probabilities >= policy["event_threshold"]).astype(int)
    _write_csv(
        training_dir / "oof_predictions.csv",
        [
            "case_id",
            "predicted_months",
            "risk_score",
            "risk_12m",
            "risk_24m",
            "risk_60m",
            "event_probability",
            "predicted_event",
        ],
        (
            [
                case_id,
                float(months[i]),
                float(scores[i]),
                *risks[i].tolist(),
                float(event_probabilities[i]),
                int(predicted_events[i]),
            ]
            for i, case_id in enumerate(dataset.case_ids)
        ),
    )
    finite_fold_scores = [row["c_index"] for row in fold_scores if row["c_index"] is not None]
    metrics = {
        **_metrics(targets, months),
        "fold_c_index_mean": float(np.mean(finite_fold_scores)) if finite_fold_scores else None,
        "fold_c_index_std": float(np.std(finite_fold_scores)) if finite_fold_scores else None,
        "folds_without_comparable_pairs": len(fold_scores) - len(finite_fold_scores),
        "per_seed": per_seed,
    }
    _write_json(training_dir / "cv_metrics.json", {"metrics": metrics, "folds": fold_scores, "event_policy": policy})
    _write_json(training_dir / "folds.json", {"case_ids": dataset.case_ids, "splits": manifests})

    model = ElasticNetClinicalSurvival(**hyperparameters).fit(dataset.records, targets)
    joblib.dump(model, output_dir / "model.joblib")
    restored = joblib.load(output_dir / "model.joblib")
    expected, actual = model.predict(dataset.records), restored.predict(dataset.records)
    for key in ("months", "risks", "score"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=1e-12)
    feature_schema = {
        **(REPORT_FEATURE_SCHEMA if feature_set == "report23" else {}),
        "schema_version": 1,
        "feature_set": feature_set,
        "feature_names": list(feature_names),
        "n_features": len(feature_names),
        "dtype": "float64",
        "missing_value": "NaN in extraction; empty fields in features.csv; training-only median imputation",
        "source_files": ["structured-prompt.json", CLINICAL_FILES[3]],
        "uses_image_embeddings": False,
        "case_id_role": "row alignment only; never a model input",
    }
    metadata = {
        "task": 3,
        "predictor_type": "task3_elastic_net_cox_v1",
        "modalities": [],
        "bin_edges_months": RISK_HORIZONS_MONTHS.tolist(),
        "event_horizon_months": policy["event_horizon_months"],
        "event_threshold": policy["event_threshold"],
        "hyperparameters": hyperparameters,
        "feature_set": feature_set,
        "feature_schema_version": feature_schema.get("version", "compact19.v1"),
        "feature_names": list(feature_names),
        "n_training_cases": len(events),
        "n_events": int(events.sum()),
        "n_censored": int(len(events) - events.sum()),
        "skipped_unlabelled": dataset.skipped_unlabelled,
        "observed_training_time_range_months": [float(targets[:, 0].min()), float(targets[:, 0].max())],
        "time_grid_months": {"start": 0, "stop": 150, "step": 1},
        "months_semantics": (
            "Trapezoidal integral of survival over 0..150 months; remaining survival mass capped at 150"
        ),
        "metrics": metrics,
        "cross_validation": {"folds": CV_FOLDS, "seeds": list(seeds), "stratification": "observed event"},
        "metrics_interpretation": (
            "Development OOF diagnostics on the released training cohort; not independent test scores. "
            "AUC uses negative predicted months at 12/24/36/60 months, excludes early censoring, "
            "and is unweighted (not IPCW or a verified replica of the private platform evaluator)."
        ),
        "event_policy": policy,
        "event_policy_selection": "Horizon and threshold tuned on repeat-averaged development OOF labels",
        "input_schema": "Task3StructuredPrompt+Task3ClinicalData",
        "output_schema": "Task3PredictionFile(event,months_to_recurrence)",
        "uses_image_embeddings": False,
        "joblib_roundtrip_verified": True,
    }
    _write_json(output_dir / "feature_schema.json", feature_schema)
    _write_json(output_dir / "metadata.json", metadata)
    _write_json(
        training_dir / "training_config.json",
        {
            "data_root": str(Path(data_root).resolve()),
            "hyperparameters": hyperparameters,
            "cv_folds": CV_FOLDS,
            "seeds": list(seeds),
            "case_ids": dataset.case_ids,
        },
    )
    return metadata


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New artifact directory; existing paths are rejected"
    )
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--l1-ratio", type=float, default=0.01)
    parser.add_argument("--feature-set", choices=list(FEATURE_SETS), default="report23")
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args(argv)
    metadata = train_and_export(**vars(args))
    print(json.dumps({"output_dir": str(args.output_dir), "metrics": metadata["metrics"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
