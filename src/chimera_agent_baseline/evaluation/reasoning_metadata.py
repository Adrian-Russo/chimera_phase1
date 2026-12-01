"""Evaluate the locally reproducible parts of Task 1/2 reasoning metadata.

This module intentionally does not import the runtime calibration or form-fill
code.  It supports two clearly labelled modes:

* ``diagnostic`` compares a normal output directory with released labels.  It
  is useful for debugging, but is not an out-of-fold estimate.
* ``oof`` consumes a pre-generated stratified fold manifest and reads each
  validation prediction only from ``repeat_XX/fold_YY`` below a candidate
  directory.  A provenance sidecar can be required to audit the training IDs.

The official semantic rationale and evidence-grounding judges are not part of
the release.  They are therefore reported as unavailable rather than replaced
with a misleading text-similarity proxy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedKFold

TASK_FILES: dict[int, tuple[str, str]] = {
    1: ("prostate-biopsy-decision.json", "prostate-biopsy-decision-reasoning.json"),
    2: ("prostate-treatment-decision.json", "prostate-treatment-decision-reasoning.json"),
}

TASK_LABELS: dict[int, tuple[str, ...]] = {
    1: ("no", "yes"),
    2: (
        "active_surveillance",
        "continued_surveillance",
        "watchful_waiting",
        "active_treatment",
    ),
}

WEIGHT_ORDER = {"not_used": 0, "noted": 1, "important": 2, "decisive": 3}
CONFIDENCE_ORDER = {"uncertain": 0, "borderline": 1, "clear": 2}
MANIFEST_SCHEMA_VERSION = 1


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc


def _root_value(payload: Any) -> str:
    if isinstance(payload, (str, int, bool)):
        return str(payload).lower()
    if isinstance(payload, dict):
        for key in ("root", "decision", "action"):
            if key in payload:
                return str(payload[key]).lower()
    raise ValueError(f"unsupported decision payload: {payload!r}")


def _normalise_label(task: int, payload: Any) -> str:
    value = _root_value(payload)
    if task == 1:
        aliases = {"true": "yes", "1": "yes", "false": "no", "0": "no"}
        value = aliases.get(value, value)
    if value not in TASK_LABELS[task]:
        raise ValueError(f"invalid Task {task} decision {value!r}")
    return value


def _validate_reasoning(payload: Any, *, source: Path) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError(f"{source}: reasoning payload must be an object")
    confidence = payload.get("confidence")
    if confidence not in CONFIDENCE_ORDER:
        raise ValueError(f"{source}: invalid confidence {confidence!r}")
    weights = payload.get("variable_weights")
    if not isinstance(weights, dict):
        raise ValueError(f"{source}: variable_weights must be an object")
    bad_weights = {key: value for key, value in weights.items() if value not in WEIGHT_ORDER}
    if bad_weights:
        raise ValueError(f"{source}: invalid variable weights {bad_weights!r}")
    reveals = payload.get("reveal_sequence")
    if not isinstance(reveals, list) or not all(isinstance(value, str) for value in reveals):
        raise ValueError(f"{source}: reveal_sequence must be a list of strings")
    return {
        "confidence": confidence,
        "variable_weights": dict(weights),
        "reveal_sequence": list(reveals),
        "free_text": payload.get("free_text"),
    }


def load_references(
    data_root: Path | str,
    *,
    tasks: Sequence[int] = (1, 2),
    excluded_case_ids: Iterable[str] = (),
) -> dict[int, dict[str, dict[str, Any]]]:
    """Load released Task 1/2 labels and reasoning, excluding exact case IDs."""

    data_root = Path(data_root).expanduser().resolve()
    excluded = set(excluded_case_ids)
    references: dict[int, dict[str, dict[str, Any]]] = {}
    for task in tasks:
        if task not in TASK_FILES:
            raise ValueError(f"only Tasks 1 and 2 are supported, got {task}")
        case_root = data_root / f"task{task}" / "agent_input"
        if not case_root.is_dir():
            raise FileNotFoundError(f"reference directory not found: {case_root}")
        decision_name, reasoning_name = TASK_FILES[task]
        task_refs: dict[str, dict[str, Any]] = {}
        for case_dir in sorted(path for path in case_root.iterdir() if path.is_dir()):
            case_id = case_dir.name
            if case_id in excluded:
                continue
            decision_path = case_dir / decision_name
            reasoning_path = case_dir / reasoning_name
            if not (decision_path.is_file() and reasoning_path.is_file()):
                continue
            task_refs[case_id] = {
                "case_id": case_id,
                "task": task,
                "decision": _normalise_label(task, _read_json(decision_path)),
                "reasoning": _validate_reasoning(_read_json(reasoning_path), source=reasoning_path),
            }
        if not task_refs:
            raise FileNotFoundError(f"no labelled Task {task} references found below {case_root}")
        references[task] = task_refs
    return references


def _reference_fingerprint(task_refs: dict[str, dict[str, Any]]) -> str:
    rows = [(case_id, task_refs[case_id]["decision"]) for case_id in sorted(task_refs)]
    payload = json.dumps(rows, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(payload).hexdigest()


def _manifest_digest(payload: dict[str, Any]) -> str:
    digest_payload = {key: value for key, value in payload.items() if key != "manifest_sha256"}
    canonical = json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def build_fold_manifest(
    references: dict[int, dict[str, dict[str, Any]]],
    *,
    requested_folds: int = 5,
    repeats: int = 5,
    seed: int = 42,
    excluded_case_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """Create deterministic case-level stratified folds without storing labels.

    Task 1 is capped at five folds.  Every task is additionally capped at its
    rarest class count, which makes the released Task 2 data a two-fold split.
    """

    if requested_folds < 2:
        raise ValueError("requested_folds must be at least 2")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "kind": "chimera_reasoning_metadata_folds",
        "seed": seed,
        "requested_folds": requested_folds,
        "repeats": repeats,
        "excluded_case_ids": sorted(set(excluded_case_ids)),
        "prediction_layout": "repeat_{repeat:02d}/fold_{fold:02d}/task{task}/{case_id}",
        "tasks": {},
    }
    for task, task_refs in sorted(references.items()):
        case_ids = sorted(task_refs)
        labels = [task_refs[case_id]["decision"] for case_id in case_ids]
        counts = Counter(labels)
        rarest_count = min(counts.values())
        task_cap = 5 if task == 1 else requested_folds
        effective_folds = min(requested_folds, task_cap, rarest_count)
        if effective_folds < 2:
            raise ValueError(
                f"Task {task} cannot be stratified after exclusions: rarest class has {rarest_count} case(s)"
            )

        folds: list[dict[str, Any]] = []
        for repeat in range(repeats):
            splitter = StratifiedKFold(
                n_splits=effective_folds,
                shuffle=True,
                random_state=seed + repeat,
            )
            for fold, (train_indices, validation_indices) in enumerate(splitter.split(case_ids, labels)):
                train_ids = sorted(case_ids[index] for index in train_indices)
                validation_ids = sorted(case_ids[index] for index in validation_indices)
                folds.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "prediction_subdir": f"repeat_{repeat:02d}/fold_{fold:02d}",
                        "train_ids": train_ids,
                        "validation_ids": validation_ids,
                    }
                )
        cap_reasons: list[str] = []
        if task == 1 and requested_folds > 5:
            cap_reasons.append("task1_maximum_5")
        if rarest_count < min(requested_folds, task_cap):
            cap_reasons.append("rarest_class_count")
        manifest["tasks"][str(task)] = {
            "n_cases": len(case_ids),
            "label_counts": dict(sorted(counts.items())),
            "reference_fingerprint_sha256": _reference_fingerprint(task_refs),
            "effective_folds": effective_folds,
            "cap_reasons": cap_reasons,
            "folds": folds,
        }
    manifest["manifest_sha256"] = _manifest_digest(manifest)
    return manifest


def load_manifest(path: Path | str) -> dict[str, Any]:
    path = Path(path).expanduser().resolve()
    manifest = _read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported fold manifest")
    expected = manifest.get("manifest_sha256")
    actual = _manifest_digest(manifest)
    if expected != actual:
        raise ValueError(f"{path}: manifest checksum mismatch (expected {expected!r}, computed {actual})")
    return manifest


def _verify_manifest_references(manifest: dict[str, Any], references: dict[int, dict[str, dict[str, Any]]]) -> None:
    for task, task_refs in references.items():
        task_manifest = manifest.get("tasks", {}).get(str(task))
        if not isinstance(task_manifest, dict):
            raise ValueError(f"manifest does not contain Task {task}")
        expected = task_manifest.get("reference_fingerprint_sha256")
        actual = _reference_fingerprint(task_refs)
        if expected != actual:
            raise ValueError(f"Task {task} references do not match the manifest; exclusions or released labels differ")


def _candidate_case_dir(root: Path, task: int, case_id: str) -> Path | None:
    choices = (
        root / f"task{task}" / case_id,
        root / case_id,
        root / f"task{task}" / "agent_output" / case_id,
    )
    for path in choices:
        if path.is_dir():
            return path
    return None


def _load_candidate_case(root: Path, task: int, case_id: str) -> tuple[dict[str, Any] | None, str | None]:
    case_dir = _candidate_case_dir(root, task, case_id)
    if case_dir is None:
        return None, "case directory not found"
    decision_name, reasoning_name = TASK_FILES[task]
    decision_path = case_dir / decision_name
    reasoning_path = case_dir / reasoning_name
    record: dict[str, Any] = {"case_id": case_id, "task": task}
    errors: list[str] = []
    if decision_path.is_file():
        try:
            record["decision"] = _normalise_label(task, _read_json(decision_path))
        except ValueError as exc:
            errors.append(str(exc))
    else:
        errors.append(f"missing {decision_name}")
    if reasoning_path.is_file():
        try:
            record["reasoning"] = _validate_reasoning(_read_json(reasoning_path), source=reasoning_path)
        except ValueError as exc:
            errors.append(str(exc))
    else:
        errors.append(f"missing {reasoning_name}")
    if "decision" not in record and "reasoning" not in record:
        return None, "; ".join(errors)
    return record, "; ".join(errors) if errors else None


def _safe_quadratic_kappa(y_true: list[int], y_pred: list[int], labels: list[int]) -> float | None:
    if len(y_true) < 2 or len(set(y_true) | set(y_pred)) < 2:
        return None
    value = float(cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic"))
    return value if math.isfinite(value) else None


def _binary_f1(y_true: list[int], y_pred: list[int]) -> float:
    return float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))


def _score_records(task: int, records: list[dict[str, Any]]) -> dict[str, Any]:
    n_expected = len(records)
    decision_true: list[str] = []
    decision_pred: list[str] = []
    confidence_true: list[int] = []
    confidence_pred: list[int] = []
    weight_true: list[int] = []
    weight_pred: list[int] = []
    weight_similarity_sum = 0.0
    n_expected_weights = 0
    salient_true: list[int] = []
    salient_pred: list[int] = []
    reveal_tp = 0
    reveal_predicted = 0
    reveal_expected = 0
    reveal_case_precisions: list[float] = []
    n_reasoning = 0
    n_decisions = 0

    for row in records:
        reference = row["reference"]
        candidate = row.get("candidate")
        if candidate is not None and "decision" in candidate:
            decision_true.append(reference["decision"])
            decision_pred.append(candidate["decision"])
            n_decisions += 1

        reference_reasoning = reference["reasoning"]
        candidate_reasoning = candidate.get("reasoning") if candidate is not None else None
        if candidate_reasoning is not None:
            n_reasoning += 1
            confidence_true.append(CONFIDENCE_ORDER[reference_reasoning["confidence"]])
            confidence_pred.append(CONFIDENCE_ORDER[candidate_reasoning["confidence"]])

        candidate_weights = candidate_reasoning["variable_weights"] if candidate_reasoning else {}
        for variable, reference_weight in reference_reasoning["variable_weights"].items():
            n_expected_weights += 1
            true_level = WEIGHT_ORDER[reference_weight]
            candidate_weight = candidate_weights.get(variable)
            if candidate_weight in WEIGHT_ORDER:
                pred_level = WEIGHT_ORDER[candidate_weight]
                weight_true.append(true_level)
                weight_pred.append(pred_level)
                weight_similarity_sum += 1.0 - abs(true_level - pred_level) / 3.0
            salient_true.append(int(true_level >= WEIGHT_ORDER["important"]))
            salient_pred.append(
                int(candidate_weight in WEIGHT_ORDER and WEIGHT_ORDER[candidate_weight] >= WEIGHT_ORDER["important"])
            )

        expected_reveals = set(reference_reasoning["reveal_sequence"])
        predicted_reveals = set(candidate_reasoning["reveal_sequence"]) if candidate_reasoning else set()
        intersection = len(expected_reveals & predicted_reveals)
        reveal_tp += intersection
        reveal_predicted += len(predicted_reveals)
        reveal_expected += len(expected_reveals)
        if predicted_reveals:
            reveal_case_precisions.append(intersection / len(predicted_reveals))
        else:
            reveal_case_precisions.append(1.0 if not expected_reveals else 0.0)

    decision_metrics: dict[str, Any] = {
        "n_available": n_decisions,
        "coverage": n_decisions / n_expected if n_expected else 0.0,
        "accuracy": None,
        "f1_yes": None,
        "weighted_f1": None,
    }
    if decision_true:
        decision_metrics["accuracy"] = float(accuracy_score(decision_true, decision_pred))
        if task == 1:
            decision_metrics["f1_yes"] = float(f1_score(decision_true, decision_pred, pos_label="yes", zero_division=0))
        else:
            decision_metrics["weighted_f1"] = float(
                f1_score(
                    decision_true,
                    decision_pred,
                    labels=list(TASK_LABELS[2]),
                    average="weighted",
                    zero_division=0,
                )
            )

    confidence_agreement = (
        sum(left == right for left, right in zip(confidence_true, confidence_pred, strict=True)) / len(confidence_true)
        if confidence_true
        else None
    )
    reveal_precision = reveal_tp / reveal_predicted if reveal_predicted else None
    reveal_recall = reveal_tp / reveal_expected if reveal_expected else None
    if reveal_precision is None or reveal_recall is None or reveal_precision + reveal_recall == 0:
        reveal_f1 = None if reveal_precision is None or reveal_recall is None else 0.0
    else:
        reveal_f1 = 2 * reveal_precision * reveal_recall / (reveal_precision + reveal_recall)

    return {
        "n_expected_occurrences": n_expected,
        "decision": decision_metrics,
        "confidence": {
            "n_available": len(confidence_true),
            "coverage": len(confidence_true) / n_expected if n_expected else 0.0,
            "exact_agreement": confidence_agreement,
            "quadratic_weighted_kappa": _safe_quadratic_kappa(
                confidence_true, confidence_pred, list(CONFIDENCE_ORDER.values())
            ),
            "kappa_note": (
                None
                if len(confidence_true) >= 2 and len(set(confidence_true) | set(confidence_pred)) >= 2
                else "unavailable: fewer than two observations or only one observed category"
            ),
        },
        "variable_weights": {
            "n_expected_ratings": n_expected_weights,
            "n_available_ratings": len(weight_true),
            "coverage": len(weight_true) / n_expected_weights if n_expected_weights else 0.0,
            "ordinal_similarity": (weight_similarity_sum / len(weight_true) if weight_true else None),
            "coverage_adjusted_ordinal_similarity": (
                weight_similarity_sum / n_expected_weights if n_expected_weights else None
            ),
            "exact_agreement": (
                sum(left == right for left, right in zip(weight_true, weight_pred, strict=True)) / len(weight_true)
                if weight_true
                else None
            ),
            "quadratic_weighted_kappa": _safe_quadratic_kappa(weight_true, weight_pred, list(WEIGHT_ORDER.values())),
            "important_or_decisive_f1": _binary_f1(salient_true, salient_pred) if salient_true else None,
        },
        "reveals": {
            "true_positive_items": reveal_tp,
            "predicted_items": reveal_predicted,
            "expected_items": reveal_expected,
            "micro_precision": reveal_precision,
            "micro_recall": reveal_recall,
            "micro_f1": reveal_f1,
            "mean_case_precision_empty_is_correct_only_when_reference_empty": (
                sum(reveal_case_precisions) / len(reveal_case_precisions) if reveal_case_precisions else None
            ),
        },
        "unavailable_official_metrics": {
            "rationale": "not computed: the official semantic rationale judge is not released",
            "grounding": "not computed: the official evidence-grounding judge is not released",
        },
    }


def _validate_provenance(
    fold_root: Path,
    *,
    task: int,
    fold_entry: dict[str, Any],
    manifest_sha256: str,
    required: bool,
) -> bool:
    provenance_path = fold_root / f"task{task}" / "oof-provenance.json"
    if not provenance_path.is_file():
        if required:
            raise ValueError(f"required provenance sidecar not found: {provenance_path}")
        return False
    payload = _read_json(provenance_path)
    if not isinstance(payload, dict):
        raise ValueError(f"{provenance_path}: expected an object")
    expected_fields = {
        "manifest_sha256": manifest_sha256,
        "task": task,
        "repeat": fold_entry["repeat"],
        "fold": fold_entry["fold"],
    }
    for key, expected in expected_fields.items():
        if payload.get(key) != expected:
            raise ValueError(f"{provenance_path}: {key} must be {expected!r}, got {payload.get(key)!r}")
    trained_ids = payload.get("training_case_ids")
    if not isinstance(trained_ids, list) or not all(isinstance(value, str) for value in trained_ids):
        raise ValueError(f"{provenance_path}: training_case_ids must be a list of strings")
    if set(trained_ids) != set(fold_entry["train_ids"]):
        raise ValueError(f"{provenance_path}: training_case_ids do not exactly match the manifest")
    if set(trained_ids) & set(fold_entry["validation_ids"]):
        raise ValueError(f"{provenance_path}: validation IDs occur in training_case_ids")
    return True


def _diagnostic_records(
    candidate_root: Path,
    task: int,
    task_refs: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    records: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []
    for case_id, reference in sorted(task_refs.items()):
        candidate, error = _load_candidate_case(candidate_root, task, case_id)
        records.append({"case_id": case_id, "reference": reference, "candidate": candidate})
        if error:
            issues.append({"case_id": case_id, "location": str(candidate_root), "issue": error})
    return records, issues


def _oof_records(
    candidate_root: Path,
    task: int,
    task_refs: dict[str, dict[str, Any]],
    manifest: dict[str, Any],
    *,
    require_provenance: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], int, int]:
    records: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []
    verified_folds = 0
    task_manifest = manifest["tasks"][str(task)]
    folds = task_manifest["folds"]
    for fold_entry in folds:
        fold_root = candidate_root / fold_entry["prediction_subdir"]
        if _validate_provenance(
            fold_root,
            task=task,
            fold_entry=fold_entry,
            manifest_sha256=manifest["manifest_sha256"],
            required=require_provenance,
        ):
            verified_folds += 1
        for case_id in fold_entry["validation_ids"]:
            reference = task_refs.get(case_id)
            if reference is None:
                raise ValueError(f"manifest validation ID {case_id!r} has no Task {task} reference")
            candidate, error = _load_candidate_case(fold_root, task, case_id)
            records.append(
                {
                    "case_id": case_id,
                    "repeat": fold_entry["repeat"],
                    "fold": fold_entry["fold"],
                    "reference": reference,
                    "candidate": candidate,
                }
            )
            if error:
                issues.append({"case_id": case_id, "location": str(fold_root), "issue": error})
    return records, issues, verified_folds, len(folds)


def evaluate_candidates(
    references: dict[int, dict[str, dict[str, Any]]],
    candidates: dict[str, Path | str],
    *,
    manifest: dict[str, Any] | None = None,
    require_provenance: bool = False,
) -> dict[str, Any]:
    """Compare one or more output roots using diagnostic or strict fold layout."""

    if not candidates:
        raise ValueError("at least one candidate is required")
    if require_provenance and manifest is None:
        raise ValueError("require_provenance needs a fold manifest")
    if manifest is not None:
        _verify_manifest_references(manifest, references)

    mode = "oof_validation" if manifest is not None else "released_label_diagnostic_not_oof"
    report: dict[str, Any] = {
        "schema_version": 1,
        "evaluation_mode": mode,
        "leakage_assurance": (
            "provenance_required_and_verified_per_fold"
            if require_provenance
            else (
                "fold_layout_validation_ids_only; training provenance is not independently verified"
                if manifest is not None
                else "none; candidates may have been tuned or trained on these released labels"
            )
        ),
        "metric_definitions": {
            "ordinal_variable_weight_similarity": "mean(1 - abs(reference_level - prediction_level) / 3)",
            "important_or_decisive_f1": "binary micro F1 across case-variable pairs at weight >= important",
            "reveal_precision": "exact section-name overlap; duplicate reveal names are collapsed per case",
        },
        "candidates": {},
    }
    if manifest is not None:
        report["manifest_sha256"] = manifest["manifest_sha256"]

    for name, root_value in candidates.items():
        root = Path(root_value).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"candidate {name!r} is not a directory: {root}")
        candidate_report: dict[str, Any] = {"path": str(root), "tasks": {}}
        for task, task_refs in sorted(references.items()):
            if manifest is None:
                records, issues = _diagnostic_records(root, task, task_refs)
                verified_folds = total_folds = 0
            else:
                records, issues, verified_folds, total_folds = _oof_records(
                    root,
                    task,
                    task_refs,
                    manifest,
                    require_provenance=require_provenance,
                )
            metrics = _score_records(task, records)
            metrics["n_unique_cases"] = len({row["case_id"] for row in records})
            metrics["n_issues"] = len(issues)
            metrics["issues"] = issues
            if manifest is not None:
                metrics["provenance_sidecars_verified"] = verified_folds
                metrics["folds_evaluated"] = total_folds
            candidate_report["tasks"][str(task)] = metrics
        report["candidates"][name] = candidate_report
    return report


def _load_exclusion_file(path: Path | None) -> set[str]:
    if path is None:
        return set()
    path = path.expanduser().resolve()
    if path.suffix.lower() == ".json":
        payload = _read_json(path)
        if isinstance(payload, dict):
            payload = payload.get("excluded_case_ids", payload.get("case_ids"))
        if not isinstance(payload, list) or not all(isinstance(value, str) for value in payload):
            raise ValueError(f"{path}: expected a JSON string list or a case_ids object")
        return set(payload)
    values: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", maxsplit=1)[0]
        values.update(token for token in re.split(r"[\s,]+", line.strip()) if token)
    return values


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except FileExistsError as exc:
        raise FileExistsError(f"refusing to overwrite existing file: {path}") from exc


def _parse_candidate(value: str) -> tuple[str, Path]:
    if "=" not in value:
        path = Path(value).expanduser()
        return path.name, path
    name, raw_path = value.split("=", maxsplit=1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("candidate must be NAME=PATH or PATH")
    return name, Path(raw_path).expanduser()


def _tasks(values: Sequence[int]) -> tuple[int, ...]:
    unique = tuple(dict.fromkeys(values))
    bad = [task for task in unique if task not in TASK_FILES]
    if bad:
        raise ValueError(f"only Tasks 1 and 2 are supported, got {bad}")
    return unique


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Leakage-aware local validation of CHIMERA Task 1/2 reasoning metadata."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    manifest_parser = subparsers.add_parser("manifest", help="create deterministic stratified folds")
    manifest_parser.add_argument("--data-root", type=Path, default=Path("data"))
    manifest_parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2])
    manifest_parser.add_argument("--folds", type=int, default=5)
    manifest_parser.add_argument("--repeats", type=int, default=5)
    manifest_parser.add_argument("--seed", type=int, default=42)
    manifest_parser.add_argument("--exclude-id", action="append", default=[])
    manifest_parser.add_argument("--exclude-file", type=Path)
    manifest_parser.add_argument("--output", type=Path, required=True)

    evaluate_parser = subparsers.add_parser("evaluate", help="compare one or more candidate output roots")
    evaluate_parser.add_argument("--data-root", type=Path, default=Path("data"))
    evaluate_parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2])
    evaluate_parser.add_argument(
        "--candidate",
        action="append",
        required=True,
        help="NAME=PATH (repeat to compare candidates); PATH alone uses its basename",
    )
    evaluate_parser.add_argument("--manifest", type=Path)
    evaluate_parser.add_argument("--require-provenance", action="store_true")
    evaluate_parser.add_argument("--exclude-id", action="append", default=[])
    evaluate_parser.add_argument("--exclude-file", type=Path)
    evaluate_parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    tasks = _tasks(args.tasks)
    exclusions = set(args.exclude_id) | _load_exclusion_file(args.exclude_file)

    if args.command == "manifest":
        references = load_references(args.data_root, tasks=tasks, excluded_case_ids=exclusions)
        manifest = build_fold_manifest(
            references,
            requested_folds=args.folds,
            repeats=args.repeats,
            seed=args.seed,
            excluded_case_ids=exclusions,
        )
        _write_new_json(args.output, manifest)
        print(f"wrote new fold manifest: {args.output.expanduser().resolve()}")
        for task in tasks:
            task_manifest = manifest["tasks"][str(task)]
            print(
                f"Task {task}: {task_manifest['n_cases']} cases, "
                f"{task_manifest['effective_folds']} folds x {args.repeats} repeats"
            )
        return 0

    manifest = load_manifest(args.manifest) if args.manifest else None
    if manifest is not None and exclusions:
        parser.error("--exclude-id/--exclude-file must be baked into the manifest, not supplied at evaluation")
    if manifest is not None:
        exclusions = set(manifest.get("excluded_case_ids", []))
    references = load_references(args.data_root, tasks=tasks, excluded_case_ids=exclusions)
    candidates: dict[str, Path] = {}
    for value in args.candidate:
        name, path = _parse_candidate(value)
        if name in candidates:
            parser.error(f"duplicate candidate name: {name}")
        candidates[name] = path
    report = evaluate_candidates(
        references,
        candidates,
        manifest=manifest,
        require_provenance=args.require_provenance,
    )
    if args.output:
        _write_new_json(args.output, report)
        print(f"wrote new evaluation report: {args.output.expanduser().resolve()}")
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
