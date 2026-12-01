from __future__ import annotations

import json
from pathlib import Path

import pytest

from chimera_agent_baseline.evaluation.reasoning_metadata import (
    TASK_FILES,
    _write_new_json,
    build_fold_manifest,
    evaluate_candidates,
    load_manifest,
    load_references,
)

TASK_WEIGHTS = {
    1: {"psa": "decisive", "pirads": "important"},
    2: {"psa": "important", "bx_isup": "decisive"},
}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_case(
    root: Path,
    *,
    task: int,
    case_id: str,
    decision: str,
    confidence: str = "clear",
    weights: dict[str, str] | None = None,
    reveals: list[str] | None = None,
) -> None:
    decision_name, reasoning_name = TASK_FILES[task]
    case_dir = root / f"task{task}" / "agent_input" / case_id
    _write_json(case_dir / decision_name, decision)
    _write_json(
        case_dir / reasoning_name,
        {
            "confidence": confidence,
            "variable_weights": weights or TASK_WEIGHTS[task],
            "reveal_sequence": reveals or [],
            "free_text": "Reference reasoning long enough for the challenge socket.",
        },
    )


def _write_candidate(
    root: Path,
    *,
    task: int,
    case_id: str,
    decision: str,
    confidence: str,
    weights: dict[str, str],
    reveals: list[str],
) -> None:
    decision_name, reasoning_name = TASK_FILES[task]
    case_dir = root / f"task{task}" / case_id
    _write_json(case_dir / decision_name, decision)
    _write_json(
        case_dir / reasoning_name,
        {
            "confidence": confidence,
            "variable_weights": weights,
            "reveal_sequence": reveals,
            "free_text": "Candidate reasoning long enough for the challenge socket.",
        },
    )


def _reference_tree(tmp_path: Path) -> Path:
    data_root = tmp_path / "data"
    for index in range(10):
        _write_case(
            data_root,
            task=1,
            case_id=f"P{index:02d}",
            decision="yes" if index < 5 else "no",
        )
    task2_labels = [
        "active_surveillance",
        "active_surveillance",
        "active_surveillance",
        "continued_surveillance",
        "continued_surveillance",
        "continued_surveillance",
        "active_treatment",
        "active_treatment",
        "active_treatment",
        "watchful_waiting",
        "watchful_waiting",
    ]
    for index, label in enumerate(task2_labels):
        _write_case(data_root, task=2, case_id=f"T2-{index:03d}", decision=label)
    return data_root


def test_manifest_caps_task1_at_five_and_task2_at_rarest_class(tmp_path: Path) -> None:
    data_root = _reference_tree(tmp_path)
    excluded = {"P00", "T2-000"}
    references = load_references(data_root, excluded_case_ids=excluded)
    manifest = build_fold_manifest(
        references,
        requested_folds=9,
        repeats=2,
        seed=7,
        excluded_case_ids=excluded,
    )

    assert manifest["tasks"]["1"]["effective_folds"] == 4
    assert manifest["tasks"]["1"]["cap_reasons"] == ["task1_maximum_5", "rarest_class_count"]
    assert manifest["tasks"]["2"]["effective_folds"] == 2
    assert manifest["tasks"]["2"]["cap_reasons"] == ["rarest_class_count"]

    for task in (1, 2):
        folds = manifest["tasks"][str(task)]["folds"]
        task_ids = set(references[task])
        for repeat in range(2):
            repeat_folds = [entry for entry in folds if entry["repeat"] == repeat]
            validation_ids = [case_id for entry in repeat_folds for case_id in entry["validation_ids"]]
            assert set(validation_ids) == task_ids
            assert len(validation_ids) == len(set(validation_ids))
            for entry in repeat_folds:
                assert not (set(entry["train_ids"]) & set(entry["validation_ids"]))
                assert set(entry["train_ids"]) | set(entry["validation_ids"]) == task_ids
                assert not (excluded & set(entry["train_ids"]))
                assert not (excluded & set(entry["validation_ids"]))


def test_task1_maximum_five_is_recorded_when_classes_are_large_enough(tmp_path: Path) -> None:
    data_root = _reference_tree(tmp_path)
    references = load_references(data_root, tasks=(1,))
    manifest = build_fold_manifest(references, requested_folds=9, repeats=1)

    assert manifest["tasks"]["1"]["effective_folds"] == 5
    assert manifest["tasks"]["1"]["cap_reasons"] == ["task1_maximum_5"]


def test_manifest_is_deterministic_and_checksum_protected(tmp_path: Path) -> None:
    data_root = _reference_tree(tmp_path)
    references = load_references(data_root)
    first = build_fold_manifest(references, requested_folds=5, repeats=2, seed=19)
    second = build_fold_manifest(references, requested_folds=5, repeats=2, seed=19)
    assert first == second

    manifest_path = tmp_path / "folds.json"
    _write_json(manifest_path, first)
    assert load_manifest(manifest_path) == first

    first["seed"] = 999
    _write_json(manifest_path, first)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_manifest(manifest_path)


def test_diagnostic_metrics_are_explicit_and_reproducible(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _write_case(
        data_root,
        task=1,
        case_id="P1",
        decision="yes",
        confidence="clear",
        weights={"psa": "decisive", "pirads": "important"},
        reveals=["radiology_report"],
    )
    _write_case(
        data_root,
        task=1,
        case_id="P2",
        decision="no",
        confidence="uncertain",
        weights={"psa": "not_used", "pirads": "noted"},
    )
    candidate_root = tmp_path / "candidate"
    _write_candidate(
        candidate_root,
        task=1,
        case_id="P1",
        decision="yes",
        confidence="clear",
        weights={"psa": "decisive", "pirads": "important"},
        reveals=["radiology_report"],
    )
    _write_candidate(
        candidate_root,
        task=1,
        case_id="P2",
        decision="yes",
        confidence="borderline",
        weights={"psa": "noted", "pirads": "decisive"},
        reveals=["laboratory_results"],
    )

    references = load_references(data_root, tasks=(1,))
    report = evaluate_candidates(references, {"candidate": candidate_root})
    task = report["candidates"]["candidate"]["tasks"]["1"]

    assert report["evaluation_mode"] == "released_label_diagnostic_not_oof"
    assert report["leakage_assurance"].startswith("none")
    assert task["decision"]["f1_yes"] == pytest.approx(2 / 3)
    assert task["confidence"]["exact_agreement"] == pytest.approx(0.5)
    assert task["variable_weights"]["ordinal_similarity"] == pytest.approx(0.75)
    assert task["variable_weights"]["coverage_adjusted_ordinal_similarity"] == pytest.approx(0.75)
    assert task["variable_weights"]["important_or_decisive_f1"] == pytest.approx(0.8)
    assert task["reveals"]["micro_precision"] == pytest.approx(0.5)
    assert task["unavailable_official_metrics"]["rationale"].startswith("not computed")
    assert task["unavailable_official_metrics"]["grounding"].startswith("not computed")


def test_oof_evaluation_reads_validation_fold_outputs_and_audits_provenance(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    for index, decision in enumerate(("yes", "yes", "no", "no")):
        _write_case(data_root, task=1, case_id=f"P{index}", decision=decision)
    references = load_references(data_root, tasks=(1,))
    manifest = build_fold_manifest(references, requested_folds=2, repeats=1, seed=3)
    candidate_root = tmp_path / "oof_candidate"

    # A deliberately wrong root-level prediction must not be used in OOF mode.
    for case_id in references[1]:
        _write_candidate(
            candidate_root,
            task=1,
            case_id=case_id,
            decision="no" if references[1][case_id]["decision"] == "yes" else "yes",
            confidence="uncertain",
            weights={"psa": "not_used", "pirads": "not_used"},
            reveals=[],
        )

    for entry in manifest["tasks"]["1"]["folds"]:
        fold_root = candidate_root / entry["prediction_subdir"]
        for case_id in entry["validation_ids"]:
            reference = references[1][case_id]
            _write_candidate(
                fold_root,
                task=1,
                case_id=case_id,
                decision=reference["decision"],
                confidence=reference["reasoning"]["confidence"],
                weights=reference["reasoning"]["variable_weights"],
                reveals=reference["reasoning"]["reveal_sequence"],
            )
        _write_json(
            fold_root / "task1" / "oof-provenance.json",
            {
                "manifest_sha256": manifest["manifest_sha256"],
                "task": 1,
                "repeat": entry["repeat"],
                "fold": entry["fold"],
                "training_case_ids": entry["train_ids"],
            },
        )

    report = evaluate_candidates(
        references,
        {"oof": candidate_root},
        manifest=manifest,
        require_provenance=True,
    )
    task = report["candidates"]["oof"]["tasks"]["1"]
    assert report["evaluation_mode"] == "oof_validation"
    assert report["leakage_assurance"] == "provenance_required_and_verified_per_fold"
    assert task["decision"]["f1_yes"] == 1.0
    assert task["provenance_sidecars_verified"] == 2
    assert task["folds_evaluated"] == 2

    first_entry = manifest["tasks"]["1"]["folds"][0]
    bad_sidecar = candidate_root / first_entry["prediction_subdir"] / "task1" / "oof-provenance.json"
    payload = json.loads(bad_sidecar.read_text(encoding="utf-8"))
    payload["training_case_ids"].append(first_entry["validation_ids"][0])
    _write_json(bad_sidecar, payload)
    with pytest.raises(ValueError, match="training_case_ids"):
        evaluate_candidates(
            references,
            {"oof": candidate_root},
            manifest=manifest,
            require_provenance=True,
        )


def test_missing_candidate_is_coverage_penalised(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    _write_case(data_root, task=1, case_id="P1", decision="yes")
    _write_case(data_root, task=1, case_id="P2", decision="no")
    candidate_root = tmp_path / "candidate"
    _write_candidate(
        candidate_root,
        task=1,
        case_id="P1",
        decision="yes",
        confidence="clear",
        weights=TASK_WEIGHTS[1],
        reveals=[],
    )
    references = load_references(data_root, tasks=(1,))
    task = evaluate_candidates(references, {"candidate": candidate_root})["candidates"]["candidate"]["tasks"]["1"]

    assert task["decision"]["coverage"] == 0.5
    assert task["variable_weights"]["coverage"] == 0.5
    assert task["variable_weights"]["ordinal_similarity"] == 1.0
    assert task["variable_weights"]["coverage_adjusted_ordinal_similarity"] == 0.5
    assert task["n_issues"] == 1


def test_new_json_writer_refuses_to_overwrite(tmp_path: Path) -> None:
    output = tmp_path / "report.json"
    _write_new_json(output, {"version": 1})
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _write_new_json(output, {"version": 2})
    assert json.loads(output.read_text(encoding="utf-8")) == {"version": 1}
