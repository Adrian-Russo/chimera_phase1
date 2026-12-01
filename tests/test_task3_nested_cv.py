from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from chimera_agent_baseline.evaluation.task3_nested_cv import FixedRecipe, build_nested_folds, evaluate_nested_task3


def _synthetic_survival_cohort():
    case_ids = [f"case-{index:02d}" for index in range(30)]
    events = np.asarray([1] * 10 + [0] * 20)
    times = np.linspace(1.0, 90.0, len(case_ids))
    return case_ids, times, events


def test_nested_task3_folds_are_deterministic_disjoint_and_complete():
    case_ids, times, events = _synthetic_survival_cohort()

    first, first_manifest = build_nested_folds(case_ids, times, events, seed=17)
    second, second_manifest = build_nested_folds(case_ids, times, events, seed=17)

    assert first == second
    assert first_manifest == second_manifest
    assert len(first) == 5
    outer_validation = []
    for fold in first:
        outer_train = set(fold.outer_train)
        outer_test = set(fold.outer_validation)
        inner_train = set(fold.inner_train)
        inner_validation = set(fold.inner_validation)
        assert not outer_train & outer_test
        assert not inner_train & inner_validation
        assert inner_train | inner_validation == outer_train
        assert not (inner_train | inner_validation) & outer_test
        assert int(events[list(fold.outer_validation)].sum()) == 2
        outer_validation.extend(fold.outer_validation)
    assert sorted(outer_validation) == list(range(len(case_ids)))


def test_nested_task3_folds_require_five_members_per_event_stratum():
    case_ids = [f"case-{index:02d}" for index in range(12)]
    times = np.arange(1.0, 13.0)
    events = np.asarray([1] * 4 + [0] * 8)

    with pytest.raises(ValueError, match="at least five events"):
        build_nested_folds(case_ids, times, events)


def test_nested_task3_evaluator_rejects_non_five_fold_request():
    case_ids, times, events = _synthetic_survival_cohort()

    with pytest.raises(ValueError, match="exactly five"):
        build_nested_folds(case_ids, times, events, outer_folds=3)


def test_nested_task3_evaluator_refuses_deployment_artifact_directory():
    protected = Path(__file__).resolve().parents[1] / "model" / "predictors" / "nested-evaluation-must-not-write-here"

    with pytest.raises(ValueError, match="must not be inside deployed artifacts"):
        evaluate_nested_task3(
            data_root=Path("unused"),
            output_dir=protected,
            recipe=FixedRecipe(epochs=1, patience=1),
        )
