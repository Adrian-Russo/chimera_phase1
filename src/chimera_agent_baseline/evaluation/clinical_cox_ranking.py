"""Report-only nested development comparison of Cox and horizon ranking.

The wire-compatible risk is -predicted_months. The observable-status AUC
excludes early censoring; it is explicitly NOT an IPCW estimate or a verified
copy of the private challenge evaluator. All tuning stays inside outer train.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from chimera_agent_baseline.evaluation.survival_metrics import metrics
from chimera_agent_baseline.neural.elastic_net_survival import ElasticNetClinicalSurvival
from chimera_agent_baseline.neural.train_clinical_survival import load_clinical_task3_records

HORIZONS = (12, 24, 36, 60)
BASELINE = {"alpha": 10.0, "l1_ratio": 0.01, "feature_set": "report23", "ranking_weight": 0.0}
CANDIDATES = [
    {**BASELINE, "alpha": alpha, "l1_ratio": l1, "ranking_weight": ranking}
    for alpha in (0.1, 1.0, 10.0)
    for l1 in (0.01, 0.1)
    for ranking in (0.0, 1.0, 5.0)
]


def cross_validate(records, targets, config, *, seed, folds=3):
    months = np.zeros(len(targets))
    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for train, test in split.split(np.zeros(len(targets)), targets[:, 1]):
        model = ElasticNetClinicalSurvival(**config).fit([records[i] for i in train], targets[train])
        months[test] = model.predict([records[i] for i in test])["months"]
    return months


def select(records, targets, seed):
    results = []
    for config in CANDIDATES:
        result = metrics(targets, cross_validate(records, targets, config, seed=seed))
        score = result["mean_observable_time_dependent_auc"]
        results.append({"config": config, "metrics": result, "score": score if score is not None else -1.0})
    # Stable grid order breaks ties; no use of outer outcomes.
    return max(results, key=lambda row: row["score"])["config"], results


def run(data_root, output_dir, seeds=(42, 2026, 3401)):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    dataset = load_clinical_task3_records(data_root)
    records = dataset.records
    targets = np.asarray([[r["time"], r["event"]] for r in dataset.labels])
    seed_results, baseline_all, selected_all, manifest = [], [], [], []
    for seed in seeds:
        baseline, selected = np.zeros(len(targets)), np.zeros(len(targets))
        splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
        for fold, (train, test) in enumerate(splitter.split(np.zeros(len(targets)), targets[:, 1]), 1):
            train_records = [records[i] for i in train]
            config, search = select(train_records, targets[train], seed + fold)
            for params, destination in ((BASELINE, baseline), (config, selected)):
                model = ElasticNetClinicalSurvival(**params).fit(train_records, targets[train])
                destination[test] = model.predict([records[i] for i in test])["months"]
            row = {
                "seed": seed,
                "fold": fold,
                "train": train.tolist(),
                "test": test.tolist(),
                "selected": config,
                "inner_search": search,
                "baseline": metrics(targets[test], baseline[test]),
                "candidate": metrics(targets[test], selected[test]),
            }
            manifest.append(row)
            print(json.dumps({k: row[k] for k in ("seed", "fold", "selected")}), flush=True)
        baseline_all.append(baseline)
        selected_all.append(selected)
        seed_results.append(
            {"seed": seed, "baseline": metrics(targets, baseline), "candidate": metrics(targets, selected)}
        )
    baseline = np.mean(baseline_all, axis=0)
    selected = np.mean(selected_all, axis=0)
    np.savez_compressed(
        output_dir / "oof.npz",
        targets=targets,
        case_ids=dataset.case_ids,
        baseline_months=baseline_all,
        candidate_months=selected_all,
    )
    final_config, final_search = select(records, targets, 9173)
    result = {
        "baseline": metrics(targets, baseline),
        "candidate": metrics(targets, selected),
        "per_seed": seed_results,
        "final_config": final_config,
        "final_inner_search": final_search,
        "case_ids": dataset.case_ids,
        "folds": manifest,
        "interpretation": "Nested development CV on 75 released cases, not independent platform validation. "
        "Observable-status unweighted AUC uses -months at 12/24/36/60m; no IPCW. "
        "Final config selected separately on full training data; nested results assess the selection procedure.",
    }
    (output_dir / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("baseline", "candidate", "final_config")}, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026, 3401])
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
