"""Read-only, case-paired comparison of supplied evaluator reports.

No prediction files or reference labels are modified. The 0.4/0.4/0.2
aggregate formula is checked against each report before attributing changes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

TASKS = {"task1": ("biopsy", 0.4), "task2": ("treatment", 0.4), "task3": ("recurrence", 0.2)}
FIELDS = (
    "case_score",
    "decision_score",
    "confidence_score",
    "variable_weight_score",
    "important_decisive_factor_score",
    "section_grounding_score",
    "rationale_score",
    "pred_decision",
    "pred_event",
    "pred_months",
)


def compare(before: dict, after: dict) -> dict:
    indices = []
    for report in (before, after):
        rows = report["results"]
        index = {(row["task"], row["case_id"]): row for row in rows}
        if len(index) != len(rows):
            raise ValueError("Duplicate task/case_id in metrics")
        indices.append(index)
        calculated = sum(report["aggregates"][key]["ranking_score"] * weight for key, (_, weight) in TASKS.items())
        if not math.isclose(calculated, report["aggregates"]["overall_ranking_score"], abs_tol=1e-9):
            raise ValueError("Report does not follow the assumed 0.4/0.4/0.2 formula")
    left, right = indices
    if left.keys() != right.keys():
        raise ValueError("Metrics do not contain identical task/case sets")
    for key in left:
        for field in ("gt_decision", "gt_event", "gt_months"):
            if left[key].get(field) != right[key].get(field):
                raise ValueError(f"Reference mismatch for {key}: {field}")
    tasks = {}
    for key, (name, weight) in TASKS.items():
        a, b = before["aggregates"][key], after["aggregates"][key]
        rows = [r for r in after["results"] if r["task"] == name]
        tasks[key] = {
            "n": len(rows),
            "before": a,
            "after": b,
            "ranking_delta": b["ranking_score"] - a["ranking_score"],
            "overall_contribution_delta": weight * (b["ranking_score"] - a["ranking_score"]),
            "incorrect_decision_ids": [r["case_id"] for r in rows if r.get("decision_correct") is False],
        }
    exact_survival = {}
    for label, report in (("before", before), ("after", after)):
        rows = [r for r in report["results"] if r["task"] == "recurrence"]
        exact_survival[label] = {
            "n": len(rows),
            "exact_event_and_time_matches": sum(
                r.get("pred_event") == r.get("gt_event") and r.get("pred_months") == r.get("gt_months") for r in rows
            ),
        }
    return {
        "tasks": tasks,
        "survival_reference_equality": exact_survival,
        "overall_delta": after["aggregates"]["overall_ranking_score"] - before["aggregates"]["overall_ranking_score"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    before, after = [json.loads(p.read_text()) for p in (args.before, args.after)]
    result = compare(before, after)
    result["sources"] = {
        label: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for label, path in (("before", args.before), ("after", args.after))
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    old = {(r["task"], r["case_id"]): r for r in before["results"]}
    with (args.output / "paired_cases.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "task",
                "case_id",
                *[f"{side}_{key}" for key in FIELDS for side in ("before", "after")],
                "after_reason",
            ],
        )
        writer.writeheader()
        for row in after["results"]:
            previous = old[row["task"], row["case_id"]]
            writer.writerow(
                {
                    "task": row["task"],
                    "case_id": row["case_id"],
                    "after_reason": row.get("reason"),
                    **{
                        f"{side}_{key}": data.get(key)
                        for key in FIELDS
                        for side, data in (("before", previous), ("after", row))
                    },
                }
            )
    print(
        json.dumps(
            {
                "overall_delta": result["overall_delta"],
                "tasks": {k: v["overall_contribution_delta"] for k, v in result["tasks"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
