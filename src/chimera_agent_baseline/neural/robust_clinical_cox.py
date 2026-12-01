"""Predeclared feature policies and patient-preserving report dropout for Cox."""

from __future__ import annotations

import copy
import json
from functools import lru_cache

import numpy as np

from chimera_agent_baseline.neural.compact_survival import fit_breslow_baseline
from chimera_agent_baseline.neural.elastic_net_survival import ElasticNetClinicalSurvival
from chimera_agent_baseline.neural.report_survival_features import REPORT_FEATURE_NAMES, report_numeric_features

FEATURE_POLICIES = {
    "report23": REPORT_FEATURE_NAMES,
    "report20": tuple(name for name in REPORT_FEATURE_NAMES if name not in {
        "nodes_assessed", "surgical_gleason_tertiary", "surgical_grade_group_conflict",
    }),
    "core10": (
        "age", "log1p_psa", "surgical_grade_group", "surgical_pt_stage", "positive_margin",
        "extraprostatic_extension", "seminal_vesicle_invasion", "lymphovascular_invasion",
        "positive_nodes", "log1p_psa_density",
    ),
}
REPORT_BLOCKS = ("pathology_report", "surgical_pathology_report")


@lru_cache(maxsize=8192)
def _report_row(payload: str) -> tuple[float, ...]:
    # The key contains allowed inference inputs only, never outcomes or IDs.
    return tuple(report_numeric_features([json.loads(payload)])[0])


def cached_report_values(records) -> np.ndarray:
    rows = []
    for record in records:
        safe = {
            "clinical": {k: record["clinical"].get(k) for k in (
                "age", "psa", "dre", "active_treatment_prior_to_surgery",
            )},
            "extended_clinical": {k: (record.get("extended_clinical") or {}).get(k) for k in (
                "radiology_report", *REPORT_BLOCKS,
            )},
        }
        rows.append(_report_row(json.dumps(safe, sort_keys=True, ensure_ascii=False)))
    return np.asarray(rows, dtype=float).reshape(len(rows), len(REPORT_FEATURE_NAMES))


class ReportPolicyCox(ElasticNetClinicalSurvival):
    """One masked training observation per patient; no duplicated risk sets.

    A fixed seeded mask is drawn once per fit independently of outcome. Each
    biopsy/surgical report is removed with report_dropout probability. The
    imputer/scaler see only these training records. The Breslow baseline is
    subsequently calibrated on the original training inputs/targets, which
    preserves the intended complete-input calibration distribution.
    """

    def __init__(self, alpha=10.0, l1_ratio=0.01, feature_policy="report23", report_dropout=0.0, seed=42):
        super().__init__(alpha=alpha, l1_ratio=l1_ratio, max_iter=500, feature_set="report23", ranking_weight=0.0)
        self.feature_policy = feature_policy
        self.report_dropout = report_dropout
        self.seed = seed

    def _values(self, records):
        columns = [REPORT_FEATURE_NAMES.index(name) for name in FEATURE_POLICIES[self.feature_policy]]
        return cached_report_values(records)[:, columns]

    def fit(self, records, targets):
        if self.feature_policy not in FEATURE_POLICIES:
            raise ValueError("Unknown feature policy")
        if not np.isfinite(self.report_dropout) or not 0 <= self.report_dropout < 1:
            raise ValueError("report_dropout must be within [0,1)")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        records = list(records)
        masked = copy.deepcopy(records)
        mask = np.random.default_rng(self.seed).random((len(records), len(REPORT_BLOCKS))) < self.report_dropout
        for index, record in enumerate(masked):
            record["extended_clinical"] = dict(record.get("extended_clinical") or {})
            for column, block in enumerate(REPORT_BLOCKS):
                if mask[index, column]:
                    record["extended_clinical"][block] = ""
        super().fit(masked, targets)
        self.feature_names_ = FEATURE_POLICIES[self.feature_policy]
        self.report_dropout_mask_ = mask
        self.baseline_event_times_, self.log_baseline_cumulative_hazard_ = fit_breslow_baseline(
            np.asarray(targets), self._matrix(records) @ self.coef_,
        )
        self.baseline_cumulative_hazard_ = np.exp(self.log_baseline_cumulative_hazard_)
        return self
