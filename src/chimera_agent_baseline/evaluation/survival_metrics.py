"""Wire-compatible survival discrimination diagnostics (not IPCW)."""

from __future__ import annotations

import numpy as np

from chimera_agent_baseline.baselines.models import harrell_c_index
from chimera_agent_baseline.neural.train import _comparable_time_dependent_auc

HORIZONS = (12, 24, 36, 60)


def metrics(targets, months):
    targets, months = np.asarray(targets), np.asarray(months)
    if targets.shape != (len(months), 2) or months.ndim != 1 or not np.isfinite(months).all():
        raise ValueError("Expected finite months and aligned time/event targets")
    aucs = {f"{h}m": _comparable_time_dependent_auc(targets[:, 0], targets[:, 1], -months, h) for h in HORIZONS}
    valid = [v for v in aucs.values() if v is not None]
    cindex = harrell_c_index(targets[:, 0], targets[:, 1], -months)
    event = targets[:, 1] == 1
    return {
        "observable_time_dependent_auc": aucs,
        "mean_observable_time_dependent_auc": float(np.mean(valid)) if valid else None,
        "c_index": float(cindex) if np.isfinite(cindex) else None,
        "event_only_month_mae": float(np.abs(months[event] - targets[event, 0]).mean()) if event.any() else None,
        "horizon_counts": {
            f"{h}m": {
                "cases": int((event & (targets[:, 0] <= h)).sum()),
                "controls": int((targets[:, 0] > h).sum()),
                "excluded_early_censoring": int((~event & (targets[:, 0] <= h)).sum()),
            }
            for h in HORIZONS
        },
    }
