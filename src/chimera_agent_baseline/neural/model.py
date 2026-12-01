"""Neural fusion heads for classification and censored survival prediction."""

from __future__ import annotations

import torch
from torch import nn


class FusionMLP(nn.Module):
    """Regularised MLP over leakage-safe, patient-level fused features."""

    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 64, dropout: float = 0.35):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def discrete_hazard_loss(
    logits: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
    bin_edges: torch.Tensor,
) -> torch.Tensor:
    """Negative log likelihood for interval hazards with right censoring.

    A recurrent event contributes survival through earlier intervals and its
    hazard in the event interval. A censored observation contributes survival
    only for intervals fully observed before its censoring time.
    """

    log_hazard = torch.nn.functional.logsigmoid(logits)
    log_survival = torch.nn.functional.logsigmoid(-logits)
    losses = []
    for row in range(logits.shape[0]):
        time = times[row]
        event = bool(events[row].item())
        completed = bin_edges <= time
        if event:
            event_bin = int(torch.searchsorted(bin_edges, time, right=False).item())
            event_bin = min(event_bin, logits.shape[1] - 1)
            ll = log_survival[row, :event_bin].sum() + log_hazard[row, event_bin]
        else:
            ll = log_survival[row, completed].sum()
        losses.append(-ll)
    return torch.stack(losses).mean()


def hazards_to_risks(logits: torch.Tensor) -> torch.Tensor:
    """Convert interval hazard logits to cumulative event probabilities."""

    hazards = torch.sigmoid(logits)
    return 1.0 - torch.cumprod(1.0 - hazards, dim=-1)


def hazards_to_expected_time(logits: torch.Tensor, bin_edges: torch.Tensor) -> torch.Tensor:
    """Convert interval hazards to a continuous restricted expected time.

    Event mass within each interval is placed at that interval's midpoint.
    Probability surviving the final edge is placed one half-final-interval
    beyond it.  Unlike selecting the first risk above 0.5, this preserves a
    continuous ordering for concordance-based evaluation instead of returning
    only four tied month values.
    """

    if logits.ndim != 2 or bin_edges.ndim != 1 or logits.shape[1] != len(bin_edges):
        raise ValueError("Expected logits [batch, bins] and one edge per bin")
    if len(bin_edges) == 0 or not bool(torch.all(bin_edges[1:] > bin_edges[:-1])):
        raise ValueError("bin_edges must be non-empty and strictly increasing")

    starts = torch.cat([bin_edges.new_zeros(1), bin_edges[:-1]])
    widths = bin_edges - starts
    midpoints = starts + widths / 2.0
    hazards = torch.sigmoid(logits)
    survival_after = torch.cumprod(1.0 - hazards, dim=-1)
    survival_before = torch.cat(
        [torch.ones_like(survival_after[:, :1]), survival_after[:, :-1]],
        dim=-1,
    )
    interval_event_mass = survival_before * hazards
    tail_time = bin_edges[-1] + widths[-1] / 2.0
    return (interval_event_mass * midpoints).sum(dim=-1) + survival_after[:, -1] * tail_time
