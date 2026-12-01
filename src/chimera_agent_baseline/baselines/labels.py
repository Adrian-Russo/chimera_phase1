"""Validation for Phase 1 treatment labels used by the training code."""

from typing import Literal

from pydantic import RootModel


class Task2DecisionFile(
    RootModel[
        Literal[
            "active_surveillance",
            "continued_surveillance",
            "watchful_waiting",
            "active_treatment",
        ]
    ]
):
    """A treatment label read from a case or decoded from a prediction."""
