from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from src.execution.models import _require_utc_timestamp


def _require_non_empty_string(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} cannot be empty")


class DeploymentStage(Enum):
    """Progressive funding and risk stages."""

    DISABLED = "DISABLED"
    PREFLIGHT = "PREFLIGHT"
    CANARY = "CANARY"
    LIMITED = "LIMITED"
    PAUSED = "PAUSED"
    ROLLED_BACK = "ROLLED_BACK"


@dataclass(frozen=True, slots=True)
class DeploymentState:
    """Durable state of the deployment pipeline."""

    stage: DeploymentStage
    updated_at: datetime
    operator_note: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.stage, DeploymentStage):
            raise ValueError("stage must be a DeploymentStage")

        _require_utc_timestamp(self.updated_at, "updated_at")

        if self.operator_note is not None:
            _require_non_empty_string(self.operator_note, "operator_note")


@dataclass(frozen=True, slots=True)
class DeploymentPolicy:
    """Constraints for a specific deployment stage."""

    stage: DeploymentStage
    symbol_allowlist: frozenset[str]
    max_open_orders: int

    def __post_init__(self) -> None:
        if not isinstance(self.stage, DeploymentStage):
            raise ValueError("stage must be a DeploymentStage")

        if not isinstance(self.symbol_allowlist, frozenset):
            raise ValueError("symbol_allowlist must be a frozenset")

        if not self.symbol_allowlist:
            raise ValueError("symbol_allowlist cannot be empty")

        for symbol in self.symbol_allowlist:
            if not isinstance(symbol, str) or not symbol.strip():
                raise ValueError(
                    "symbol_allowlist must contain non-empty strings"
                )
            if symbol != symbol.strip():
                raise ValueError(
                    "symbol_allowlist entries cannot have surrounding whitespace"
                )

        if (
            isinstance(self.max_open_orders, bool)
            or not isinstance(self.max_open_orders, int)
            or self.max_open_orders < 0
        ):
            raise ValueError(
                "max_open_orders must be a non-negative integer"
            )


@dataclass(frozen=True, slots=True)
class DeploymentDecision:
    """Audit record of a deployment-level approval or rejection."""

    decision_id: str
    intent_id: str
    stage: DeploymentStage
    approved: bool
    reason: str
    decided_at: datetime

    def __post_init__(self) -> None:
        _require_non_empty_string(self.decision_id, "decision_id")
        _require_non_empty_string(self.intent_id, "intent_id")

        if not isinstance(self.stage, DeploymentStage):
            raise ValueError("stage must be a DeploymentStage")

        if not isinstance(self.approved, bool):
            raise ValueError("approved must be a bool")

        _require_non_empty_string(self.reason, "reason")
        _require_utc_timestamp(self.decided_at, "decided_at")
