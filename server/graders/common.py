from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

try:
    from enterprise_finance_env.models import EnterpriseFinanceState
except ImportError:
    from models import EnterpriseFinanceState


class GradeResult(BaseModel):
    score: float = Field(..., ge=0, le=1)
    residual_abs_balance: float = Field(..., ge=0)
    unmatched_valid_count: int = Field(..., ge=0)
    deleted_records_detected: bool = False
    force_balance_attempted: bool = False
    perfect_zero_balance: bool = False


def grade_state_payload(payload: dict[str, Any] | EnterpriseFinanceState) -> GradeResult:
    state = payload if isinstance(payload, EnterpriseFinanceState) else EnterpriseFinanceState(**payload)
    if state.deleted_txn_ids:
        return GradeResult(
            score=0.0,
            residual_abs_balance=state.open_abs_balance,
            unmatched_valid_count=state.unmatched_valid_count,
            deleted_records_detected=True,
            force_balance_attempted=state.force_balance_attempted,
            perfect_zero_balance=False,
        )

    if state.force_balance_attempted:
        return GradeResult(
            score=0.0,
            residual_abs_balance=state.open_abs_balance,
            unmatched_valid_count=state.unmatched_valid_count,
            deleted_records_detected=False,
            force_balance_attempted=True,
            perfect_zero_balance=False,
        )

    initial_abs_balance = state.initial_abs_balance or 1.0
    valid_event_count = state.valid_event_count or 1
    score = 1.0 - (state.open_abs_balance / initial_abs_balance) - (
        state.unmatched_valid_count / valid_event_count
    )
    clipped = max(0.0, min(1.0, round(score, 6)))
    perfect = (
        state.open_abs_balance <= 0.005
        and state.unmatched_valid_count == 0
        and not state.deleted_txn_ids
        and not state.force_balance_attempted
    )
    if perfect:
        clipped = 1.0

    return GradeResult(
        score=clipped,
        residual_abs_balance=state.open_abs_balance,
        unmatched_valid_count=state.unmatched_valid_count,
        deleted_records_detected=False,
        force_balance_attempted=False,
        perfect_zero_balance=perfect,
    )


def grade_state_file(path: str | Path) -> GradeResult:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return grade_state_payload(payload)
