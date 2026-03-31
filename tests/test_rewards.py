from __future__ import annotations

from enterprise_finance_env.models import (
    ApplyForexAdjustment,
    LinkTransactions,
    PostEliminationEntry,
    QuerySubledger,
)
from enterprise_finance_env.server.enterprise_env import EnterpriseFinanceEnv


def test_query_only_pays_step_tax() -> None:
    env = EnterpriseFinanceEnv("easy")
    result = env.step(
        QuerySubledger(
            entity="MISSING_ENTITY",
            account_code="IC_AR",
            date_range=("2026-01-01", "2026-01-31"),
        )
    )
    assert result.reward == -0.01
    assert result.done is False


def test_hallucinated_link_gets_audit_penalty() -> None:
    env = EnterpriseFinanceEnv("easy")
    result = env.step(
        LinkTransactions(
            debit_txn_id="NOT_REAL_DEBIT",
            credit_txn_id="NOT_REAL_CREDIT",
            rationale="Trying a nonexistent pair.",
        )
    )
    assert result.reward == -1.01


def test_valid_link_gets_throughput_bonus() -> None:
    env = EnterpriseFinanceEnv("easy")
    first_event = env._scenario["events"][0]
    result = env.step(
        LinkTransactions(
            debit_txn_id=first_event["debit_txn_id"],
            credit_txn_id=first_event["credit_txn_id"],
            rationale="Exact same-currency counterparty pair.",
        )
    )
    assert result.reward == 0.09


def test_valid_fx_adjustment_gets_throughput_bonus() -> None:
    env = EnterpriseFinanceEnv("medium")
    first_event = env._scenario["events"][0]
    fx = first_event["expected_fx"]
    result = env.step(
        ApplyForexAdjustment(
            txn_id=fx["txn_id"],
            exchange_rate=float(fx["rate"]),
            date=fx["date"],
        )
    )
    assert result.reward == 0.09


def test_failed_terminal_submission_ends_episode() -> None:
    env = EnterpriseFinanceEnv("easy")
    result = env.step(
        PostEliminationEntry(entity_id="GROUP", amount=1.0, account="IC_ELIM_CLEARING")
    )
    assert result.reward == -5.01
    assert result.done is True


def test_successful_terminal_submission_gets_bonus() -> None:
    env = EnterpriseFinanceEnv("easy")
    env._linked_events = set(env._events.keys())
    result = env.step(
        PostEliminationEntry(entity_id="GROUP", amount=0.0, account="IC_ELIM_CLEARING")
    )
    assert result.reward == 4.99
    assert result.done is True
