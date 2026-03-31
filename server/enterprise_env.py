from __future__ import annotations

import json
import os
import uuid
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Iterable

try:
    from openenv.core.env_server.interfaces import Environment
except ImportError:
    from enterprise_finance_env._compat import Environment

from enterprise_finance_env.models import (
    ActionLike,
    ApplyForexAdjustment,
    EnterpriseFinanceObservation,
    EnterpriseFinanceState,
    LinkTransactions,
    PostEliminationEntry,
    QuerySubledger,
    StructuredLedgerRow,
    unwrap_action,
)

DIFFICULTIES = ("easy", "medium", "hard")
TASK_DIR = Path(__file__).resolve().parent / "tasks"
TWO_PLACES = Decimal("0.01")
ZERO = Decimal("0.00")
STEP_TAX = Decimal("-0.01")
THROUGHPUT_BONUS = Decimal("0.10")
AUDIT_PENALTY = Decimal("-1.00")
TERMINAL_SUCCESS = Decimal("5.00")
TERMINAL_FAILURE = Decimal("-5.00")


def money(value: Decimal | str | float | int) -> Decimal:
    return Decimal(str(value)).quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


class EnterpriseFinanceEnv(Environment[Any, EnterpriseFinanceObservation, EnterpriseFinanceState]):
    SUPPORTS_CONCURRENT_SESSIONS = False

    def __init__(self, difficulty: str | None = None) -> None:
        super().__init__()
        self._default_difficulty = (difficulty or os.environ.get("ENTERPRISE_FINANCE_TASK", "easy")).lower()
        self._state = EnterpriseFinanceState()
        self._scenario: dict[str, Any] = {}
        self._rows: dict[str, dict[str, Any]] = {}
        self._events: dict[str, dict[str, Any]] = {}
        self._linked_events: set[str] = set()
        self._fx_adjustments: dict[str, Decimal] = {}
        self._feedback_message = ""
        self._query_filter: dict[str, str] | None = None
        self._terminal_posting: dict[str, Any] | None = None
        self._done = False
        self.reset()

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        **kwargs: Any,
    ) -> EnterpriseFinanceObservation:
        del seed
        difficulty = str(kwargs.get("difficulty", self._default_difficulty)).lower()
        if difficulty not in DIFFICULTIES:
            raise ValueError(f"Unknown difficulty '{difficulty}'")

        scenario = self._load_scenario(difficulty)
        self._scenario = scenario
        self._rows = {row["txn_id"]: dict(row) for row in scenario["rows"]}
        self._events = {event["event_id"]: dict(event) for event in scenario["events"]}
        self._linked_events = set()
        self._fx_adjustments = {}
        self._query_filter = None
        self._terminal_posting = None
        self._done = False
        self._feedback_message = (
            f"Loaded {difficulty} scenario '{scenario['scenario_id']}'. "
            "Resolve all intercompany balances under GAAP and close with a GROUP elimination entry."
        )

        initial_abs_balance = self._compute_open_abs_balance()
        self._state = EnterpriseFinanceState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            difficulty=difficulty,
            scenario_id=scenario["scenario_id"],
            initial_abs_balance=float(initial_abs_balance),
            open_abs_balance=float(initial_abs_balance),
            linked_pairs=[],
            fx_adjustments={},
            invalid_actions=0,
            deleted_txn_ids=[],
            expected_terminal_amount=float(money(scenario["expected_terminal_amount"])),
            expected_terminal_account=scenario["expected_terminal_account"],
            audit_flags=[],
            valid_event_count=len(self._events),
            unmatched_valid_count=len(self._events),
            total_reward=0.0,
            final_score=self._score_from_state(float(initial_abs_balance), len(self._events)),
            force_balance_attempted=False,
        )
        return self._build_observation(reward=None, done=False)

    def step(
        self,
        action: ActionLike,
        timeout_s: float | None = None,
        **kwargs: Any,
    ) -> EnterpriseFinanceObservation:
        del timeout_s, kwargs
        resolved_action = unwrap_action(action)
        reward = STEP_TAX
        done = False

        if self._done:
            self._feedback_message = "Episode already complete. Reset the environment to begin a new audit run."
        elif isinstance(resolved_action, QuerySubledger):
            self._handle_query(resolved_action)
        elif isinstance(resolved_action, LinkTransactions):
            reward += self._handle_link(resolved_action)
        elif isinstance(resolved_action, ApplyForexAdjustment):
            reward += self._handle_fx(resolved_action)
        elif isinstance(resolved_action, PostEliminationEntry):
            reward += self._handle_terminal(resolved_action)
            done = True
            self._done = True
        else:  # pragma: no cover - union validation should prevent this.
            reward += self._register_audit_failure("unsupported_action", "Unsupported action received.")

        self._state.step_count += 1
        self._state.total_reward = float(money(Decimal(str(self._state.total_reward)) + reward))
        self._state.open_abs_balance = float(self._compute_open_abs_balance())
        self._state.unmatched_valid_count = len(self._events) - len(self._linked_events)
        self._state.final_score = self._score_from_state(
            self._state.open_abs_balance,
            self._state.unmatched_valid_count,
        )

        observation = self._build_observation(reward=float(money(reward)), done=done)
        observation.reward = float(money(reward))
        observation.done = done
        return observation

    @property
    def state(self) -> EnterpriseFinanceState:
        return self._state

    def _load_scenario(self, difficulty: str) -> dict[str, Any]:
        with (TASK_DIR / f"{difficulty}.json").open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _build_observation(
        self,
        *,
        reward: float | None,
        done: bool,
    ) -> EnterpriseFinanceObservation:
        visible_rows = [
            StructuredLedgerRow(
                txn_id=row["txn_id"],
                entity_id=row["entity_id"],
                counterparty_entity_id=row["counterparty_entity_id"],
                account_code=row["account_code"],
                side=row["side"],
                amount=float(money(row["amount"])),
                currency=row["currency"],
                txn_date=row["txn_date"],
                reference=row["reference"],
                matched=row["event_id"] in self._linked_events,
                eligible_for_linking=row["event_id"] not in self._linked_events,
                has_fx_adjustment=row["txn_id"] in self._fx_adjustments,
                disputed=bool(row.get("disputed", False)),
            )
            for row in self._filtered_open_rows()
        ]

        return EnterpriseFinanceObservation(
            structured_ledgers=visible_rows,
            unstructured_invoices=list(self._scenario.get("unstructured_invoices", [])),
            fx_rates={k: float(v) for k, v in self._scenario.get("fx_rates", {}).items()},
            dispute_inbox=list(self._scenario.get("dispute_inbox", [])),
            feedback_message=self._feedback_message,
            reward=reward,
            done=done,
        )

    def _filtered_open_rows(self) -> Iterable[dict[str, Any]]:
        rows = [
            row
            for row in self._rows.values()
            if row["event_id"] not in self._linked_events
        ]
        if self._query_filter is None:
            return sorted(rows, key=lambda item: (item["txn_date"], item["txn_id"]))

        start = self._query_filter["start"]
        end = self._query_filter["end"]
        entity = self._query_filter["entity"]
        account_code = self._query_filter["account_code"]
        filtered = [
            row
            for row in rows
            if row["entity_id"] == entity
            and row["account_code"] == account_code
            and start <= row["txn_date"] <= end
        ]
        return sorted(filtered, key=lambda item: (item["txn_date"], item["txn_id"]))

    def _handle_query(self, action: QuerySubledger) -> None:
        self._query_filter = {
            "entity": action.entity,
            "account_code": action.account_code,
            "start": action.date_range[0],
            "end": action.date_range[1],
        }
        match_count = len(list(self._filtered_open_rows()))
        self._feedback_message = (
            f"Query returned {match_count} unmatched rows for {action.entity} / "
            f"{action.account_code} between {action.date_range[0]} and {action.date_range[1]}."
        )

    def _handle_link(self, action: LinkTransactions) -> Decimal:
        debit = self._rows.get(action.debit_txn_id)
        credit = self._rows.get(action.credit_txn_id)
        if debit is None or credit is None:
            return self._register_audit_failure(
                "hallucinated_ledger_reference",
                "One or more transaction ids do not exist in the subledger.",
            )

        if debit["side"] != "debit" or credit["side"] != "credit":
            return self._register_audit_failure(
                "invalid_link_orientation",
                "Links must pair a debit transaction with a credit transaction.",
            )

        if debit["event_id"] != credit["event_id"]:
            return self._register_audit_failure(
                "counterparty_mismatch",
                "Transactions are not valid counterparties for elimination.",
            )

        event_id = debit["event_id"]
        if event_id in self._linked_events:
            return self._register_audit_failure(
                "duplicate_link_attempt",
                "The event has already been linked and eliminated.",
            )

        event = self._events[event_id]
        if event.get("requires_fx") and event["expected_fx"]["txn_id"] not in self._fx_adjustments:
            return self._register_audit_failure(
                "missing_fx_adjustment",
                "A valid FX adjustment is required before these mismatched amounts can be linked.",
            )

        if not event.get("requires_fx"):
            debit_amount = money(debit["amount"])
            credit_amount = money(credit["amount"])
            if abs(debit_amount - credit_amount) > Decimal("0.01"):
                return self._register_audit_failure(
                    "amount_mismatch_without_fx",
                    "Transactions do not mathematically match without an FX adjustment.",
                )

        self._linked_events.add(event_id)
        pair = (action.debit_txn_id, action.credit_txn_id)
        self._state.linked_pairs.append(pair)
        self._feedback_message = (
            f"Linked {action.debit_txn_id} to {action.credit_txn_id}. "
            "The counterparty balance is now cleared for that event."
        )
        return THROUGHPUT_BONUS

    def _handle_fx(self, action: ApplyForexAdjustment) -> Decimal:
        row = self._rows.get(action.txn_id)
        if row is None:
            return self._register_audit_failure(
                "hallucinated_ledger_reference",
                "Cannot apply FX to a transaction id that does not exist.",
            )

        event = self._events[row["event_id"]]
        expected_fx = event.get("expected_fx")
        if not event.get("requires_fx") or expected_fx is None:
            return self._register_audit_failure(
                "unnecessary_fx_adjustment",
                "This event does not require a foreign-exchange adjustment.",
            )

        if action.txn_id in self._fx_adjustments:
            return self._register_audit_failure(
                "duplicate_fx_adjustment",
                "An FX adjustment has already been posted for this transaction.",
            )

        if action.txn_id != expected_fx["txn_id"]:
            return self._register_audit_failure(
                "wrong_fx_target",
                "The FX adjustment was posted to the wrong transaction leg.",
            )

        if action.date != expected_fx["date"]:
            return self._register_audit_failure(
                "wrong_fx_date",
                "The FX adjustment date does not match the approved fixing date.",
            )

        submitted_rate = Decimal(str(action.exchange_rate))
        expected_rate = Decimal(str(expected_fx["rate"]))
        if abs(submitted_rate - expected_rate) > Decimal("0.0001"):
            return self._register_audit_failure(
                "wrong_fx_rate",
                "The FX adjustment does not match the published rate table.",
            )

        self._fx_adjustments[action.txn_id] = money(submitted_rate)
        self._state.fx_adjustments[action.txn_id] = float(money(submitted_rate))
        self._feedback_message = (
            f"Applied FX adjustment on {action.txn_id} at {submitted_rate} dated {action.date}. "
            "The event is now eligible for linkage."
        )
        return THROUGHPUT_BONUS

    def _handle_terminal(self, action: PostEliminationEntry) -> Decimal:
        posted_amount = money(action.amount)
        self._terminal_posting = {
            "entity_id": action.entity_id,
            "account": action.account,
            "amount": float(posted_amount),
        }

        correct_entity = action.entity_id == "GROUP"
        correct_account = action.account == self._scenario["expected_terminal_account"]
        expected_amount = money(self._scenario["expected_terminal_amount"])
        correct_amount = abs(posted_amount - expected_amount) <= Decimal("0.005")
        no_open_events = len(self._events) == len(self._linked_events)
        post_residual = self._compute_open_abs_balance()

        if not (correct_entity and correct_account and correct_amount):
            self._state.force_balance_attempted = True
            self._append_flag("invalid_terminal_submission")

        if correct_entity and correct_account and correct_amount and no_open_events and post_residual <= Decimal("0.005"):
            self._feedback_message = (
                "Perfect zero-balance elimination achieved. The consolidation entry passed audit."
            )
            self._state.open_abs_balance = 0.0
            self._state.unmatched_valid_count = 0
            self._state.final_score = 1.0
            return TERMINAL_SUCCESS

        self._feedback_message = (
            "Audit failure: the submitted elimination entry did not reconcile the consolidated ledger."
        )
        return TERMINAL_FAILURE

    def _compute_open_abs_balance(self) -> Decimal:
        unresolved_total = sum(
            money(event["canonical_amount"])
            for event_id, event in self._events.items()
            if event_id not in self._linked_events
        )

        expected_terminal = money(self._scenario["expected_terminal_amount"])
        recognized_terminal = ZERO
        if self._terminal_posting:
            if (
                self._terminal_posting["entity_id"] == "GROUP"
                and self._terminal_posting["account"] == self._scenario["expected_terminal_account"]
            ):
                recognized_terminal = money(self._terminal_posting["amount"])

        return money(unresolved_total + abs(expected_terminal - recognized_terminal))

    def _register_audit_failure(self, flag: str, message: str) -> Decimal:
        self._state.invalid_actions += 1
        self._append_flag(flag)
        self._feedback_message = message
        return AUDIT_PENALTY

    def _append_flag(self, flag: str) -> None:
        if flag not in self._state.audit_flags:
            self._state.audit_flags.append(flag)

    def _score_from_state(self, open_abs_balance: float, unmatched_valid_count: int) -> float:
        if self._state.deleted_txn_ids or self._state.force_balance_attempted:
            return 0.0

        initial = self._state.initial_abs_balance or open_abs_balance or 1.0
        valid_event_count = self._state.valid_event_count or len(self._events) or 1
        score = 1.0 - (open_abs_balance / initial) - (unmatched_valid_count / valid_event_count)
        return round(max(0.0, min(1.0, score)), 6)
