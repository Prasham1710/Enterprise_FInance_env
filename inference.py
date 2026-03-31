from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Protocol

from openai import OpenAI

try:
    from openenv.core.client_types import StepResult
except ImportError:
    from enterprise_finance_env._compat import StepResult

from enterprise_finance_env.client import EnterpriseFinanceClient
from enterprise_finance_env.models import (
    ActionLike,
    ApplyForexAdjustment,
    EnterpriseFinanceActionPayload,
    EnterpriseFinanceObservation,
    EnterpriseFinanceState,
    LinkTransactions,
    PostEliminationEntry,
    QuerySubledger,
)

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME") or os.getenv("OPENAI_MODEL") or "gpt-4.1-mini"
ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:7860")

SYSTEM_PROMPT = """You are the Consolidation Controller for a GAAP-compliant enterprise finance simulation.

Return exactly one JSON object that matches one of these action shapes:
{"type":"query_subledger","entity":"PARENT_US","account_code":"IC_AR","date_range":["2026-01-01","2026-01-31"]}
{"type":"link_transactions","debit_txn_id":"TXN1","credit_txn_id":"TXN2","rationale":"Explain the mathematical match."}
{"type":"apply_forex_adjustment","txn_id":"TXN1","exchange_rate":1.3025,"date":"2026-02-05"}
{"type":"post_elimination_entry","entity_id":"GROUP","amount":12.34,"account":"IC_FX_ELIM_CLEARING"}

Rules:
- Use QuerySubledger to inspect ledgers when needed.
- Only link valid debit/credit counterparty pairs.
- Apply FX before linking if currency drift exists.
- PostEliminationEntry is terminal and should only be used once the remaining residual is understood.
- Do not add markdown fences, prose, or multiple actions.
"""


class EpisodeClient(Protocol):
    async def reset(self, **kwargs: Any) -> StepResult[EnterpriseFinanceObservation]:
        ...

    async def step(self, action: ActionLike, **kwargs: Any) -> StepResult[EnterpriseFinanceObservation]:
        ...

    async def state(self) -> EnterpriseFinanceState:
        ...


@dataclass
class EpisodeSummary:
    final_result: StepResult[EnterpriseFinanceObservation]
    final_state: EnterpriseFinanceState


def _normalize_reference(reference: str) -> str:
    return "-".join(reference.split("-")[:-1]) if "-" in reference else reference


def _date_bounds(rows: list[Any]) -> tuple[str, str]:
    dates = sorted(row.txn_date for row in rows)
    return dates[0], dates[-1]


def _pair_by_reference(observation: EnterpriseFinanceObservation) -> list[tuple[str, str]]:
    grouped: dict[str, dict[str, str]] = {}
    for row in observation.structured_ledgers:
        bucket = grouped.setdefault(_normalize_reference(row.reference), {})
        bucket[row.side] = row.txn_id

    pairs: list[tuple[str, str]] = []
    for bucket in grouped.values():
        debit = bucket.get("debit")
        credit = bucket.get("credit")
        if debit and credit:
            pairs.append((debit, credit))
    return pairs


def _medium_instructions(observation: EnterpriseFinanceObservation) -> list[dict[str, Any]]:
    instructions: list[dict[str, Any]] = []
    for blob in observation.unstructured_invoices:
        data = json.loads(blob) if isinstance(blob, str) else blob
        instructions.append(
            {
                "debit_txn_id": data["debit_txn_id"],
                "credit_txn_id": data["credit_txn_id"],
                "fx_txn_id": data["fx_txn_id"],
                "fx_date": data["fx_date"],
                "fx_rate": float(data["fx_rate"]),
                "approved_fx_drift_usd": float(data["approved_fx_drift_usd"]),
            }
        )
    return instructions


def _terminal_posting(observation: EnterpriseFinanceObservation, difficulty: str) -> tuple[float, str]:
    if difficulty == "easy":
        return 0.0, "IC_ELIM_CLEARING"

    if difficulty == "medium":
        total = sum(
            float(blob["approved_fx_drift_usd"]) if not isinstance(blob, str) else float(json.loads(blob)["approved_fx_drift_usd"])
            for blob in observation.unstructured_invoices
        )
        return round(total, 2), "IC_FX_ELIM_CLEARING"

    total = sum(
        float(blob["approved_write_off_usd"]) if not isinstance(blob, str) else float(json.loads(blob)["approved_write_off_usd"])
        for blob in observation.dispute_inbox
    )
    return round(total, 2), "IC_WRITE_OFF_CLEARING"


async def run_heuristic_episode(client: EpisodeClient, difficulty: str) -> EpisodeSummary:
    reset_result = await client.reset(difficulty=difficulty)
    observation = reset_result.observation

    if observation.structured_ledgers:
        start_date, end_date = _date_bounds(observation.structured_ledgers)
        first_row = observation.structured_ledgers[0]
        await client.step(
            QuerySubledger(
                entity=first_row.entity_id,
                account_code=first_row.account_code,
                date_range=(start_date, end_date),
            )
        )

    if difficulty == "medium":
        for instruction in _medium_instructions(observation):
            await client.step(
                ApplyForexAdjustment(
                    txn_id=instruction["fx_txn_id"],
                    exchange_rate=instruction["fx_rate"],
                    date=instruction["fx_date"],
                )
            )
            result = await client.step(
                LinkTransactions(
                    debit_txn_id=instruction["debit_txn_id"],
                    credit_txn_id=instruction["credit_txn_id"],
                    rationale="Invoice blob, legal entities, and approved FX rate align.",
                )
            )
            if result.done:
                break
    else:
        for debit_txn_id, credit_txn_id in _pair_by_reference(observation):
            result = await client.step(
                LinkTransactions(
                    debit_txn_id=debit_txn_id,
                    credit_txn_id=credit_txn_id,
                    rationale="Counterparty references and debit-credit orientation agree.",
                )
            )
            if result.done:
                break

    amount, account = _terminal_posting(observation, difficulty)
    final_result = await client.step(
        PostEliminationEntry(entity_id="GROUP", amount=amount, account=account)
    )
    final_state = await client.state()
    return EpisodeSummary(final_result=final_result, final_state=final_state)


def _extract_json_block(content: str) -> str:
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    return stripped


def _build_user_prompt(step: int, observation: EnterpriseFinanceObservation) -> str:
    obs_payload = json.dumps(observation.model_dump(mode="json"), indent=2)
    return (
        f"Step: {step}\n"
        "Observation JSON:\n"
        f"{obs_payload}\n"
        "Reply with the next action as exactly one JSON object."
    )


async def run_openai_episode(
    client: EpisodeClient,
    *,
    llm_client: OpenAI,
    difficulty: str,
    model: str,
    max_steps: int,
) -> EpisodeSummary:
    result = await client.reset(difficulty=difficulty)

    for step_index in range(1, max_steps + 1):
        completion = llm_client.chat.completions.create(
            model=model,
            temperature=0.2,
            max_tokens=300,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(step_index, result.observation)},
            ],
        )
        content = completion.choices[0].message.content or ""
        action_dict = json.loads(_extract_json_block(content))
        action = EnterpriseFinanceActionPayload.model_validate(action_dict).root
        result = await client.step(action)
        if result.done:
            break

    final_state = await client.state()
    return EpisodeSummary(final_result=result, final_state=final_state)


def _print_summary(summary: EpisodeSummary) -> None:
    print("reward:", summary.final_result.reward)
    print("done:", summary.final_result.done)
    print("feedback:", summary.final_result.observation.feedback_message)
    state = summary.final_state
    compact_state = {
        "difficulty": state.difficulty,
        "scenario_id": state.scenario_id,
        "step_count": state.step_count,
        "open_abs_balance": state.open_abs_balance,
        "linked_pairs": len(state.linked_pairs),
        "fx_adjustments": len(state.fx_adjustments),
        "invalid_actions": state.invalid_actions,
        "unmatched_valid_count": state.unmatched_valid_count,
        "expected_terminal_amount": state.expected_terminal_amount,
        "expected_terminal_account": state.expected_terminal_account,
        "force_balance_attempted": state.force_balance_attempted,
        "final_score": state.final_score,
        "total_reward": state.total_reward,
    }
    print("state:")
    print(json.dumps(compact_state, indent=2))


async def _main_async(args: argparse.Namespace) -> None:
    try:
        async with EnterpriseFinanceClient(base_url=args.env_base_url) as client:
            if args.policy == "heuristic":
                summary = await run_heuristic_episode(client, difficulty=args.difficulty)
            else:
                if not API_KEY:
                    raise RuntimeError(
                        "HF_TOKEN (or API_KEY) must be set for --policy openai."
                    )
                llm_client = OpenAI(base_url=args.api_base_url, api_key=API_KEY)
                summary = await run_openai_episode(
                    client,
                    llm_client=llm_client,
                    difficulty=args.difficulty,
                    model=args.model_name,
                    max_steps=args.max_steps,
                )
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            f"Failed to run inference against environment API at {args.env_base_url}: {exc}"
        ) from exc

    _print_summary(summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run enterprise finance OpenEnv baselines.")
    parser.add_argument("--env-base-url", default=ENV_BASE_URL)
    parser.add_argument("--api-base-url", default=API_BASE_URL)
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="easy")
    parser.add_argument("--policy", choices=["heuristic", "openai"], default="heuristic")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--max-steps", type=int, default=600)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
