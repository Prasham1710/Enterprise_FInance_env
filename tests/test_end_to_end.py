from __future__ import annotations

import json

import pytest

from enterprise_finance_env._compat import StepResult
from enterprise_finance_env.inference import (
    _pair_by_reference,
    run_heuristic_episode,
    run_openai_episode,
)
from enterprise_finance_env.models import EnterpriseFinanceObservation
from enterprise_finance_env.server.enterprise_env import EnterpriseFinanceEnv


class LocalAsyncAdapter:
    def __init__(self, difficulty: str) -> None:
        self.env = EnterpriseFinanceEnv(difficulty)

    async def reset(self, **kwargs):
        observation = self.env.reset(**kwargs)
        return StepResult(
            observation=observation,
            reward=observation.reward,
            done=observation.done,
        )

    async def step(self, action, **kwargs):
        observation = self.env.step(action, **kwargs)
        return StepResult(
            observation=observation,
            reward=observation.reward,
            done=observation.done,
        )

    async def state(self):
        return self.env.state


class _FakeMessage:
    def __init__(self, tool_calls) -> None:  # noqa: ANN001
        self.content = None
        self.tool_calls = tool_calls


class _FakeFunctionCall:
    def __init__(self, name: str, arguments: dict[str, object]) -> None:
        self.name = name
        self.arguments = json.dumps(arguments)


class _FakeToolCall:
    def __init__(self, name: str, arguments: dict[str, object]) -> None:
        self.function = _FakeFunctionCall(name, arguments)


class _FakeChoice:
    def __init__(self, tool_calls) -> None:  # noqa: ANN001
        self.message = _FakeMessage(tool_calls)


class _FakeCompletion:
    def __init__(self, tool_calls) -> None:  # noqa: ANN001
        self.choices = [_FakeChoice(tool_calls)]


class _HeuristicChatCompletions:
    def create(self, *, messages, **kwargs):  # noqa: ANN001
        del kwargs
        prompt = json.loads(messages[-1]["content"])
        observation = EnterpriseFinanceObservation.model_validate(
            {
                "structured_ledgers": prompt["observation"]["sample_rows"],
                "unstructured_invoices": prompt["observation"]["unstructured_invoices_sample"],
                "fx_rates": prompt["observation"]["fx_rates_sample"],
                "dispute_inbox": prompt["observation"]["dispute_inbox_sample"],
                "feedback_message": prompt["observation"]["feedback_message"],
            }
        )

        pairs = _pair_by_reference(observation)
        if pairs:
            debit_txn_id, credit_txn_id = pairs[0]
            return _FakeCompletion(
                [
                    _FakeToolCall(
                        "link_transactions",
                        {
                            "debit_txn_id": debit_txn_id,
                            "credit_txn_id": credit_txn_id,
                            "rationale": "Counterparty references and debit-credit orientation agree.",
                        },
                    )
                ]
            )

        return _FakeCompletion(
            [
                _FakeToolCall(
                    "post_elimination_entry",
                    {
                        "entity_id": "GROUP",
                        "amount": 0.0,
                        "account": "IC_ELIM_CLEARING",
                    },
                )
            ]
        )


class FakeOpenAIClient:
    def __init__(self) -> None:
        self.chat = type(
            "FakeChat",
            (),
            {"completions": _HeuristicChatCompletions()},
        )()


@pytest.mark.asyncio
async def test_heuristic_solves_easy_medium_and_hard() -> None:
    for difficulty in ("easy", "medium", "hard"):
        summary = await run_heuristic_episode(LocalAsyncAdapter(difficulty), difficulty=difficulty)
        assert summary.final_result.done is True
        assert summary.final_state.final_score == 1.0
        assert summary.final_state.open_abs_balance == 0.0


@pytest.mark.asyncio
async def test_openai_policy_path_can_solve_easy_with_fake_client() -> None:
    summary = await run_openai_episode(
        LocalAsyncAdapter("easy"),
        llm_client=FakeOpenAIClient(),
        api_base_url="https://router.huggingface.co/v1",
        difficulty="easy",
        model="fake-model",
        max_steps=200,
        temperature=0.2,
        max_tokens=300,
    )
    assert summary.final_result.done is True
    assert summary.final_state.final_score == 1.0
    assert summary.final_state.open_abs_balance == 0.0
