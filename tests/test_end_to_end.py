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
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeChoice:
    def __init__(self, content: str) -> None:
        self.message = _FakeMessage(content)


class _FakeCompletion:
    def __init__(self, content: str) -> None:
        self.choices = [_FakeChoice(content)]


class _HeuristicChatCompletions:
    def create(self, *, messages, **kwargs):  # noqa: ANN001
        del kwargs
        prompt = messages[-1]["content"]
        obs_json = prompt.split("Observation JSON:\n", 1)[1].rsplit(
            "\nReply with the next action as exactly one JSON object.",
            1,
        )[0]
        observation = EnterpriseFinanceObservation.model_validate_json(obs_json)

        pairs = _pair_by_reference(observation)
        if pairs:
            debit_txn_id, credit_txn_id = pairs[0]
            content = json.dumps(
                {
                    "type": "link_transactions",
                    "debit_txn_id": debit_txn_id,
                    "credit_txn_id": credit_txn_id,
                    "rationale": "Counterparty references and debit-credit orientation agree.",
                }
            )
            return _FakeCompletion(content)

        return _FakeCompletion(
            json.dumps(
                {
                    "type": "post_elimination_entry",
                    "entity_id": "GROUP",
                    "amount": 0.0,
                    "account": "IC_ELIM_CLEARING",
                }
            )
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
        difficulty="easy",
        model="fake-model",
        max_steps=200,
    )
    assert summary.final_result.done is True
    assert summary.final_state.final_score == 1.0
    assert summary.final_state.open_abs_balance == 0.0
