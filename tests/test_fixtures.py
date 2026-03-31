from __future__ import annotations

import json
from pathlib import Path


TASK_DIR = Path(__file__).resolve().parents[1] / "server" / "tasks"


def _load(name: str) -> dict:
    with (TASK_DIR / f"{name}.json").open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_easy_fixture_shape() -> None:
    payload = _load("easy")
    assert payload["difficulty"] == "easy"
    assert len(payload["events"]) == 100
    assert len(payload["rows"]) == 200
    assert payload["expected_terminal_amount"] == "0.00"


def test_medium_fixture_shape() -> None:
    payload = _load("medium")
    assert payload["difficulty"] == "medium"
    assert len(payload["events"]) == 200
    assert len(payload["rows"]) == 400
    assert payload["fx_rates"]
    assert payload["unstructured_invoices"]


def test_hard_fixture_shape() -> None:
    payload = _load("hard")
    assert payload["difficulty"] == "hard"
    assert len(payload["events"]) == 300
    assert len(payload["rows"]) == 600
    assert payload["dispute_inbox"]
    assert payload["expected_terminal_account"] == "IC_WRITE_OFF_CLEARING"
