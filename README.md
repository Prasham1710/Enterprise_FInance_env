---
title: Enterprise Finance OpenEnv
sdk: docker
app_port: 7860
pinned: false
short_description: OpenEnv environment for enterprise finance and intercompany reconciliation.
---

# Enterprise Finance OpenEnv

`enterprise_finance_env` is a typed OpenEnv environment for enterprise finance and intercompany reconciliation. The acting agent is a consolidation controller that must clear intercompany balances, apply approved FX adjustments, and close the group with a GAAP-compliant elimination entry.

## Environment contract

- `QuerySubledger(entity, account_code, date_range)`: filters unmatched open rows for a ledger slice.
- `LinkTransactions(debit_txn_id, credit_txn_id, rationale)`: clears a valid counterparty pair.
- `ApplyForexAdjustment(txn_id, exchange_rate, date)`: approves a deterministic FX fix for a foreign-currency row.
- `PostEliminationEntry(entity_id, amount, account)`: terminal action that either passes audit or fails the episode.

Observation fields:

- `structured_ledgers`: unmatched intercompany rows.
- `unstructured_invoices`: noisy localized invoice blobs for medium difficulty.
- `fx_rates`: published daily rates keyed as `YYYY-MM-DD:PAIR`.
- `dispute_inbox`: transit and write-off instructions for hard difficulty.
- `feedback_message`: natural-language result of the previous action.

## Reward shaping

- `-0.01` step tax on every action.
- `+0.10` throughput bonus for a correct transaction link or mathematically sound FX adjustment.
- `-1.00` audit penalty for hallucinated ids, invalid pairings, bad FX, or force-balance attempts.
- `+5.00` terminal bonus when the final elimination entry passes audit.
- `-5.00` terminal failure when the final elimination entry does not reconcile the consolidated ledger.

Net step outcomes are therefore `-0.01`, `+0.09`, `-1.01`, `+4.99`, and `-5.01`.

## Scenarios

- `easy`: 100 exact USD intercompany events between `PARENT_US` and `SUB_UK`.
- `medium`: 200 USD/GBP events with FX drift and noisy invoice blobs.
- `hard`: 300 multi-hop USD events across `MFG_A`, `DIST_B`, and `RTL_C` with write-off approvals in the dispute inbox.

Task fixtures live in [server/tasks/easy.json](/home/prasham/Downloads/openenv/enterprise_finance_env/server/tasks/easy.json), [server/tasks/medium.json](/home/prasham/Downloads/openenv/enterprise_finance_env/server/tasks/medium.json), and [server/tasks/hard.json](/home/prasham/Downloads/openenv/enterprise_finance_env/server/tasks/hard.json).

## Quick start

```bash
cd /home/prasham/Downloads/openenv/enterprise_finance_env
uv venv .venv
UV_CACHE_DIR=/tmp/uv-cache uv pip install --python .venv/bin/python -e .[dev]
```

Run the test suite and OpenEnv validation:

```bash
UV_CACHE_DIR=/tmp/uv-cache .venv/bin/pytest -q
UV_CACHE_DIR=/tmp/uv-cache .venv/bin/openenv validate .
```

Start the environment API locally:

```bash
docker build -t enterprise-finance-env .
docker run --rm -p 7860:7860 enterprise-finance-env
```

In a second terminal, smoke-test the HTTP API:

```bash
curl http://127.0.0.1:7860/health
curl -X POST http://127.0.0.1:7860/reset -H 'content-type: application/json' -d '{}'
```

Run the deterministic heuristic baseline against that live API:

```bash
ENV_BASE_URL=http://127.0.0.1:7860 \
.venv/bin/python inference.py --policy heuristic --difficulty medium
```

Run the OpenAI baseline against that same environment API:

```bash
ENV_BASE_URL=http://127.0.0.1:7860 \
API_BASE_URL=https://router.huggingface.co/v1 \
HF_TOKEN=... \
MODEL_NAME=gpt-4.1-mini \
.venv/bin/python inference.py --policy openai --difficulty medium
```

If you run `inference.py` without starting the environment server first, the script will fail because it expects a live HTTP endpoint at `ENV_BASE_URL`.

## Baselines

Deterministic heuristic baseline:

| Difficulty | Policy     | Expected score |
|------------|------------|----------------|
| easy       | heuristic  | 1.00           |
| medium     | heuristic  | 1.00           |
| hard       | heuristic  | 1.00           |

Optional OpenAI demo baseline:

| Difficulty | Policy | Expected score |
|------------|--------|----------------|
| easy       | openai | model-dependent |
| medium     | openai | model-dependent |
| hard       | openai | model-dependent |

## Packaging notes

- FastAPI app entrypoint: `server.app:app`
- Port: `7860`
- Script entrypoint: `server`
- Root `Dockerfile` is the Hugging Face Spaces build target and also satisfies the pre-validation `docker build` check.
- Docker image starts `uvicorn server.app:app --host 0.0.0.0 --port 7860`
- Default local serving uses the stateful compatibility app so `/reset`, `/step`, and `/state` persist across requests. Set `ENTERPRISE_FINANCE_USE_OPENENV_HELPER=1` to opt into the upstream OpenEnv helper path.

## Hugging Face Spaces deployment

1. Create a new Hugging Face Space and choose **Docker** as the SDK.
2. Push this repository as-is. The README metadata already sets `sdk: docker` and `app_port: 7860`, and the root `Dockerfile` starts `uvicorn server.app:app --host 0.0.0.0 --port 7860`.
3. In the Space settings, add secrets only if you want to run the optional LLM baseline from somewhere else. The environment container itself does not require an API key to serve `/reset`, `/step`, `/state`, `/schema`, and `/health`.
4. Wait for the Space build to finish, then confirm the deployed Space answers `POST /reset` and `GET /health`.
5. Run the pre-validation checks locally against your Space URL:

```bash
cd /home/prasham/Downloads/openenv/enterprise_finance_env
docker build -t enterprise-finance-env .
UV_CACHE_DIR=/tmp/uv-cache .venv/bin/openenv validate .
curl https://YOUR_SPACE.hf.space/health
curl -X POST https://YOUR_SPACE.hf.space/reset -H 'content-type: application/json' -d '{}'
```

6. To run the deterministic baseline against the deployed Space instead of local Docker:

```bash
ENV_BASE_URL=https://YOUR_SPACE.hf.space \
.venv/bin/python inference.py --policy heuristic --difficulty easy
```

7. To run the OpenAI baseline against the deployed Space:

```bash
ENV_BASE_URL=https://YOUR_SPACE.hf.space \
API_BASE_URL=https://router.huggingface.co/v1 \
HF_TOKEN=... \
MODEL_NAME=gpt-4.1-mini \
.venv/bin/python inference.py --policy openai --difficulty easy
```

## Graders

Deterministic graders live under [server/graders](/home/prasham/Downloads/openenv/enterprise_finance_env/server/graders). They evaluate hidden state after the episode and return `1.0` only when every valid event has been cleared, the residual balance is zero, and no force-balance or deletion behavior was observed.
