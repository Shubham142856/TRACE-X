# TRACE-X: a self-correcting engineering agent harness for PLE

TRACE-X is an entry for the Kaggle hackathon
[Google - Agent Harness on Physical-Engineering's Last Exam](https://www.kaggle.com/competitions/physical-engineerings-last-exam).
It drives one model through long engineering tasks (calculation packages, design reviews, drawing revisions, IFC
models, memos) and makes the work reliable through **evidence, independent verification, root-cause analysis and
targeted recovery**.

It is built on the PLE `plan-verify` starter (Apache-2.0, Google LLC), with MCP tool support ported from the PLE
`custom-openai` sample.

## How it works

```
task ──> Planner (read-only) ──> plan + JSON deliverable manifest + hard constraints
              │
              v
         Worker (bash, python, read/write, task MCP tools, record_evidence)
              │   gets a list of the supplied files; sent back if it stops without opening them
              │   writes a full first draft early, logs every key number in the evidence ledger
              v
     ┌──> Deterministic checker (no model calls): every deliverable exists, is non-empty,
     │         opens as its format (PDF, Office zip, JSON, IFC, DXF...), and is not a blank template
     │        │
     │        v
     │   Fresh-context verifier: sees only task, plan, ledger, checker report, summary;
     │         re-checks files and numbers; returns JSON issues, each with one root-cause label
     │        │
     │        v
     │   Budget governor: enough time and tokens left? hard issues only when low
     │        │
     └── Targeted recovery: only failing items go back to the worker, grouped by root cause,
              each with its recovery playbook (max 2 rounds)
              │
              v
            done + TRACEX_REPORT log line (tokens, calls, stage times, verdicts, root-cause tags)
```

Root-cause labels: `missing_deliverable`, `wrong_path_or_format`, `misread_input`, `wrong_code_clause`,
`unit_error`, `calculation_error`, `constraint_violation`, `unsupported_claim`, `incomplete`, `other`.

## Files

| File | Purpose |
|---|---|
| `serve.py` | Entry point that starts the WebSocket server |
| `harness.py` | The harness: roles, tools, MCP, ledger, checker, verifier, recovery, governor |
| `taskbridge.py` | PLE serve protocol (unchanged from the PLE samples) |
| `submission.yaml` | Model (`google-cloud/gpt-oss-120b`), install and serve commands, run settings |
| `dev/lean_settings.txt` | Tighter caps for dev runs on Groq's free tier |
| `dev/free_settings.txt`, `dev/openrouter_free_proxy.yaml` | Caps and local proxy for dev runs on OpenRouter's free GLM 5.3 |
| `dev/run_dev.sh` | Runs the kit check, dev tasks, the ablation baseline and the artifact check |
| `dev/modal_proxy.yaml` | Local proxy for `gpt-oss-120b` on your own Modal endpoint |
| `dev/aistudio_proxy.yaml` | Local-only LiteLLM proxy: `gpt-oss-120b` from a Groq key, `gemini-4-hydrogen` from a Google AI Studio key |
| `tests/` | Offline tests of the checker, manifest, verdict parsing and recovery prompt |

## Settings (`env:` in `submission.yaml`)

| Variable | Default | Meaning |
|---|---|---|
| `REASONING_EFFORT` | `high` | Model reasoning level |
| `MAX_FIX_ROUNDS` | `2` | Verify-and-fix rounds after the first draft |
| `TOKEN_BUDGET` | `70000000` | No new verify or fix round past this many tokens (the hard cap is 100M) |
| `TRACEX_VERIFY` | `1` | `0` turns off the checker, verifier and recovery (ablation baseline) |
| `MODEL_RETRIES` | `5` | Instant retries of a failed model call, before the waits below |
| `RATE_LIMIT_WAIT_SEC` / `RATE_LIMIT_PATIENCE_SEC` | `60` / `5400` | How long to wait out HTTP 429 per try / per task |
| `MAX_CALLS`, `PLAN_MAX_CALLS`, `VERIFY_MAX_CALLS`, `FIX_MAX_CALLS` | `0` (no cap) | Lean mode: model calls per task and per role; the worker leaves room for checking and one fix |
| `KEEP_PLAN_READING` | `0` | `1`: the worker goes on from the planner's conversation with all it read (fewer calls, more tokens) |
| `MIN_CALL_INTERVAL_SEC`, `RESULT_CHARS`, `PLAN_CHARS`, `REVIEW_CHARS` | `0`, `20000`, `0`, `0` | Lean mode: pause between calls, tool-output size, plan size, verifier briefing size (0 = no cap) |

## Running the dev set

Needs Linux with Docker, about 16 GB RAM and 60 GB disk. Set your keys as environment variables yourself, one per
provider: `GROQ_API_KEY` (Groq, gpt-oss-120b) or `OPENROUTER_API_KEY` (OpenRouter, the same model without a daily
cap; used when both are set), or `MODAL_URL` and `MODAL_API_KEY` (your own gpt-oss-120b endpoint on Modal; used
first), optionally `GEMINI_API_KEY` (Google AI Studio with billing on, Gemini 4 Hydrogen as
comparison model; Google may use free-tier prompts to improve its products, which the dataset's terms do not allow) and `HF_TOKEN` (Hugging Face read token, after accepting the
[dataset's terms](https://huggingface.co/datasets/google/physical-engineerings-last-exam)).

```bash
dev/run_dev.sh check                          # kit check: build, model, smoke, MCP
TASKS=wind-diaphragm-shear dev/run_dev.sh run      # one task on gpt-oss-120b, writes artifacts/
TASKS=wind-diaphragm-shear dev/run_dev.sh lean     # same task within Groq's free tier, not exported
TASKS=wind-diaphragm-shear dev/run_dev.sh glm      # same task on GLM 5.2 through OpenRouter (comparison)
TASKS=wind-diaphragm-shear dev/run_dev.sh glm-free # harness test on the free GLM 5.3 (50 requests a day)
TASKS=wind-diaphragm-shear GEMINI_BILLED=1 dev/run_dev.sh gemini   # same task on Gemini 4 Hydrogen (comparison)
TASKS=... dev/run_dev.sh baseline                  # same tasks with TRACE-X layers off
dev/run_dev.sh artifacts                      # kit artifacts
```

Dev runs use gpt-oss-120b on OpenRouter, or on Groq, whose free tier (100 calls and 200,000 tokens a day) needs
the `lean` mode and allows about one task a day. `glm-free` tests the harness on a
model the competition does not list, so its results never go into `artifacts/`. gpt-oss-120b is the local judge. Organizers
re-score `artifacts/` with the official judge.

## Tests

```bash
uv run --with pytest --with openpyxl --with openai==3.26.1 --with websockets==15.0.1 python -m pytest -q tests
```

## License

Apache-2.0. See `LICENSE`.
