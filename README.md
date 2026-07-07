# 🔬 Failure Forensics for AI Pipelines

**When a multi-step AI pipeline produces garbage, which step broke?**

Failure Forensics is an observability layer for multi-step LLM pipelines that
traces every intermediate step, automatically diagnoses *where* a bad output
originated, and turns every confirmed failure into a permanent regression test.
It reduces mean time to root cause from hours of manual prompt archaeology to
seconds of automated backward analysis.

```
document ──▶ intake ──▶ extraction ──▶ classification ──▶ summarization ──▶ output
                │            │               │                  │
                └────────────┴──── spans ────┴──────────────────┘
                                     │
             trace (JSON + SQLite) ──┴──▶ 🚩 flag ──▶ backward analysis ──▶ root cause
                                                            │
                                        eval dataset ◀── confirm ──▶ regression trend
```

## What it does

1. **Traced pipeline** — a 4-step document pipeline (intake → entity extraction
   → classification → summarization) where every step is a typed, isolated
   function. Instrumenting a step is one line: `@traced_step("extraction")`.
   Each span captures input, output, the exact LLM prompt, the **raw** model
   response, tokens, latency, self-reported confidence (1–5), and errors.
2. **Backward root-cause analysis** — flag a bad output and the analyzer walks
   the trace backward, using an LLM-as-judge to score each step's output
   *given its input*. The earliest step with a significant quality drop is the
   root cause. Failures are categorized into a taxonomy:
   `extraction_hallucination`, `misclassification`, `propagation_error`,
   `prompt_failure`, `context_loss`, `step_exception` — with a structured
   evidence chain (e.g. *"extraction hallucinated 'John Smith', which does not
   appear in the source; the value propagated into the final summary"*).
3. **Feedback → eval loop** — confirming a diagnosis mints an eval case (input
   document, failing step, bad output, human correction, category) into an
   append-only JSONL dataset. Regression runs re-execute the dataset against
   the current pipeline and chart *known issues resolved* over time.
4. **Trace explorer** — a Streamlit UI with a color-coded pipeline graph
   (green healthy / yellow low-confidence / red root cause), span drill-down
   including prompts and raw responses, a received/produced/should-have-produced
   diff view, one-click flagging, and a failure-analytics dashboard.
5. **REST API** — the same workflow (`/documents`, `/traces`, `/flag`,
   `/confirm`, `/evals/*`, `/analytics/summary`) for programmatic feedback.

## Quickstart (no API key needed)

The default `mock` provider is a deterministic offline LLM that reproduces
realistic failure modes (slot-filling hallucination, cross-currency arithmetic,
format violations, context truncation) — so the entire system, test suite, and
CI run without credentials. Point `FORENSICS_LLM_PROVIDER=openai` at production.

```bash
make setup-full          # pip install -e ".[dev,openai,ui]"
make demo                # run 50 documents; ~10 fail in distinct ways and get diagnosed
make ui                  # open the trace explorer at http://localhost:8501
make api                 # or the REST API at http://localhost:8000/docs
make test                # 24 tests, fully offline
```

With Docker:

```bash
docker compose up --build     # api on :8000, ui on :8501, shared volume
```

With OpenAI:

```bash
export FORENSICS_LLM_PROVIDER=openai OPENAI_API_KEY=sk-...
forensics demo && forensics ui
```

## Demo walkthrough

`forensics demo --count 50 --confirm` processes 50 documents. Ten are crafted
to fail in different ways; each gets flagged, diagnosed, confirmed, and minted
into the eval dataset:

| Document trap | Diagnosed root cause | Category |
|---|---|---|
| Contract naming nobody ("the undersigned") | extraction | `extraction_hallucination` |
| Invoice mixing `$` and `€` amounts | summarization | `propagation_error` |
| Letter *about* an invoice | classification | `misclassification` |
| CONFIDENTIAL report → model answers in prose | summarization | `prompt_failure` |
| Contract with 10+ entities → summary drops facts | summarization | `context_loss` |
| Contract with no dates at all | none | `unknown` (honest: source-limited) |

The last row matters: when no step shows a quality drop, the tool says so
instead of fabricating a culprit.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FORENSICS_LLM_PROVIDER` | `mock` | `mock` or `openai` |
| `OPENAI_API_KEY` | — | required for `openai` |
| `FORENSICS_OPENAI_MODEL` | `gpt-4o-mini` | production model |
| `FORENSICS_DATA_DIR` | `./data` | traces, SQLite index, eval dataset |
| `FORENSICS_OTEL_ENABLED` | `0` | mirror spans to OpenTelemetry (`[otel]` extra) |

## Project layout

```
src/forensics/
  models.py        # Pydantic contracts: step IO, Span, Trace, Diagnosis, EvalCase
  llm/client.py    # OpenAI + deterministic mock provider (simulated failure modes)
  pipeline/        # prompts + 4 typed steps + orchestrator
  tracing/         # @traced_step decorator, span recorder, optional OTel bridge
  analysis/        # backward analyzer: LLM-as-judge, taxonomy, evidence chain
  storage/         # JSON trace files + SQLite index + eval dataset
  evals/           # eval-case minting + regression runner
  api/             # FastAPI feedback loop
  ui/              # Streamlit trace explorer
  demo/            # deterministic 50-doc corpus with injected failures
tests/             # 24 offline tests covering the full loop
docs/architecture.md
```

See [docs/architecture.md](docs/architecture.md) for the design rationale,
diagrams, and the backward-analysis algorithm.

## License

MIT
