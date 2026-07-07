# Architecture

> **Pitch**: an observability system that reduces mean time to root cause for
> AI-pipeline failures from hours of manual debugging to seconds of automated
> backward analysis — and compounds every debugging session into a growing
> regression suite.

## System overview

```mermaid
flowchart LR
    subgraph Pipeline
        A[intake] --> B[extraction] --> C[classification] --> D[summarization]
    end
    subgraph Tracing
        S[(Span per step:\ninput · output · prompt ·\nraw response · tokens ·\nlatency · confidence · error)]
    end
    A -. span .-> S
    B -. span .-> S
    C -. span .-> S
    D -. span .-> S
    S --> T[Trace JSON file]
    S --> Q[(SQLite index)]
    T --> UI[Trace Explorer / REST API]
    Q --> UI
    UI -- 🚩 flag --> AN[Backward Analyzer\nLLM-as-judge]
    AN -- diagnosis + evidence chain --> UI
    UI -- confirm --> EV[(Eval dataset\nJSONL)]
    EV --> RG[Regression runner] --> Q
```

## Design decisions

### Typed steps, one-line instrumentation

Every step is `fn(ctx, TypedInput) -> TypedOutput` with Pydantic models on both
sides. The `@traced_step("name")` decorator opens a span, serializes IO,
proxies the LLM client so **every prompt and raw response is captured
verbatim**, records confidence, and times the step. If steps were spaghetti,
spans would be meaningless — the type contract is what makes a span judgeable.

### Raw responses are load-bearing

Pipelines parse defensively: a model that answers in prose instead of JSON gets
wrapped into a valid low-confidence output rather than crashing production.
That masking is correct for availability but hides the failure — so the judge
is always shown the *raw* model response from the span, which is the only
reliable signal for `prompt_failure` diagnoses.

### Confidence is a lead, not a verdict

Each LLM step self-reports confidence 1–5, stored on the span. Low-confidence
spans are the first suspects and drive the yellow highlighting in the UI. But
models are confidently wrong (the demo's hallucination trap reports 4/5), so
confidence only *prioritizes* the backward analysis — the judge decides.

### Backward analysis algorithm

Given a flagged trace:

1. If any span errored → root cause is that step (`step_exception`), done.
2. Walk spans backward (summarization → intake). For each span, an LLM-as-judge
   scores: *is this output a reasonable transformation of this input?* The
   judge sees the step input, structured output, raw model response, and the
   original source document. Verdict: `{score: 1–5, issues: [...]}`.
3. Suspects are spans with `score <= 3`. The **earliest suspect in pipeline
   order** is the root cause — later bad steps are usually victims of it.
4. The root cause's issue text is mapped onto the failure taxonomy
   (ordered regex rules with a per-step fallback).
5. An evidence chain is assembled: the root claim with input/output excerpts,
   every downstream suspect, and — even when downstream steps judged clean —
   any tainted values from the root that landed in the final output.
6. No suspects → `unknown`, with an explicit statement that the output may be
   source-limited. The tool never fabricates a culprit.

### Failure taxonomy

| Category | Meaning | Typical root step |
|---|---|---|
| `extraction_hallucination` | extracted entities that don't exist in the source | extraction |
| `misclassification` | wrong document type | classification |
| `propagation_error` | step N was correct; step N+1 misinterpreted its output | consumer step |
| `prompt_failure` | the model ignored instructions (e.g. output format) | any LLM step |
| `context_loss` | information from earlier steps was dropped | summarization |
| `step_exception` | a step raised | any |
| `unknown` | no step shows a quality drop | — |

### Storage: JSON + SQLite, deliberately boring

Full traces are one JSON file each — human-readable, diffable, attachable to a
bug report. Metadata lives in SQLite for the list views and analytics without
loading traces off disk. The eval dataset is append-only JSONL: a plain
artifact you can review, commit, or ship to another eval harness.

### The feedback loop is the product

A diagnosis a human confirms becomes an `EvalCase`: original document, failing
step, bad output, corrected output, category. Regression runs re-execute every
case against the current pipeline and judge the previously-failing step; a case
resolves when it now scores above the suspect threshold. The analytics view
charts resolved-vs-still-failing over time — the compounding value of every
debugging session, and the data that tells a team where to invest.

### Mock provider as a first-class citizen

`FORENSICS_LLM_PROVIDER=mock` is a deterministic simulated LLM with four
engineered failure modes (slot-filling hallucination, cross-currency
arithmetic, format violations, context truncation). This is what makes the
system testable: 24 offline tests and the CI demo run cover the *entire* loop
— pipeline → spans → flag → judge → taxonomy → eval case → regression —
without a network call or an API key. Swapping to OpenAI changes one env var,
not the architecture.

### OpenTelemetry bridge

Spans optionally mirror to OTel (`FORENSICS_OTEL_ENABLED=1` + the `[otel]`
extra), so pipeline steps appear in an existing Jaeger/Tempo/Honeycomb setup
alongside the rest of the infrastructure. The local JSON/SQLite record remains
the source of truth for forensics; OTel is for fleet-level correlation.

## Operational notes

- **Stateless services**: API and UI share only `FORENSICS_DATA_DIR`; scale by
  pointing them at the same volume (or swap `TraceStore` for Postgres/S3 — the
  interface is ~10 methods).
- **Docker**: non-root user, healthcheck on `/health`, data volume; compose
  file runs API + UI.
- **CI**: lint + tests on Python 3.11/3.12 + a 20-document demo smoke run, all
  offline.
- **Cost control**: judging a trace is ≤4 LLM calls, run only when a human
  flags an output (or on the eval dataset during regression runs).
