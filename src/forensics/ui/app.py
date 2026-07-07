"""Streamlit trace explorer.

Run with:  streamlit run src/forensics/ui/app.py
(or `forensics ui`). Talks directly to the library/storage layer, so it works
with or without the REST API running.

Views:
- Traces: pipeline graph per trace, color-coded (green healthy / yellow low
  confidence / red root cause or error), full span drill-down, one-click
  "Flag as bad output" that runs backward analysis, confirm/override form
  that mints eval cases, and a received/produced/corrected diff view.
- Analytics: failure categories, failing steps, failure rate over time,
  time-to-root-cause, eval dataset growth, regression trend.
"""

from __future__ import annotations

import json

import streamlit as st

from forensics.analysis.analyzer import BackwardAnalyzer
from forensics.evals.dataset import create_eval_case
from forensics.evals.regression import run_regression
from forensics.models import FailureCategory, Trace
from forensics.pipeline.runner import DocumentPipeline
from forensics.storage.store import TraceStore

st.set_page_config(page_title="Failure Forensics", page_icon="🔬", layout="wide")

GREEN, YELLOW, RED, GRAY = "#2e7d32", "#f9a825", "#c62828", "#9e9e9e"


@st.cache_resource
def services() -> tuple[TraceStore, BackwardAnalyzer, DocumentPipeline]:
    return TraceStore(), BackwardAnalyzer(), DocumentPipeline()


store, analyzer, pipeline = services()


def span_color(span: dict, root_step: str | None) -> str:
    if span["step_name"] == root_step or span["status"] == "error":
        return RED
    conf = span.get("confidence")
    if conf is not None and conf <= 3:
        return YELLOW
    return GREEN


def pipeline_graph(trace: Trace) -> str:
    root = trace.diagnosis.root_cause_step if trace.diagnosis else None
    lines = ["digraph G {", 'rankdir="LR";', 'node [shape=box, style="rounded,filled", fontcolor=white];']
    prev = None
    for s in trace.spans:
        d = s.model_dump(mode="json")
        color = span_color(d, root)
        conf = f"\\nconf {s.confidence}/5" if s.confidence else ""
        lines.append(f'"{s.step_name}" [fillcolor="{color}", label="{s.step_name}{conf}\\n{s.latency_ms:.0f} ms"];')
        if prev:
            lines.append(f'"{prev}" -> "{s.step_name}";')
        prev = s.step_name
    lines.append("}")
    return "\n".join(lines)


def render_diff_view(trace: Trace) -> None:
    if not trace.diagnosis or trace.diagnosis.root_cause_step == "none":
        return
    span = trace.span_by_step(trace.diagnosis.root_cause_step)
    if span is None:
        return
    corrected = None
    for case in store.list_eval_cases():
        if case.trace_id == trace.trace_id and case.corrected_output is not None:
            corrected = case.corrected_output
    st.subheader("Diff view — root cause step")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption("What the step received")
        st.json(span.input_payload)
    with c2:
        st.caption("What it produced (divergence)")
        st.json(span.output_payload)
    with c3:
        st.caption("What it should have produced")
        if corrected is not None:
            st.json(corrected)
        else:
            st.info("No human correction yet — confirm the diagnosis with a corrected output.")


def render_trace(trace: Trace) -> None:
    st.graphviz_chart(pipeline_graph(trace))
    if trace.diagnosis:
        d = trace.diagnosis
        badge = "✅ confirmed" if d.confirmed else ("❌ overridden" if d.confirmed is False else "⏳ unconfirmed")
        st.error(
            f"**Root cause: {d.root_cause_step}** · category `{d.category.value}` · "
            f"analyzed in {d.analysis_ms:.0f} ms · {badge}\n\n{d.explanation}"
        )
        with st.expander("Evidence chain", expanded=True):
            for ev in d.evidence:
                st.markdown(f"**{ev.step_name}** — {ev.claim}")
                if ev.input_excerpt:
                    st.code(ev.input_excerpt, language="json")
                if ev.output_excerpt:
                    st.code(ev.output_excerpt, language="json")
        if d.step_assessments:
            st.caption("Judge scores per step")
            st.table(
                [
                    {"step": a.step_name, "score": f"{a.score}/5", "issues": "; ".join(a.issues) or "—"}
                    for a in d.step_assessments
                ]
            )

    render_diff_view(trace)

    st.subheader("Spans")
    root = trace.diagnosis.root_cause_step if trace.diagnosis else None
    for s in trace.spans:
        d = s.model_dump(mode="json")
        dot = {"#2e7d32": "🟢", "#f9a825": "🟡", "#c62828": "🔴"}[span_color(d, root)]
        with st.expander(f"{dot} step {s.step_index + 1}: {s.step_name} · {s.latency_ms:.0f} ms · conf {s.confidence or '—'}/5"):
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Input")
                st.json(s.input_payload)
            with c2:
                st.caption("Output")
                st.json(s.output_payload)
            for i, call in enumerate(s.llm_calls):
                st.caption(f"LLM call {i + 1} · {call.model} · {call.input_tokens}+{call.output_tokens} tok")
                st.code(call.prompt, language="text")
                st.code(call.raw_response, language="json")
            if s.error:
                st.code(s.error)

    # -- flag & confirm -------------------------------------------------------
    st.divider()
    if not trace.flagged:
        if st.button("🚩 Flag as bad output", type="primary", key=f"flag_{trace.trace_id}"):
            with st.spinner("Running backward root-cause analysis…"):
                diagnosis = analyzer.analyze(trace)
                store.set_diagnosis(trace.trace_id, diagnosis, flagged=True)
            st.rerun()
    elif trace.diagnosis and trace.diagnosis.confirmed is None:
        st.markdown("**Confirm the diagnosis** (confirmed flags become eval cases)")
        with st.form(f"confirm_{trace.trace_id}"):
            agree = st.radio("Diagnosis is…", ["correct", "wrong — override"], horizontal=True)
            cat = st.selectbox("Failure category", [c.value for c in FailureCategory],
                               index=[c.value for c in FailureCategory].index(trace.diagnosis.category.value))
            step = st.selectbox("Root cause step", [s.step_name for s in trace.spans],
                                index=next((i for i, s in enumerate(trace.spans)
                                            if s.step_name == trace.diagnosis.root_cause_step), 0))
            corrected = st.text_area("Corrected output (JSON, optional)")
            notes = st.text_input("Notes")
            if st.form_submit_button("Save & mint eval case"):
                d = trace.diagnosis
                d.confirmed = True
                if agree != "correct":
                    d.category = FailureCategory(cat)
                    d.root_cause_step = step
                t = store.set_diagnosis(trace.trace_id, d, flagged=True)
                corrected_payload = None
                if corrected.strip():
                    try:
                        corrected_payload = json.loads(corrected)
                    except json.JSONDecodeError:
                        corrected_payload = corrected
                store.save_eval_case(create_eval_case(t, d, corrected_payload, notes))
                st.success("Diagnosis saved and eval case added to the dataset.")
                st.rerun()


def traces_page() -> None:
    st.title("🔬 Failure Forensics — Trace Explorer")
    with st.expander("➕ Run a new document through the pipeline"):
        content = st.text_area("Document text", height=160)
        name = st.text_input("Filename", "pasted.txt")
        if st.button("Run pipeline") and content.strip():
            from forensics.models import RawDocument

            trace = pipeline.run(RawDocument(content=content, filename=name))
            store.save_trace(trace)
            st.success(f"Trace {trace.trace_id} → {trace.status.value}")

    status = st.sidebar.selectbox("Status filter", ["all", "success", "degraded", "failure"])
    rows = store.list_traces(status=None if status == "all" else status)
    if not rows:
        st.info("No traces yet. Run `forensics demo` or ingest a document above.")
        return
    labels = {
        f"{'🔴' if r['status'] == 'failure' else '🟡' if r['status'] == 'degraded' else '🟢'} "
        f"{r['filename']} · {r['trace_id']} · conf {r['min_confidence']}": r["trace_id"]
        for r in rows
    }
    choice = st.sidebar.radio("Traces", list(labels), label_visibility="collapsed")
    trace = store.get_trace(labels[choice])
    if trace:
        render_trace(trace)


def analytics_page() -> None:
    st.title("📊 Failure Analytics")
    summary = store.analytics_summary()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Traces", summary["total_traces"])
    c2.metric("Failure rate", f"{summary['failure_rate'] * 100:.1f}%")
    ttrc = summary["avg_time_to_root_cause_ms"]
    c3.metric("Avg time to root cause", f"{ttrc:.0f} ms" if ttrc else "—")
    c4.metric("Eval cases", summary["eval_cases"])

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Failures by category")
        if summary["failures_by_category"]:
            st.bar_chart(summary["failures_by_category"])
        else:
            st.info("No diagnosed failures yet.")
    with c2:
        st.subheader("Root-cause step")
        if summary["failures_by_root_step"]:
            st.bar_chart(summary["failures_by_root_step"])
        else:
            st.info("No diagnosed failures yet.")

    st.subheader("Failure rate over time")
    per_day = summary["traces_per_day"]
    if per_day:
        st.line_chart(
            {d["day"]: (d["failures"] / d["total"] if d["total"] else 0) for d in per_day}
        )

    st.subheader("Regression trend — known issues resolved")
    trend = summary["regression_trend"]
    if trend:
        st.line_chart(
            [{"resolved": r["resolved"], "still failing": r["still_failing"]} for r in trend]
        )
    else:
        st.info("No regression runs yet.")
    if st.button("▶ Run regression suite now"):
        with st.spinner("Re-running eval dataset against the current pipeline…"):
            run = run_regression(store, pipeline, analyzer)
        st.success(f"{run.resolved}/{run.total_cases} known issues resolved.")
        st.rerun()


page = st.sidebar.radio("View", ["Traces", "Analytics & Evals"])
if page == "Traces":
    traces_page()
else:
    analytics_page()
