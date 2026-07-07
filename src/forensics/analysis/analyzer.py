"""Backward trace analysis: given a flagged trace, find where it went wrong.

Algorithm
---------
1. Walk the spans backward (summarization → intake). For each span, ask an
   LLM-as-judge: *is this step's output a reasonable transformation of its
   input?* The judge sees the step's input, its structured output, the RAW
   model response (defensive parsing in the pipeline can mask format
   violations), and the original source document.
2. Every span gets a ``StepAssessment`` (score 1-5 + concrete issues). The
   *earliest* step in pipeline order with a significant quality drop
   (score <= SUSPECT_THRESHOLD) is the root cause — later bad steps are
   usually victims of it.
3. The root cause's issues are mapped onto the failure taxonomy, and an
   evidence chain is assembled: the root claim plus every downstream span the
   failure propagated into, each with input/output excerpts.
"""

from __future__ import annotations

import json
import re
from time import perf_counter
from typing import Any

from forensics.llm.client import LLMClient, get_llm_client
from forensics.models import (
    Diagnosis,
    Evidence,
    FailureCategory,
    Span,
    SpanStatus,
    StepAssessment,
    Trace,
)

SUSPECT_THRESHOLD = 3
EXCERPT_CHARS = 400

JUDGE_PROMPT = """You are a quality judge inside an AI-pipeline observability tool.
Assess whether this pipeline step's output is a reasonable, faithful
transformation of its input. Look for hallucinated facts, wrong decisions,
ignored instructions, and dropped information.

Return a JSON object: {{"score": 1-5, "issues": ["..."], "reasoning": "..."}}
Score 5 = faithful and correct, 1 = fundamentally wrong. List each concrete
problem as one issue string, quoting the offending value in single quotes.

<step>
{step}
</step>

<source>
{source}
</source>

<input>
{input}
</input>

<output>
{output}
</output>

<raw_response>
{raw_response}
</raw_response>"""


def _excerpt(value: Any, limit: int = EXCERPT_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _source_text(trace: Trace) -> str:
    intake = trace.span_by_step("intake")
    if intake and isinstance(intake.input_payload, dict):
        return str(intake.input_payload.get("content", ""))
    return ""


def _judge_input(span: Span, trace: Trace) -> Any:
    """The most relevant upstream data for judging this span. Classification
    and summarization are judged against the extraction output they consumed,
    not the raw tuple payload."""
    if span.step_name in {"classification", "summarization"}:
        extraction = trace.span_by_step("extraction")
        return extraction.output_payload if extraction else span.input_payload
    return span.input_payload


# Ordered taxonomy rules: first match on the root cause's issue text wins.
_CATEGORY_RULES: list[tuple[str, FailureCategory]] = [
    (r"hallucinat", FailureCategory.EXTRACTION_HALLUCINATION),
    (r"classified", FailureCategory.MISCLASSIFICATION),
    (r"misinterpret|across different currencies", FailureCategory.PROPAGATION_ERROR),
    # \b guards matter: "information" must not match "format".
    (r"\bformat\b|\binstructions?\b", FailureCategory.PROMPT_FAILURE),
    (r"\bdropped\b|\blost\b|\bcontext\b", FailureCategory.CONTEXT_LOSS),
]

_FALLBACK_BY_STEP = {
    "extraction": FailureCategory.EXTRACTION_HALLUCINATION,
    "classification": FailureCategory.MISCLASSIFICATION,
    "summarization": FailureCategory.PROMPT_FAILURE,
}


class BackwardAnalyzer:
    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or get_llm_client()

    # -- judging -----------------------------------------------------------------

    def _judge_span(self, span: Span, trace: Trace, source: str) -> StepAssessment:
        raw_response = span.llm_calls[-1].raw_response if span.llm_calls else ""
        prompt = JUDGE_PROMPT.format(
            step=span.step_name,
            source=source,
            input=json.dumps(_judge_input(span, trace), ensure_ascii=False, default=str),
            output=json.dumps(span.output_payload, ensure_ascii=False, default=str),
            raw_response=raw_response,
        )
        response = self.llm.complete("judge", prompt)
        try:
            verdict = json.loads(response.text)
        except json.JSONDecodeError:
            verdict = {"score": 3, "issues": ["judge returned unparseable verdict"], "reasoning": ""}
        return StepAssessment(
            step_name=span.step_name,
            step_index=span.step_index,
            score=max(1, min(5, int(verdict.get("score", 3)))),
            issues=[str(i) for i in verdict.get("issues", [])],
            reasoning=str(verdict.get("reasoning", "")),
        )

    # -- taxonomy -----------------------------------------------------------------

    @staticmethod
    def _categorize(root: StepAssessment) -> FailureCategory:
        blob = " ".join(root.issues).lower()
        for pattern, category in _CATEGORY_RULES:
            if re.search(pattern, blob):
                return category
        return _FALLBACK_BY_STEP.get(root.step_name, FailureCategory.UNKNOWN)

    # -- evidence chain -------------------------------------------------------------

    @staticmethod
    def _quoted_values(issues: list[str]) -> list[str]:
        return [m for issue in issues for m in re.findall(r"'([^']+)'", issue)]

    def _build_evidence(
        self, trace: Trace, root: StepAssessment, assessments: list[StepAssessment]
    ) -> list[Evidence]:
        evidence: list[Evidence] = []
        root_span = trace.span_by_step(root.step_name)
        if root_span:
            evidence.append(
                Evidence(
                    step_name=root.step_name,
                    claim="; ".join(root.issues) or root.reasoning or "quality drop at this step",
                    input_excerpt=_excerpt(_judge_input(root_span, trace)),
                    output_excerpt=_excerpt(root_span.output_payload),
                )
            )
        # Downstream steps that also scored badly are propagation victims.
        for a in assessments:
            if a.step_index > root.step_index and a.score <= SUSPECT_THRESHOLD:
                span = trace.span_by_step(a.step_name)
                evidence.append(
                    Evidence(
                        step_name=a.step_name,
                        claim="; ".join(a.issues) or "affected downstream step",
                        input_excerpt=_excerpt(_judge_input(span, trace)) if span else "",
                        output_excerpt=_excerpt(span.output_payload) if span else "",
                    )
                )
        # Even if downstream judged fine, show where the tainted values landed.
        tainted = self._quoted_values(root.issues)
        final = trace.spans[-1] if trace.spans else None
        if tainted and final and final.step_name != root.step_name:
            final_text = json.dumps(final.output_payload, ensure_ascii=False, default=str)
            landed = [v for v in tainted if v and v in final_text]
            if landed and not any(e.step_name == final.step_name for e in evidence):
                evidence.append(
                    Evidence(
                        step_name=final.step_name,
                        claim=(
                            f"tainted value(s) {', '.join(repr(v) for v in landed)} from "
                            f"{root.step_name} propagated into the final output"
                        ),
                        output_excerpt=_excerpt(final.output_payload),
                    )
                )
        return evidence

    @staticmethod
    def _explanation(root: StepAssessment, evidence: list[Evidence]) -> str:
        head = (
            f"Step {root.step_index + 1} ({root.step_name}) is the root cause: "
            f"{'; '.join(root.issues) or root.reasoning}"
        )
        downstream = [e for e in evidence if e.step_name != root.step_name]
        if downstream:
            hops = ", ".join(f"{e.step_name} ({e.claim})" for e in downstream)
            return f"{head}. This propagated downstream to: {hops}."
        return f"{head}."

    # -- entrypoint --------------------------------------------------------------------

    def analyze(self, trace: Trace) -> Diagnosis:
        t0 = perf_counter()
        source = _source_text(trace)

        # A step that raised is the root cause outright — no judging needed.
        errored = next((s for s in trace.spans if s.status == SpanStatus.ERROR), None)
        if errored is not None:
            return Diagnosis(
                trace_id=trace.trace_id,
                root_cause_step=errored.step_name,
                category=FailureCategory.STEP_EXCEPTION,
                explanation=(
                    f"Step {errored.step_index + 1} ({errored.step_name}) raised an "
                    f"exception and aborted the pipeline."
                ),
                evidence=[
                    Evidence(
                        step_name=errored.step_name,
                        claim=(errored.error or "exception").strip().splitlines()[-1],
                        input_excerpt=_excerpt(errored.input_payload),
                    )
                ],
                analysis_ms=(perf_counter() - t0) * 1000,
            )

        # Judge every span, walking backward from the final step.
        assessments = [self._judge_span(s, trace, source) for s in reversed(trace.spans)]
        assessments.sort(key=lambda a: a.step_index)

        suspects = [a for a in assessments if a.score <= SUSPECT_THRESHOLD]
        if not suspects:
            return Diagnosis(
                trace_id=trace.trace_id,
                root_cause_step="none",
                category=FailureCategory.UNKNOWN,
                explanation=(
                    "No step shows a significant quality drop relative to its input. "
                    "The output may be limited by the source document itself, or the "
                    "failure is outside the judge's current checks."
                ),
                step_assessments=assessments,
                analysis_ms=(perf_counter() - t0) * 1000,
            )

        root = min(suspects, key=lambda a: a.step_index)
        evidence = self._build_evidence(trace, root, assessments)
        return Diagnosis(
            trace_id=trace.trace_id,
            root_cause_step=root.step_name,
            category=self._categorize(root),
            explanation=self._explanation(root, evidence),
            evidence=evidence,
            step_assessments=assessments,
            analysis_ms=(perf_counter() - t0) * 1000,
        )
