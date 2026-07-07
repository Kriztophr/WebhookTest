"""Typed data contracts for the pipeline, tracing layer, analyzer, and eval loop.

Every intermediate structure in the system is a Pydantic model. This is what
makes tracing meaningful: each span's input/output serializes to a stable,
inspectable JSON shape.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Pipeline step IO
# ---------------------------------------------------------------------------


class DocumentType(str, Enum):
    CONTRACT = "contract"
    INVOICE = "invoice"
    REPORT = "report"
    CORRESPONDENCE = "correspondence"
    UNKNOWN = "unknown"


class RawDocument(BaseModel):
    """Step 1 input: a raw document as received."""

    document_id: str = Field(default_factory=lambda: new_id("doc"))
    filename: str = "untitled.txt"
    content: str
    metadata: dict[str, str] = Field(default_factory=dict)


class IntakeOutput(BaseModel):
    """Step 1 output: normalized document plus basic stats."""

    document: RawDocument
    char_count: int
    word_count: int
    line_count: int


class Entity(BaseModel):
    entity_type: str  # person | organization | date | amount | key_term
    value: str


class ExtractionOutput(BaseModel):
    """Step 2 output: structured entities pulled from the document."""

    document_id: str
    entities: list[Entity] = Field(default_factory=list)
    confidence: int = Field(ge=1, le=5, description="Model self-reported confidence, 1-5")


class ClassificationOutput(BaseModel):
    """Step 3 output: document type decision."""

    document_id: str
    document_type: DocumentType
    rationale: str = ""
    confidence: int = Field(ge=1, le=5)


class SummaryOutput(BaseModel):
    """Step 4 output: structured summary tailored to the document type."""

    document_id: str
    document_type: DocumentType
    summary: str
    key_points: list[str] = Field(default_factory=list)
    confidence: int = Field(ge=1, le=5)


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------


class SpanStatus(str, Enum):
    OK = "ok"
    ERROR = "error"


class TraceStatus(str, Enum):
    SUCCESS = "success"
    DEGRADED = "degraded"  # completed, but at least one low-confidence step
    FAILURE = "failure"  # a step raised, or output was flagged bad


class LLMCall(BaseModel):
    """One round-trip to the LLM, captured verbatim inside a span."""

    model: str
    task: str
    prompt: str
    raw_response: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0


class Span(BaseModel):
    """One pipeline step execution: everything needed to replay/judge it."""

    span_id: str = Field(default_factory=lambda: new_id("span"))
    trace_id: str
    step_name: str
    step_index: int
    started_at: datetime
    ended_at: datetime | None = None
    latency_ms: float = 0.0
    input_payload: Any = None
    output_payload: Any = None
    llm_calls: list[LLMCall] = Field(default_factory=list)
    confidence: int | None = Field(default=None, ge=1, le=5)
    status: SpanStatus = SpanStatus.OK
    error: str | None = None


class Trace(BaseModel):
    """A complete pipeline execution."""

    trace_id: str = Field(default_factory=lambda: new_id("trace"))
    document_id: str
    document_filename: str = ""
    created_at: datetime = Field(default_factory=utcnow)
    spans: list[Span] = Field(default_factory=list)
    status: TraceStatus = TraceStatus.SUCCESS
    final_output: Any = None
    flagged: bool = False
    diagnosis: Diagnosis | None = None

    def span_by_step(self, step_name: str) -> Span | None:
        for s in self.spans:
            if s.step_name == step_name:
                return s
        return None

    @property
    def min_confidence(self) -> int | None:
        vals = [s.confidence for s in self.spans if s.confidence is not None]
        return min(vals) if vals else None

    @property
    def total_latency_ms(self) -> float:
        return sum(s.latency_ms for s in self.spans)


# ---------------------------------------------------------------------------
# Root cause analysis
# ---------------------------------------------------------------------------


class FailureCategory(str, Enum):
    EXTRACTION_HALLUCINATION = "extraction_hallucination"
    MISCLASSIFICATION = "misclassification"
    PROPAGATION_ERROR = "propagation_error"
    PROMPT_FAILURE = "prompt_failure"
    CONTEXT_LOSS = "context_loss"
    STEP_EXCEPTION = "step_exception"
    UNKNOWN = "unknown"


class StepAssessment(BaseModel):
    """LLM-as-judge verdict for a single span: is the output a reasonable
    transformation of the input?"""

    step_name: str
    step_index: int
    score: int = Field(ge=1, le=5)
    issues: list[str] = Field(default_factory=list)
    reasoning: str = ""


class Evidence(BaseModel):
    """One link in the evidence chain for a diagnosis."""

    step_name: str
    claim: str
    input_excerpt: str = ""
    output_excerpt: str = ""


class Diagnosis(BaseModel):
    """Result of backward trace analysis on a flagged trace."""

    diagnosis_id: str = Field(default_factory=lambda: new_id("diag"))
    trace_id: str
    created_at: datetime = Field(default_factory=utcnow)
    root_cause_step: str
    category: FailureCategory
    explanation: str
    evidence: list[Evidence] = Field(default_factory=list)
    step_assessments: list[StepAssessment] = Field(default_factory=list)
    analysis_ms: float = 0.0
    confirmed: bool | None = None  # None until a human weighs in


# ---------------------------------------------------------------------------
# Feedback → eval loop
# ---------------------------------------------------------------------------


class EvalCase(BaseModel):
    """A regression test case minted from a confirmed human flag."""

    case_id: str = Field(default_factory=lambda: new_id("case"))
    created_at: datetime = Field(default_factory=utcnow)
    trace_id: str
    document_id: str
    document_content: str
    failing_step: str
    category: FailureCategory
    bad_output: Any = None
    corrected_output: Any = None
    notes: str = ""


class EvalCaseResult(BaseModel):
    case_id: str
    failing_step: str
    category: FailureCategory
    resolved: bool
    score: int = Field(ge=1, le=5)
    detail: str = ""


class RegressionRun(BaseModel):
    """One re-run of the accumulated eval dataset against the current pipeline."""

    run_id: str = Field(default_factory=lambda: new_id("run"))
    created_at: datetime = Field(default_factory=utcnow)
    total_cases: int
    resolved: int
    still_failing: int
    results: list[EvalCaseResult] = Field(default_factory=list)


PIPELINE_STEPS = ["intake", "extraction", "classification", "summarization"]

# Trace forward-references Diagnosis (defined below it); resolve explicitly.
Trace.model_rebuild()
