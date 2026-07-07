"""The 4-step document pipeline: intake → extraction → classification → summarization.

Each step is a clean, isolated, typed function: Pydantic model in, Pydantic
model out, instrumented with a single ``@traced_step`` decorator. Steps parse
LLM output defensively — a malformed model response never crashes the pipeline;
it becomes a low-confidence output that the tracing layer and the judge can
see and diagnose (that's the point of the tool).
"""

from __future__ import annotations

import json
import logging
import re

from forensics.llm.client import LLMClient, get_llm_client
from forensics.models import (
    ClassificationOutput,
    DocumentType,
    Entity,
    ExtractionOutput,
    IntakeOutput,
    RawDocument,
    SummaryOutput,
    Trace,
)
from forensics.pipeline import prompts
from forensics.tracing import StepContext, TraceRecorder, traced_step

logger = logging.getLogger(__name__)


def _parse_json_object(text: str) -> dict | None:
    """Best-effort JSON extraction from an LLM response."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


class DocumentPipeline:
    """Orchestrates the four steps under a single trace."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm or get_llm_client()

    # -- steps ---------------------------------------------------------------

    @traced_step("intake")
    def intake(self, ctx: StepContext, document: RawDocument) -> IntakeOutput:
        content = document.content.replace("\r\n", "\n").strip()
        normalized = document.model_copy(update={"content": content})
        out = IntakeOutput(
            document=normalized,
            char_count=len(content),
            word_count=len(content.split()),
            line_count=content.count("\n") + 1,
        )
        ctx.span.set_confidence(5)  # deterministic step
        return out

    @traced_step("extraction")
    def extract(self, ctx: StepContext, intake: IntakeOutput) -> ExtractionOutput:
        doc = intake.document
        response = ctx.llm.complete("extraction", prompts.extraction_prompt(doc.content))
        parsed = _parse_json_object(response.text) or {}
        entities = []
        for item in parsed.get("entities", []):
            try:
                entities.append(Entity(**item))
            except Exception:  # noqa: BLE001 - tolerate malformed rows
                logger.warning("dropping malformed entity: %r", item)
        confidence = int(parsed.get("confidence", 1) or 1)
        out = ExtractionOutput(
            document_id=doc.document_id,
            entities=entities,
            confidence=max(1, min(5, confidence)),
        )
        ctx.span.set_confidence(out.confidence)
        return out

    @traced_step("classification")
    def classify(
        self, ctx: StepContext, payload: tuple[IntakeOutput, ExtractionOutput]
    ) -> ClassificationOutput:
        intake, extraction = payload
        doc = intake.document
        response = ctx.llm.complete(
            "classification", prompts.classification_prompt(doc.content, extraction.entities)
        )
        parsed = _parse_json_object(response.text) or {}
        try:
            doc_type = DocumentType(parsed.get("document_type", "unknown"))
        except ValueError:
            doc_type = DocumentType.UNKNOWN
        confidence = int(parsed.get("confidence", 1) or 1)
        out = ClassificationOutput(
            document_id=doc.document_id,
            document_type=doc_type,
            rationale=str(parsed.get("rationale", "")),
            confidence=max(1, min(5, confidence)),
        )
        ctx.span.set_confidence(out.confidence)
        return out

    @traced_step("summarization")
    def summarize(
        self,
        ctx: StepContext,
        payload: tuple[IntakeOutput, ExtractionOutput, ClassificationOutput],
    ) -> SummaryOutput:
        intake, extraction, classification = payload
        doc = intake.document
        response = ctx.llm.complete(
            "summarization",
            prompts.summarization_prompt(
                doc.content, classification.document_type, extraction.entities
            ),
        )
        parsed = _parse_json_object(response.text)
        if parsed is None:
            # The model ignored the JSON contract. Preserve the raw text as the
            # summary with rock-bottom confidence so the judge can classify
            # this as a prompt failure instead of the pipeline crashing.
            out = SummaryOutput(
                document_id=doc.document_id,
                document_type=classification.document_type,
                summary=response.text.strip(),
                key_points=[],
                confidence=1,
            )
        else:
            confidence = int(parsed.get("confidence", 1) or 1)
            out = SummaryOutput(
                document_id=doc.document_id,
                document_type=classification.document_type,
                summary=str(parsed.get("summary", "")),
                key_points=[str(k) for k in parsed.get("key_points", [])],
                confidence=max(1, min(5, confidence)),
            )
        ctx.span.set_confidence(out.confidence)
        return out

    # -- orchestration --------------------------------------------------------

    def run(self, document: RawDocument) -> Trace:
        """Execute all steps under one trace. Never raises: a step exception is
        captured on its span and the trace is finalized as FAILURE."""
        trace = Trace(document_id=document.document_id, document_filename=document.filename)
        recorder = TraceRecorder(trace)
        final = None
        failed = False
        try:
            intake = self.intake(recorder, document)
            extraction = self.extract(recorder, intake)
            classification = self.classify(recorder, (intake, extraction))
            final = self.summarize(recorder, (intake, extraction, classification))
        except Exception:  # noqa: BLE001 - error is preserved on the span
            logger.exception("pipeline failed for document %s", document.document_id)
            failed = True
        return recorder.finalize(final, failed=failed)
