"""Minting eval cases from confirmed human flags.

Every confirmed diagnosis becomes a permanent regression test: the original
document, the step that failed, the bad output it produced, and (optionally)
the human-corrected output. The dataset only ever grows — it is the compound
interest of every debugging session.
"""

from __future__ import annotations

from typing import Any

from forensics.models import Diagnosis, EvalCase, Trace


def create_eval_case(
    trace: Trace,
    diagnosis: Diagnosis,
    corrected_output: Any = None,
    notes: str = "",
) -> EvalCase:
    intake = trace.span_by_step("intake")
    content = ""
    if intake and isinstance(intake.input_payload, dict):
        content = str(intake.input_payload.get("content", ""))
    failing_span = trace.span_by_step(diagnosis.root_cause_step)
    return EvalCase(
        trace_id=trace.trace_id,
        document_id=trace.document_id,
        document_content=content,
        failing_step=diagnosis.root_cause_step,
        category=diagnosis.category,
        bad_output=failing_span.output_payload if failing_span else trace.final_output,
        corrected_output=corrected_output,
        notes=notes,
    )
