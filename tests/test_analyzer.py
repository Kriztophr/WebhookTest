"""Backward trace analysis: root cause step + failure taxonomy per trap type."""

import pytest

from forensics.models import FailureCategory


def diagnose(pipeline, analyzer, doc):
    trace = pipeline.run(doc)
    return trace, analyzer.analyze(trace)


def test_hallucination_traced_to_extraction(pipeline, analyzer, hallucination_doc):
    trace, diagnosis = diagnose(pipeline, analyzer, hallucination_doc)
    assert diagnosis.root_cause_step == "extraction"
    assert diagnosis.category == FailureCategory.EXTRACTION_HALLUCINATION
    assert "John Smith" in diagnosis.explanation
    # Evidence chain must show the hallucination propagating into the summary.
    steps = [e.step_name for e in diagnosis.evidence]
    assert "extraction" in steps
    assert "summarization" in steps


def test_mixed_currency_is_propagation_error_in_summarization(
    pipeline, analyzer, mixed_currency_doc
):
    trace, diagnosis = diagnose(pipeline, analyzer, mixed_currency_doc)
    assert diagnosis.root_cause_step == "summarization"
    assert diagnosis.category == FailureCategory.PROPAGATION_ERROR
    # Upstream extraction must be judged healthy: it was correct.
    extraction = next(a for a in diagnosis.step_assessments if a.step_name == "extraction")
    assert extraction.score >= 4


def test_ambiguous_letter_is_misclassification(pipeline, analyzer, ambiguous_doc):
    trace, diagnosis = diagnose(pipeline, analyzer, ambiguous_doc)
    assert diagnosis.root_cause_step == "classification"
    assert diagnosis.category == FailureCategory.MISCLASSIFICATION


def test_confidential_doc_is_prompt_failure(pipeline, analyzer, confidential_doc):
    trace, diagnosis = diagnose(pipeline, analyzer, confidential_doc)
    assert diagnosis.root_cause_step == "summarization"
    assert diagnosis.category == FailureCategory.PROMPT_FAILURE


def test_entity_overflow_is_context_loss(pipeline, analyzer, context_loss_doc):
    trace, diagnosis = diagnose(pipeline, analyzer, context_loss_doc)
    assert diagnosis.root_cause_step == "summarization"
    assert diagnosis.category == FailureCategory.CONTEXT_LOSS


def test_clean_doc_yields_honest_unknown(pipeline, analyzer, clean_contract):
    trace, diagnosis = diagnose(pipeline, analyzer, clean_contract)
    assert diagnosis.root_cause_step == "none"
    assert diagnosis.category == FailureCategory.UNKNOWN


def test_exception_short_circuits_to_step_exception(analyzer, clean_contract):
    from forensics.pipeline.runner import DocumentPipeline

    class ExplodingLLM:
        model = "boom"

        def complete(self, task, prompt):
            raise RuntimeError("provider unavailable")

    trace = DocumentPipeline(llm=ExplodingLLM()).run(clean_contract)
    diagnosis = analyzer.analyze(trace)
    assert diagnosis.category == FailureCategory.STEP_EXCEPTION
    assert diagnosis.root_cause_step == "extraction"


@pytest.mark.parametrize("field", ["explanation", "evidence", "step_assessments"])
def test_diagnosis_is_fully_populated(pipeline, analyzer, hallucination_doc, field):
    _, diagnosis = diagnose(pipeline, analyzer, hallucination_doc)
    assert getattr(diagnosis, field)
    assert diagnosis.analysis_ms >= 0
