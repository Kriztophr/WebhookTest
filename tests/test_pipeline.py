"""Pipeline behavior: typed steps, full-trace capture, defensive parsing."""

from forensics.models import DocumentType, TraceStatus


def test_clean_contract_runs_all_four_steps(pipeline, clean_contract):
    trace = pipeline.run(clean_contract)
    assert [s.step_name for s in trace.spans] == [
        "intake",
        "extraction",
        "classification",
        "summarization",
    ]
    assert trace.status == TraceStatus.SUCCESS
    assert trace.final_output["document_type"] == DocumentType.CONTRACT.value
    assert trace.final_output["summary"]


def test_every_llm_step_captures_prompt_and_raw_response(pipeline, clean_contract):
    trace = pipeline.run(clean_contract)
    for span in trace.spans:
        assert span.input_payload is not None
        assert span.output_payload is not None
        assert span.latency_ms >= 0
        assert span.confidence is not None
        if span.step_name != "intake":
            assert span.llm_calls, f"{span.step_name} recorded no LLM calls"
            call = span.llm_calls[0]
            assert call.prompt and call.raw_response
            assert call.input_tokens > 0


def test_extraction_entities_are_grounded_for_clean_doc(pipeline, clean_contract):
    trace = pipeline.run(clean_contract)
    extraction = trace.span_by_step("extraction")
    for entity in extraction.output_payload["entities"]:
        if entity["entity_type"] in {"person", "organization", "date"}:
            assert entity["value"].lower() in clean_contract.content.lower()


def test_step_exception_yields_failure_trace_with_error_span(clean_contract):
    from forensics.pipeline.runner import DocumentPipeline

    class ExplodingLLM:
        model = "boom"

        def complete(self, task, prompt):
            raise RuntimeError("provider unavailable")

    trace = DocumentPipeline(llm=ExplodingLLM()).run(clean_contract)
    assert trace.status == TraceStatus.FAILURE
    errored = [s for s in trace.spans if s.status.value == "error"]
    assert len(errored) == 1
    assert errored[0].step_name == "extraction"
    assert "provider unavailable" in errored[0].error


def test_prompt_violation_degrades_instead_of_crashing(pipeline, confidential_doc):
    trace = pipeline.run(confidential_doc)
    assert trace.status == TraceStatus.DEGRADED
    summary = trace.span_by_step("summarization")
    assert summary.confidence == 1
    # The raw (non-JSON) model response must be preserved for the judge.
    assert summary.llm_calls[-1].raw_response.startswith("I want to be transparent")
