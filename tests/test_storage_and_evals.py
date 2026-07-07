"""Trace persistence roundtrip, eval minting, regression tracking, analytics."""

from forensics.evals.dataset import create_eval_case
from forensics.evals.regression import run_regression
from forensics.models import FailureCategory, Trace


def test_trace_roundtrip_json_and_sqlite(store, pipeline, clean_contract):
    trace = pipeline.run(clean_contract)
    store.save_trace(trace)

    loaded = store.get_trace(trace.trace_id)
    assert isinstance(loaded, Trace)
    assert loaded.trace_id == trace.trace_id
    assert len(loaded.spans) == 4
    assert loaded.spans[1].llm_calls[0].prompt == trace.spans[1].llm_calls[0].prompt

    rows = store.list_traces()
    assert len(rows) == 1
    assert rows[0]["status"] == "success"


def test_flag_confirm_mints_eval_case(store, pipeline, analyzer, hallucination_doc):
    trace = pipeline.run(hallucination_doc)
    store.save_trace(trace)

    diagnosis = analyzer.analyze(trace)
    trace = store.set_diagnosis(trace.trace_id, diagnosis, flagged=True)
    assert store.list_traces(flagged=True)[0]["failure_category"] == "extraction_hallucination"

    diagnosis.confirmed = True
    case = create_eval_case(trace, diagnosis, corrected_output={"entities": []}, notes="n")
    store.save_eval_case(case)

    cases = store.list_eval_cases()
    assert len(cases) == 1
    assert cases[0].failing_step == "extraction"
    assert cases[0].category == FailureCategory.EXTRACTION_HALLUCINATION
    assert cases[0].document_content == hallucination_doc.content
    assert store.eval_dataset_path.exists()


def test_regression_tracks_known_failures(store, pipeline, analyzer, hallucination_doc):
    trace = pipeline.run(hallucination_doc)
    store.save_trace(trace)
    diagnosis = analyzer.analyze(trace)
    trace = store.set_diagnosis(trace.trace_id, diagnosis, flagged=True)
    store.save_eval_case(create_eval_case(trace, diagnosis))

    # Unchanged pipeline: the known failure must still fail.
    run = run_regression(store, pipeline, analyzer)
    assert run.total_cases == 1
    assert run.still_failing == 1

    # "Fixed" pipeline (grounding filter on extraction): case must resolve.
    class GroundedPipeline(type(pipeline)):
        def run(self, document):
            t = super().run(document)
            extraction = t.span_by_step("extraction")
            src = document.content.lower()
            extraction.output_payload["entities"] = [
                e for e in extraction.output_payload["entities"]
                if e["value"].lower() in src
            ]
            return t

    run2 = run_regression(store, GroundedPipeline(), analyzer)
    assert run2.resolved == 1
    trend = store.list_regression_runs()
    assert [r["resolved"] for r in trend] == [0, 1]


def test_analytics_summary_shapes(store, pipeline, analyzer, hallucination_doc, clean_contract):
    for doc in (hallucination_doc, clean_contract):
        trace = pipeline.run(doc)
        store.save_trace(trace)
    # flag the hallucination trace only
    for row in store.list_traces():
        t = store.get_trace(row["trace_id"])
        if t.document_filename == "hallucination.txt":
            store.set_diagnosis(t.trace_id, analyzer.analyze(t), flagged=True)

    summary = store.analytics_summary()
    assert summary["total_traces"] == 2
    assert summary["by_status"]["failure"] == 1
    assert 0 < summary["failure_rate"] < 1
    assert summary["failures_by_category"] == {"extraction_hallucination": 1}
    assert summary["failures_by_root_step"] == {"extraction": 1}
    assert summary["avg_time_to_root_cause_ms"] is not None
    assert summary["traces_per_day"]
