"""REST API: the human feedback loop.

Endpoints cover the full forensics workflow:

- ingest a document and run the pipeline
- browse traces / fetch a full trace
- flag a trace as bad → automatic backward root-cause analysis
- confirm or override the diagnosis → mint an eval case
- run/inspect regressions and the failure-analytics summary
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from forensics import __version__
from forensics.analysis.analyzer import BackwardAnalyzer
from forensics.config import Settings
from forensics.evals.dataset import create_eval_case
from forensics.evals.regression import run_regression
from forensics.models import FailureCategory, RawDocument
from forensics.pipeline.runner import DocumentPipeline
from forensics.storage.store import TraceStore

logger = logging.getLogger(__name__)


class IngestRequest(BaseModel):
    content: str
    filename: str = "untitled.txt"
    metadata: dict[str, str] = Field(default_factory=dict)


class ConfirmRequest(BaseModel):
    confirmed: bool = True
    category_override: FailureCategory | None = None
    root_cause_step_override: str | None = None
    corrected_output: Any = None
    notes: str = ""


def create_app(settings: Settings | None = None) -> FastAPI:
    app = FastAPI(
        title="Failure Forensics",
        version=__version__,
        description="Observability and root-cause analysis for multi-step AI pipelines.",
    )
    store = TraceStore(settings)
    pipeline = DocumentPipeline()
    analyzer = BackwardAnalyzer()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    # -- pipeline -------------------------------------------------------------

    @app.post("/documents")
    def ingest(req: IngestRequest) -> dict:
        doc = RawDocument(content=req.content, filename=req.filename, metadata=req.metadata)
        trace = pipeline.run(doc)
        store.save_trace(trace)
        return {
            "trace_id": trace.trace_id,
            "status": trace.status.value,
            "min_confidence": trace.min_confidence,
            "final_output": trace.final_output,
        }

    # -- traces ---------------------------------------------------------------

    @app.get("/traces")
    def list_traces(
        status: str | None = Query(default=None),
        flagged: bool | None = Query(default=None),
        limit: int = Query(default=100, le=1000),
    ) -> list[dict]:
        return store.list_traces(status=status, flagged=flagged, limit=limit)

    @app.get("/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict:
        trace = store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(404, f"trace {trace_id} not found")
        return trace.model_dump(mode="json")

    # -- flagging & diagnosis ---------------------------------------------------

    @app.post("/traces/{trace_id}/flag")
    def flag_trace(trace_id: str) -> dict:
        """Human marks the output as bad → run backward analysis, persist the
        diagnosis on the trace, return it for confirmation."""
        trace = store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(404, f"trace {trace_id} not found")
        diagnosis = analyzer.analyze(trace)
        store.set_diagnosis(trace_id, diagnosis, flagged=True)
        return diagnosis.model_dump(mode="json")

    @app.post("/traces/{trace_id}/confirm")
    def confirm_diagnosis(trace_id: str, req: ConfirmRequest) -> dict:
        trace = store.get_trace(trace_id)
        if trace is None:
            raise HTTPException(404, f"trace {trace_id} not found")
        if trace.diagnosis is None:
            raise HTTPException(409, "trace has no diagnosis; POST /flag first")

        diagnosis = trace.diagnosis
        diagnosis.confirmed = req.confirmed
        if req.category_override is not None:
            diagnosis.category = req.category_override
        if req.root_cause_step_override:
            diagnosis.root_cause_step = req.root_cause_step_override
        trace = store.set_diagnosis(trace_id, diagnosis, flagged=True)

        case = None
        if req.confirmed:
            case = create_eval_case(
                trace, diagnosis, corrected_output=req.corrected_output, notes=req.notes
            )
            store.save_eval_case(case)
            logger.info("minted eval case %s from trace %s", case.case_id, trace_id)
        return {
            "diagnosis": diagnosis.model_dump(mode="json"),
            "eval_case": case.model_dump(mode="json") if case else None,
        }

    # -- evals & analytics --------------------------------------------------------

    @app.get("/evals/cases")
    def eval_cases() -> list[dict]:
        return [c.model_dump(mode="json") for c in store.list_eval_cases()]

    @app.post("/evals/run")
    def regression() -> dict:
        run = run_regression(store, pipeline, analyzer)
        return run.model_dump(mode="json")

    @app.get("/evals/regressions")
    def regressions() -> list[dict]:
        return store.list_regression_runs()

    @app.get("/analytics/summary")
    def analytics() -> dict:
        return store.analytics_summary()

    return app


app = create_app()
