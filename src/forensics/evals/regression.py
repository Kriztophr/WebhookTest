"""Regression tracking: re-run the accumulated eval dataset against the
current pipeline and record which known failures are fixed vs. still failing.

A case counts as *resolved* when the previously-failing step now judges clean
(score above the suspect threshold) on a fresh run of the same document. Runs
are persisted, so the analytics view can chart "known issues resolved" over
time as the pipeline's prompts/models evolve.
"""

from __future__ import annotations

import logging

from forensics.analysis.analyzer import SUSPECT_THRESHOLD, BackwardAnalyzer
from forensics.models import EvalCaseResult, RawDocument, RegressionRun
from forensics.pipeline.runner import DocumentPipeline
from forensics.storage.store import TraceStore

logger = logging.getLogger(__name__)


def run_regression(
    store: TraceStore,
    pipeline: DocumentPipeline | None = None,
    analyzer: BackwardAnalyzer | None = None,
) -> RegressionRun:
    pipeline = pipeline or DocumentPipeline()
    analyzer = analyzer or BackwardAnalyzer()
    cases = store.list_eval_cases()
    results: list[EvalCaseResult] = []

    for case in cases:
        doc = RawDocument(
            document_id=case.document_id,
            filename=f"eval_{case.case_id}.txt",
            content=case.document_content,
            metadata={"eval_case": case.case_id},
        )
        trace = pipeline.run(doc)
        source_span = trace.span_by_step(case.failing_step)
        if source_span is None:
            results.append(
                EvalCaseResult(
                    case_id=case.case_id,
                    failing_step=case.failing_step,
                    category=case.category,
                    resolved=False,
                    score=1,
                    detail="pipeline no longer produced this step",
                )
            )
            continue
        assessment = analyzer._judge_span(source_span, trace, case.document_content)
        resolved = assessment.score > SUSPECT_THRESHOLD
        results.append(
            EvalCaseResult(
                case_id=case.case_id,
                failing_step=case.failing_step,
                category=case.category,
                resolved=resolved,
                score=assessment.score,
                detail="; ".join(assessment.issues) or assessment.reasoning,
            )
        )
        logger.info("eval case %s: %s", case.case_id, "resolved" if resolved else "still failing")

    run = RegressionRun(
        total_cases=len(results),
        resolved=sum(1 for r in results if r.resolved),
        still_failing=sum(1 for r in results if not r.resolved),
        results=results,
    )
    store.save_regression_run(run)
    return run
