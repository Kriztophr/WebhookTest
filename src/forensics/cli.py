"""Command-line interface.

    forensics demo         # run the demo corpus through the pipeline & diagnose
    forensics api          # start the REST API
    forensics ui           # start the Streamlit trace explorer
    forensics regression   # re-run the eval dataset against the pipeline
    forensics analytics    # print the failure-analytics summary
"""

from __future__ import annotations

import argparse
import json
import logging
import sys


def cmd_demo(args: argparse.Namespace) -> int:
    from forensics.analysis.analyzer import BackwardAnalyzer
    from forensics.demo.documents import generate_documents
    from forensics.evals.dataset import create_eval_case
    from forensics.evals.regression import run_regression
    from forensics.pipeline.runner import DocumentPipeline
    from forensics.storage.store import TraceStore

    store = TraceStore()
    pipeline = DocumentPipeline()
    analyzer = BackwardAnalyzer()

    docs = generate_documents(count=args.count, seed=args.seed)
    print(f"Processing {len(docs)} documents through the 4-step pipeline…")
    flagged = 0
    for doc in docs:
        trace = pipeline.run(doc)
        store.save_trace(trace)
        # Simulate the human who notices a bad output: trap documents and
        # degraded/failed traces get flagged. Diagnosis itself is blind.
        should_flag = "injected_failure" in doc.metadata or trace.status.value != "success"
        if should_flag:
            diagnosis = analyzer.analyze(trace)
            trace = store.set_diagnosis(trace.trace_id, diagnosis, flagged=True)
            flagged += 1
            print(
                f"  🔴 {doc.filename}: root cause = {diagnosis.root_cause_step} "
                f"[{diagnosis.category.value}] ({diagnosis.analysis_ms:.0f} ms)"
            )
            if args.confirm:
                diagnosis.confirmed = True
                store.set_diagnosis(trace.trace_id, diagnosis, flagged=True)
                store.save_eval_case(create_eval_case(trace, diagnosis, notes="demo auto-confirm"))
        else:
            print(f"  🟢 {doc.filename}: {trace.status.value}")

    print(f"\nDone: {len(docs)} traces, {flagged} flagged and diagnosed.")
    if args.confirm:
        run = run_regression(store, pipeline, analyzer)
        print(
            f"Eval dataset: {run.total_cases} cases · regression run: "
            f"{run.resolved} resolved, {run.still_failing} still failing."
        )
    print("Explore them with:  forensics ui   (or forensics api)")
    return 0


def cmd_api(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("forensics.api.app:app", host=args.host, port=args.port, log_level="info")
    return 0


def cmd_ui(args: argparse.Namespace) -> int:
    import subprocess
    from pathlib import Path

    app_path = Path(__file__).parent / "ui" / "app.py"
    return subprocess.call(
        [sys.executable, "-m", "streamlit", "run", str(app_path), "--server.port", str(args.port)]
    )


def cmd_regression(args: argparse.Namespace) -> int:  # noqa: ARG001
    from forensics.evals.regression import run_regression
    from forensics.storage.store import TraceStore

    run = run_regression(TraceStore())
    print(json.dumps(run.model_dump(mode="json"), indent=2))
    return 0


def cmd_analytics(args: argparse.Namespace) -> int:  # noqa: ARG001
    from forensics.storage.store import TraceStore

    print(json.dumps(TraceStore().analytics_summary(), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(prog="forensics", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="process the demo corpus and diagnose failures")
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--confirm", action="store_true", help="auto-confirm diagnoses and mint eval cases")
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("api", help="start the REST API")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_api)

    p = sub.add_parser("ui", help="start the Streamlit trace explorer")
    p.add_argument("--port", type=int, default=8501)
    p.set_defaults(fn=cmd_ui)

    p = sub.add_parser("regression", help="re-run the eval dataset")
    p.set_defaults(fn=cmd_regression)

    p = sub.add_parser("analytics", help="print the analytics summary")
    p.set_defaults(fn=cmd_analytics)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
