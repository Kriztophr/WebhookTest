"""Trace and eval persistence.

Dual storage, deliberately:

- Full traces are single JSON files (``data/traces/<trace_id>.json``) — human
  readable, diffable, git-friendly, trivially attachable to a bug report.
- Metadata is indexed in SQLite (``data/forensics.db``) — queryable for the
  API, the UI list views, and the analytics dashboard without loading every
  trace off disk.

The eval dataset is an append-only JSONL file plus an index table, so the
"growing regression suite" is a plain artifact you can commit or ship around.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from forensics.config import Settings, get_settings
from forensics.models import Diagnosis, EvalCase, RegressionRun, Trace

_SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    filename TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    min_confidence INTEGER,
    total_latency_ms REAL NOT NULL DEFAULT 0,
    flagged INTEGER NOT NULL DEFAULT 0,
    root_cause_step TEXT,
    failure_category TEXT,
    analysis_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_traces_status ON traces(status);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces(created_at);

CREATE TABLE IF NOT EXISTS eval_cases (
    case_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    trace_id TEXT NOT NULL,
    failing_step TEXT NOT NULL,
    category TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS regression_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    resolved INTEGER NOT NULL,
    still_failing INTEGER NOT NULL
);
"""


class TraceStore:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.traces_dir.mkdir(parents=True, exist_ok=True)
        self.settings.evals_dir.mkdir(parents=True, exist_ok=True)
        (self.settings.evals_dir / "regressions").mkdir(exist_ok=True)
        with self._db() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.settings.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- traces ---------------------------------------------------------------

    def _trace_path(self, trace_id: str) -> Path:
        return self.settings.traces_dir / f"{trace_id}.json"

    def save_trace(self, trace: Trace) -> None:
        self._trace_path(trace.trace_id).write_text(
            trace.model_dump_json(indent=2), encoding="utf-8"
        )
        diag = trace.diagnosis
        with self._db() as conn:
            conn.execute(
                """
                INSERT INTO traces (trace_id, document_id, filename, created_at, status,
                                    min_confidence, total_latency_ms, flagged,
                                    root_cause_step, failure_category, analysis_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    status=excluded.status,
                    min_confidence=excluded.min_confidence,
                    total_latency_ms=excluded.total_latency_ms,
                    flagged=excluded.flagged,
                    root_cause_step=excluded.root_cause_step,
                    failure_category=excluded.failure_category,
                    analysis_ms=excluded.analysis_ms
                """,
                (
                    trace.trace_id,
                    trace.document_id,
                    trace.document_filename,
                    trace.created_at.isoformat(),
                    trace.status.value,
                    trace.min_confidence,
                    trace.total_latency_ms,
                    int(trace.flagged),
                    diag.root_cause_step if diag else None,
                    diag.category.value if diag else None,
                    diag.analysis_ms if diag else None,
                ),
            )

    def get_trace(self, trace_id: str) -> Trace | None:
        path = self._trace_path(trace_id)
        if not path.exists():
            return None
        return Trace.model_validate_json(path.read_text(encoding="utf-8"))

    def list_traces(
        self,
        status: str | None = None,
        flagged: bool | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM traces"
        clauses, params = [], []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if flagged is not None:
            clauses.append("flagged = ?")
            params.append(int(flagged))
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._db() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def set_diagnosis(self, trace_id: str, diagnosis: Diagnosis, flagged: bool = True) -> Trace:
        trace = self.get_trace(trace_id)
        if trace is None:
            raise KeyError(f"trace {trace_id} not found")
        trace.flagged = flagged
        trace.diagnosis = diagnosis
        if flagged:
            from forensics.models import TraceStatus

            trace.status = TraceStatus.FAILURE
        self.save_trace(trace)
        return trace

    # -- eval dataset -----------------------------------------------------------

    @property
    def eval_dataset_path(self) -> Path:
        return self.settings.evals_dir / "dataset.jsonl"

    def save_eval_case(self, case: EvalCase) -> None:
        with self.eval_dataset_path.open("a", encoding="utf-8") as f:
            f.write(case.model_dump_json() + "\n")
        with self._db() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO eval_cases VALUES (?, ?, ?, ?, ?)",
                (
                    case.case_id,
                    case.created_at.isoformat(),
                    case.trace_id,
                    case.failing_step,
                    case.category.value,
                ),
            )

    def list_eval_cases(self) -> list[EvalCase]:
        if not self.eval_dataset_path.exists():
            return []
        cases = []
        for line in self.eval_dataset_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases.append(EvalCase.model_validate_json(line))
        return cases

    # -- regression runs --------------------------------------------------------

    def save_regression_run(self, run: RegressionRun) -> None:
        path = self.settings.evals_dir / "regressions" / f"{run.run_id}.json"
        path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
        with self._db() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO regression_runs VALUES (?, ?, ?, ?, ?)",
                (
                    run.run_id,
                    run.created_at.isoformat(),
                    run.total_cases,
                    run.resolved,
                    run.still_failing,
                ),
            )

    def list_regression_runs(self) -> list[dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT * FROM regression_runs ORDER BY created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    # -- analytics ----------------------------------------------------------------

    def analytics_summary(self) -> dict[str, Any]:
        with self._db() as conn:
            total = conn.execute("SELECT COUNT(*) c FROM traces").fetchone()["c"]
            by_status = {
                r["status"]: r["c"]
                for r in conn.execute(
                    "SELECT status, COUNT(*) c FROM traces GROUP BY status"
                ).fetchall()
            }
            by_category = {
                r["failure_category"]: r["c"]
                for r in conn.execute(
                    "SELECT failure_category, COUNT(*) c FROM traces "
                    "WHERE failure_category IS NOT NULL GROUP BY failure_category"
                ).fetchall()
            }
            by_step = {
                r["root_cause_step"]: r["c"]
                for r in conn.execute(
                    "SELECT root_cause_step, COUNT(*) c FROM traces "
                    "WHERE root_cause_step IS NOT NULL GROUP BY root_cause_step"
                ).fetchall()
            }
            per_day = [
                dict(r)
                for r in conn.execute(
                    "SELECT substr(created_at, 1, 10) day, COUNT(*) total, "
                    "SUM(CASE WHEN status='failure' THEN 1 ELSE 0 END) failures "
                    "FROM traces GROUP BY day ORDER BY day"
                ).fetchall()
            ]
            avg_analysis = conn.execute(
                "SELECT AVG(analysis_ms) v FROM traces WHERE analysis_ms IS NOT NULL"
            ).fetchone()["v"]
            eval_count = conn.execute("SELECT COUNT(*) c FROM eval_cases").fetchone()["c"]
            regression_trend = [
                dict(r)
                for r in conn.execute(
                    "SELECT created_at, total_cases, resolved, still_failing "
                    "FROM regression_runs ORDER BY created_at ASC"
                ).fetchall()
            ]
        flagged = by_status.get("failure", 0)
        return {
            "total_traces": total,
            "by_status": by_status,
            "failure_rate": (flagged / total) if total else 0.0,
            "failures_by_category": by_category,
            "failures_by_root_step": by_step,
            "traces_per_day": per_day,
            "avg_time_to_root_cause_ms": avg_analysis,
            "eval_cases": eval_count,
            "regression_trend": regression_trend,
        }
