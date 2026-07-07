"""Span capture for pipeline steps.

Instrumenting a new step is one line: decorate it with ``@traced_step("name")``.
The decorator opens a span, serializes the typed input/output, records every
LLM round-trip made inside the step (prompt, raw response, tokens, latency),
captures the step's self-reported confidence, and times the whole thing.
Exceptions are recorded on the span and re-raised so the runner can mark the
trace as failed.
"""

from __future__ import annotations

import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from time import perf_counter
from typing import Any, Callable, Iterator

from pydantic import BaseModel

from forensics.llm.client import LLMClient, LLMResponse
from forensics.models import LLMCall, Span, SpanStatus, Trace, TraceStatus, utcnow
from forensics.tracing.otel import otel_span


def _serialize(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, (list, tuple)):
        return [_serialize(v) for v in value]
    if isinstance(value, dict):
        return {k: _serialize(v) for k, v in value.items()}
    return value


class SpanHandle:
    """Mutable view of an in-flight span, handed to the running step."""

    def __init__(self, span: Span) -> None:
        self.span = span

    def set_input(self, value: Any) -> None:
        self.span.input_payload = _serialize(value)

    def set_output(self, value: Any) -> None:
        self.span.output_payload = _serialize(value)

    def set_confidence(self, value: int | None) -> None:
        if value is not None:
            self.span.confidence = max(1, min(5, int(value)))

    def record_llm_call(self, task: str, prompt: str, response: LLMResponse) -> None:
        self.span.llm_calls.append(
            LLMCall(
                model=response.model,
                task=task,
                prompt=prompt,
                raw_response=response.text,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=response.latency_ms,
            )
        )


class RecordingLLM:
    """LLM client proxy that mirrors every call onto the current span."""

    def __init__(self, inner: LLMClient, handle: SpanHandle) -> None:
        self._inner = inner
        self._handle = handle
        self.model = inner.model

    def complete(self, task: str, prompt: str) -> LLMResponse:
        response = self._inner.complete(task, prompt)
        self._handle.record_llm_call(task, prompt, response)
        return response


@dataclass
class StepContext:
    """Everything a step needs at runtime: an LLM that records itself, and
    direct access to the span for confidence reporting."""

    llm: RecordingLLM
    span: SpanHandle


class TraceRecorder:
    """Accumulates spans for one pipeline execution and finalizes the Trace."""

    def __init__(self, trace: Trace) -> None:
        self.trace = trace
        self._step_index = 0

    @contextmanager
    def span(self, step_name: str) -> Iterator[SpanHandle]:
        span = Span(
            trace_id=self.trace.trace_id,
            step_name=step_name,
            step_index=self._step_index,
            started_at=utcnow(),
        )
        self._step_index += 1
        handle = SpanHandle(span)
        t0 = perf_counter()
        with otel_span(step_name, self.trace.trace_id):
            try:
                yield handle
            except Exception:
                span.status = SpanStatus.ERROR
                span.error = traceback.format_exc(limit=8)
                raise
            finally:
                span.ended_at = utcnow()
                span.latency_ms = (perf_counter() - t0) * 1000
                self.trace.spans.append(span)

    def finalize(self, final_output: Any, failed: bool = False) -> Trace:
        self.trace.final_output = _serialize(final_output)
        if failed or any(s.status == SpanStatus.ERROR for s in self.trace.spans):
            self.trace.status = TraceStatus.FAILURE
        elif (self.trace.min_confidence or 5) <= 2:
            self.trace.status = TraceStatus.DEGRADED
        else:
            self.trace.status = TraceStatus.SUCCESS
        return self.trace


def traced_step(step_name: str) -> Callable:
    """Decorator that turns ``fn(self, ctx: StepContext, payload)`` into a fully
    instrumented pipeline step. The wrapped signature is
    ``fn(self, recorder: TraceRecorder, payload)``.
    """

    def decorator(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(self: Any, recorder: TraceRecorder, payload: Any) -> Any:
            with recorder.span(step_name) as handle:
                handle.set_input(payload)
                ctx = StepContext(llm=RecordingLLM(self.llm, handle), span=handle)
                output = fn(self, ctx, payload)
                handle.set_output(output)
                return output

        wrapper.__step_name__ = step_name  # type: ignore[attr-defined]
        return wrapper

    return decorator
