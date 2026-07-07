"""Optional OpenTelemetry bridge.

When FORENSICS_OTEL_ENABLED=1 and the ``opentelemetry`` packages are installed
(the ``[otel]`` extra), every pipeline span is mirrored to the configured OTel
tracer, so traces flow to any OTLP backend (Jaeger, Tempo, Honeycomb, ...)
alongside the local JSON/SQLite record. When disabled or not installed this is
a zero-cost no-op — the core system has no hard OTel dependency.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from forensics.config import get_settings

_TRACER = None
_CHECKED = False


def _tracer():
    global _TRACER, _CHECKED
    if _CHECKED:
        return _TRACER
    _CHECKED = True
    if not get_settings().otel_enabled:
        return None
    try:
        from opentelemetry import trace as otel_trace

        _TRACER = otel_trace.get_tracer("failure-forensics")
    except ImportError:  # extra not installed; stay silent and local-only
        _TRACER = None
    return _TRACER


@contextmanager
def otel_span(step_name: str, trace_id: str) -> Iterator[None]:
    tracer = _tracer()
    if tracer is None:
        yield
        return
    with tracer.start_as_current_span(f"pipeline.{step_name}") as span:
        span.set_attribute("forensics.trace_id", trace_id)
        span.set_attribute("forensics.step", step_name)
        yield
