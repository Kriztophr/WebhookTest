"""End-to-end REST workflow: ingest → flag → confirm → evals → analytics."""

import pytest
from fastapi.testclient import TestClient

from forensics.api.app import create_app


@pytest.fixture()
def client(settings):
    return TestClient(create_app(settings))


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_full_feedback_loop(client, hallucination_doc):
    # 1. ingest → pipeline runs, trace persisted
    resp = client.post(
        "/documents",
        json={"content": hallucination_doc.content, "filename": hallucination_doc.filename},
    )
    assert resp.status_code == 200
    trace_id = resp.json()["trace_id"]

    # 2. browse
    assert any(t["trace_id"] == trace_id for t in client.get("/traces").json())
    full = client.get(f"/traces/{trace_id}").json()
    assert len(full["spans"]) == 4

    # 3. human flags the bad output → automatic backward analysis
    diagnosis = client.post(f"/traces/{trace_id}/flag").json()
    assert diagnosis["root_cause_step"] == "extraction"
    assert diagnosis["category"] == "extraction_hallucination"
    assert diagnosis["evidence"]

    # 4. human confirms → eval case minted
    resp = client.post(
        f"/traces/{trace_id}/confirm",
        json={"confirmed": True, "notes": "verified by reviewer"},
    )
    assert resp.status_code == 200
    assert resp.json()["eval_case"]["failing_step"] == "extraction"
    assert len(client.get("/evals/cases").json()) == 1

    # 5. regression + analytics
    run = client.post("/evals/run").json()
    assert run["total_cases"] == 1
    assert client.get("/evals/regressions").json()
    summary = client.get("/analytics/summary").json()
    assert summary["eval_cases"] == 1
    assert summary["failures_by_category"] == {"extraction_hallucination": 1}


def test_confirm_with_override(client, ambiguous_doc):
    trace_id = client.post("/documents", json={"content": ambiguous_doc.content}).json()["trace_id"]
    client.post(f"/traces/{trace_id}/flag")
    resp = client.post(
        f"/traces/{trace_id}/confirm",
        json={"confirmed": True, "category_override": "context_loss"},
    )
    assert resp.json()["diagnosis"]["category"] == "context_loss"
    assert client.get("/evals/cases").json()[0]["category"] == "context_loss"


def test_flag_unknown_trace_404(client):
    assert client.post("/traces/nope/flag").status_code == 404


def test_confirm_before_flag_conflict(client, clean_contract):
    trace_id = client.post("/documents", json={"content": clean_contract.content}).json()["trace_id"]
    assert client.post(f"/traces/{trace_id}/confirm", json={"confirmed": True}).status_code == 409
