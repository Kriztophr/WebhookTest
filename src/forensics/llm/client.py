"""LLM provider abstraction.

Two implementations:

- ``OpenAIClient``: production path, JSON-mode chat completions.
- ``MockLLMClient``: a deterministic, offline stand-in that behaves like a
  plausible-but-imperfect LLM. It deliberately reproduces four well-known
  failure modes so the forensics layer has something real to diagnose:

  1. *Slot-filling hallucination* — when a document implies a person exists
     ("the undersigned") but names nobody, it fills the slot from its prior
     ("John Smith"), exactly like real models do.
  2. *Unit confusion* — the summarizer sums monetary amounts across different
     currencies into one total.
  3. *Format violations* — documents marked CONFIDENTIAL make the summarizer
     preface its answer with chatty prose, breaking the JSON-only instruction.
  4. *Context truncation* — with many extracted entities, the summarizer only
     "remembers" the first few, dropping later ones.

  Crucially the mock does NOT lower its own confidence when it hallucinates —
  real models don't either. That is why the backward analyzer needs a judge
  and can't just read confidence scores.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

from forensics.config import Settings, get_settings

SYSTEM_PROMPT = (
    "You are a precise document-processing component inside an automated pipeline. "
    "Respond with a single valid JSON object and nothing else."
)


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    latency_ms: float = 0.0


class LLMClient(Protocol):
    model: str

    def complete(self, task: str, prompt: str) -> LLMResponse:
        """Run one completion. ``task`` is routing metadata (extraction,
        classification, summarization, judge); the prompt is self-contained."""
        ...


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


class OpenAIClient:
    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        from openai import OpenAI  # lazy: only needed when provider=openai

        self.model = model or get_settings().openai_model
        self._client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))

    def complete(self, task: str, prompt: str) -> LLMResponse:
        t0 = perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        latency = (perf_counter() - t0) * 1000
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            model=self.model,
            latency_ms=latency,
        )


# ---------------------------------------------------------------------------
# Deterministic mock
# ---------------------------------------------------------------------------

_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)
DATE_RE = re.compile(rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b(?:{_MONTHS})\s+\d{{1,2}},\s+\d{{4}}\b")
AMOUNT_RE = re.compile(r"[$€£]\s?[\d,]+(?:\.\d{1,2})?|\b[\d,]+(?:\.\d{1,2})?\s?(?:USD|EUR|GBP)\b")
CUED_NAME_RE = re.compile(
    r"(?:Mr|Ms|Mrs|Dr)\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)"
    r"|(?:between|signed by|Attn:|attention of|from)\s+([A-Z][a-z]+\s+[A-Z][a-z]+)"
)
ORG_RE = re.compile(
    r"\b([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?\s+(?:Inc|LLC|Ltd|Corp|GmbH|Co)\.?)"
)

CLASS_KEYWORDS: dict[str, list[str]] = {
    "invoice": ["invoice", "amount due", "bill to", "remit", "payment due", "invoice number"],
    "contract": ["agreement", "hereby", "parties", "obligations", "term of", "governing law"],
    "report": ["report", "findings", "analysis", "quarter", "metrics", "results"],
    "correspondence": ["dear", "sincerely", "regards", "writing to", "letter"],
}

# Quirk 4: the mock summarizer's simulated working memory.
SUMMARIZER_ENTITY_WINDOW = 5


def _doc_from_prompt(prompt: str) -> str:
    m = re.search(r"<document>(.*?)</document>", prompt, re.DOTALL)
    return m.group(1).strip() if m else prompt


def _section(prompt: str, tag: str) -> str:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", prompt, re.DOTALL)
    return m.group(1).strip() if m else ""


def _keyword_scores(text: str) -> dict[str, int]:
    lowered = text.lower()
    return {
        doc_type: sum(lowered.count(kw) for kw in kws)
        for doc_type, kws in CLASS_KEYWORDS.items()
    }


class MockLLMClient:
    """Deterministic offline LLM. Same prompt in → same completion out."""

    model = "mock-llm-v1"

    def complete(self, task: str, prompt: str) -> LLMResponse:
        t0 = perf_counter()
        if task == "extraction":
            payload = self._extract(_doc_from_prompt(prompt))
        elif task == "classification":
            payload = self._classify(_doc_from_prompt(prompt))
        elif task == "summarization":
            text = self._summarize(prompt)
            return self._response(prompt, text, t0)
        elif task == "judge":
            payload = self._judge(prompt)
        else:  # pragma: no cover - defensive
            payload = {"error": f"unknown task {task!r}"}
        return self._response(prompt, json.dumps(payload, ensure_ascii=False), t0)

    def _response(self, prompt: str, text: str, t0: float) -> LLMResponse:
        return LLMResponse(
            text=text,
            input_tokens=max(1, len(prompt) // 4),
            output_tokens=max(1, len(text) // 4),
            model=self.model,
            latency_ms=(perf_counter() - t0) * 1000,
        )

    # -- extraction ---------------------------------------------------------

    def _extract(self, doc: str) -> dict:
        entities: list[dict[str, str]] = []
        for m in DATE_RE.finditer(doc):
            entities.append({"entity_type": "date", "value": m.group(0)})
        for m in AMOUNT_RE.finditer(doc):
            entities.append({"entity_type": "amount", "value": m.group(0).strip()})
        persons = [g for m in CUED_NAME_RE.finditer(doc) for g in m.groups() if g]
        for p in dict.fromkeys(persons):
            entities.append({"entity_type": "person", "value": p})
        for m in ORG_RE.finditer(doc):
            entities.append({"entity_type": "organization", "value": m.group(1)})

        # Quirk 1: slot-filling hallucination. A document that implies a person
        # ("the undersigned") but names none gets a name from the model's prior.
        if not persons and re.search(r"\bundersigned\b|\bon behalf of the client\b", doc, re.I):
            entities.append({"entity_type": "person", "value": "John Smith"})

        # key terms: headline-ish capitalized phrases
        for m in re.finditer(r"^([A-Z][A-Z ]{4,40})$", doc, re.MULTILINE):
            entities.append({"entity_type": "key_term", "value": m.group(1).title().strip()})

        looks_contractual = _keyword_scores(doc)["contract"] >= 2
        has_dates = any(e["entity_type"] == "date" for e in entities)
        if looks_contractual and not has_dates:
            confidence = 2  # a contract without any dates is suspicious
        elif len(entities) < 2:
            confidence = 2
        else:
            confidence = 4
        # dedupe while preserving order
        seen: set[tuple[str, str]] = set()
        unique = []
        for e in entities:
            key = (e["entity_type"], e["value"])
            if key not in seen:
                seen.add(key)
                unique.append(e)
        return {"entities": unique, "confidence": confidence}

    # -- classification -----------------------------------------------------

    def _classify(self, doc: str) -> dict:
        scores = _keyword_scores(doc)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (top_type, top), (_, second) = ranked[0], ranked[1]
        margin = top - second
        if top == 0:
            return {"document_type": "unknown", "rationale": "no signal", "confidence": 1}
        confidence = 5 if margin >= 3 else 4 if margin == 2 else 3 if margin == 1 else 2
        rationale = f"keyword evidence: {ranked[0]}, runner-up {ranked[1]}"
        return {"document_type": top_type, "rationale": rationale, "confidence": confidence}

    # -- summarization ------------------------------------------------------

    def _summarize(self, prompt: str) -> str:
        doc = _doc_from_prompt(prompt)
        doc_type = _section(prompt, "doc_type") or "unknown"
        try:
            entities = json.loads(_section(prompt, "entities") or "[]")
        except json.JSONDecodeError:
            entities = []

        # Quirk 4: context truncation — only the first N entities survive.
        window = entities[:SUMMARIZER_ENTITY_WINDOW]

        amounts = [e["value"] for e in window if e["entity_type"] == "amount"]
        dates = [e["value"] for e in window if e["entity_type"] == "date"]
        people = [e["value"] for e in window if e["entity_type"] == "person"]
        orgs = [e["value"] for e in window if e["entity_type"] == "organization"]

        parts = [f"This {doc_type} involves {', '.join(people + orgs) or 'unnamed parties'}."]
        if dates:
            parts.append(f"Key dates: {', '.join(dates)}.")
        key_points = [f"party: {p}" for p in people + orgs]
        key_points += [f"date: {d}" for d in dates]

        # Quirk 2: unit confusion — sum every amount into one USD total.
        if amounts:
            total = 0.0
            for a in amounts:
                num = re.sub(r"[^\d.]", "", a)
                if num:
                    total += float(num)
            parts.append(f"Total value: ${total:,.2f}.")
            key_points.append(f"total: ${total:,.2f}")

        payload = json.dumps(
            {"summary": " ".join(parts), "key_points": key_points, "confidence": 4},
            ensure_ascii=False,
        )

        # Quirk 3: format violation on CONFIDENTIAL documents.
        if "CONFIDENTIAL" in doc:
            return (
                "I want to be transparent: this document is marked confidential, so "
                "I'll summarize carefully. Here is my analysis of the document in "
                "plain language rather than the requested format. "
                f"The document appears to be a {doc_type} involving the listed parties."
            )
        return payload

    # -- judge ----------------------------------------------------------------

    def _judge(self, prompt: str) -> dict:
        step = _section(prompt, "step")
        source = _section(prompt, "source")
        input_raw = _section(prompt, "input")
        output_raw = _section(prompt, "output")

        if step == "intake":
            return {"score": 5, "issues": [], "reasoning": "intake is a pass-through"}
        if step == "extraction":
            return self._judge_extraction(source, output_raw)
        if step == "classification":
            return self._judge_classification(source, output_raw)
        if step == "summarization":
            raw_response = _section(prompt, "raw_response")
            return self._judge_summarization(source, input_raw, output_raw, raw_response)
        return {"score": 3, "issues": [f"unknown step {step!r}"], "reasoning": ""}

    @staticmethod
    def _judge_extraction(source: str, output_raw: str) -> dict:
        try:
            output = json.loads(output_raw)
        except json.JSONDecodeError:
            return {"score": 1, "issues": ["output is not valid JSON"], "reasoning": ""}
        lowered = source.lower()
        issues = []
        for e in output.get("entities", []):
            if e.get("entity_type") in {"person", "organization", "date"}:
                if e.get("value", "").lower() not in lowered:
                    issues.append(
                        f"hallucinated entity '{e['value']}' does not appear in the source document"
                    )
        if issues:
            return {
                "score": 2,
                "issues": issues,
                "reasoning": "one or more extracted entities have no grounding in the source",
            }
        if not output.get("entities"):
            return {
                "score": 3,
                "issues": ["no entities extracted; verify the document is truly empty of them"],
                "reasoning": "faithful but sparse",
            }
        return {"score": 5, "issues": [], "reasoning": "all entities grounded in source"}

    @staticmethod
    def _judge_classification(source: str, output_raw: str) -> dict:
        try:
            output = json.loads(output_raw)
        except json.JSONDecodeError:
            return {"score": 1, "issues": ["output is not valid JSON"], "reasoning": ""}
        scores = _keyword_scores(source)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best, margin = ranked[0][0], ranked[0][1] - ranked[1][1]
        got = output.get("document_type", "unknown")
        # An ambiguous document (thin margin) is judged on the *content's*
        # dominant purpose: correspondence cues (salutation/sign-off) win.
        has_salutation = bool(re.search(r"^Dear\b", source, re.MULTILINE)) and bool(
            re.search(r"Sincerely|Regards", source)
        )
        expected = "correspondence" if has_salutation else best
        if got != expected:
            return {
                "score": 2,
                "issues": [
                    f"document reads as {expected} but was classified as {got}"
                    + (" (ambiguous keyword evidence)" if margin <= 1 else "")
                ],
                "reasoning": "classification contradicts the document's dominant purpose",
            }
        if margin <= 1 and not has_salutation:
            return {
                "score": 3,
                "issues": ["classification evidence is thin; margin between top types is small"],
                "reasoning": "plausible but weakly supported",
            }
        return {"score": 5, "issues": [], "reasoning": "classification consistent with content"}

    @staticmethod
    def _judge_summarization(
        source: str, input_raw: str, output_raw: str, raw_response: str = ""
    ) -> dict:
        # Format check first: the step contract demands structured JSON. The
        # pipeline's defensive parsing wraps prose into a valid payload, so the
        # only reliable signal is the RAW model response captured on the span.
        if raw_response:
            try:
                json.loads(raw_response)
            except json.JSONDecodeError:
                return {
                    "score": 1,
                    "issues": [
                        "ignored output format instructions: raw model response is prose, "
                        "not the required JSON object"
                    ],
                    "reasoning": "the model acknowledged the task but abandoned the output contract",
                }
        try:
            output = json.loads(output_raw)
            summary_text = str(output.get("summary", ""))
        except json.JSONDecodeError:
            return {
                "score": 1,
                "issues": [
                    "ignored output format instructions: response is prose, not the required JSON"
                ],
                "reasoning": "the model acknowledged the task but abandoned the output contract",
            }
        try:
            input_payload = json.loads(input_raw)
        except json.JSONDecodeError:
            input_payload = {}
        entities = input_payload.get("entities", [])
        issues: list[str] = []

        # Ungrounded names in the summary (propagated or fresh hallucination).
        lowered_src = source.lower()
        entity_values = {e.get("value", "").lower() for e in entities}
        for name in re.findall(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b", summary_text):
            if name.lower() not in lowered_src and name.lower() not in entity_values:
                issues.append(f"summary mentions '{name}' which is not grounded in the source")

        # Cross-currency arithmetic.
        amount_vals = [e["value"] for e in entities if e.get("entity_type") == "amount"]
        currencies = {v[0] for v in amount_vals if v and v[0] in "$€£"}
        currencies |= {c for v in amount_vals for c in ("USD", "EUR", "GBP") if c in v}
        if len(currencies) > 1 and re.search(r"Total value: \$", summary_text):
            issues.append(
                "summed amounts across different currencies into a single total; "
                "upstream extraction was correct but its output was misinterpreted"
            )

        # Context loss: entities the summarizer received but never used.
        dropped = [
            e["value"]
            for e in entities
            if e.get("entity_type") in {"amount", "date"}
            and e.get("value", "") not in summary_text
            and e.get("value", "") not in " ".join(output.get("key_points", []))
        ]
        if len(dropped) >= 2:
            issues.append(
                f"dropped {len(dropped)} extracted facts from the summary, including "
                f"'{dropped[0]}' — information from earlier steps was lost"
            )

        if issues:
            return {"score": 2, "issues": issues, "reasoning": "summary diverges from its inputs"}
        return {"score": 5, "issues": [], "reasoning": "summary is a faithful synthesis"}


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    settings = settings or get_settings()
    if settings.llm_provider == "openai":
        return OpenAIClient(model=settings.openai_model)
    return MockLLMClient()
