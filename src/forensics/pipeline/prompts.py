"""Prompt builders for pipeline steps.

Prompts wrap structured sections in XML-ish tags (<document>, <entities>,
<doc_type>). Real models handle these well and the tags make prompts
machine-parseable, which the judge and any prompt-diffing tooling rely on.
"""

from __future__ import annotations

import json

from forensics.models import DocumentType, Entity


def extraction_prompt(document_text: str) -> str:
    return f"""Extract structured entities from the document below.

Return a JSON object: {{"entities": [{{"entity_type": "...", "value": "..."}}], "confidence": 1-5}}
Allowed entity_type values: person, organization, date, amount, key_term.
Only extract values that literally appear in the document. Rate your own
confidence from 1 (guessing) to 5 (certain).

<document>
{document_text}
</document>"""


def classification_prompt(document_text: str, entities: list[Entity]) -> str:
    entity_json = json.dumps([e.model_dump() for e in entities], ensure_ascii=False)
    types = ", ".join(t.value for t in DocumentType if t != DocumentType.UNKNOWN)
    return f"""Classify the document below as one of: {types}.

Return a JSON object: {{"document_type": "...", "rationale": "...", "confidence": 1-5}}

Previously extracted entities (for context):
<entities>
{entity_json}
</entities>

<document>
{document_text}
</document>"""


def summarization_prompt(
    document_text: str, doc_type: DocumentType, entities: list[Entity]
) -> str:
    entity_json = json.dumps([e.model_dump() for e in entities], ensure_ascii=False)
    return f"""Write a structured summary of the document below, tailored to its type.

Return ONLY a JSON object: {{"summary": "...", "key_points": ["..."], "confidence": 1-5}}
Ground every fact in the document and the extracted entities. Do not add
information that is not present. Do not combine amounts in different currencies.

<doc_type>
{doc_type.value}
</doc_type>

<entities>
{entity_json}
</entities>

<document>
{document_text}
</document>"""
