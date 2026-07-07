"""Deterministic demo corpus: clean documents plus documents crafted to
trigger realistic pipeline failures.

Trap documents carry ``metadata["injected_failure"]`` so the demo runner can
simulate the human who notices a bad output and flags it. The pipeline and the
analyzer never look at that key — diagnosis is done blind.
"""

from __future__ import annotations

import random

from forensics.models import RawDocument

FIRST = ["John", "Mary", "Elena", "Tom", "Dana", "Priya", "Marcus", "Sofia", "Liam", "Grace"]
LAST = ["Carter", "Blake", "Rossi", "Harper", "Whitfield", "Patel", "Nguyen", "Okafor", "Silva", "Kim"]
ORGS = ["Acme Solutions LLC", "Orion Retail Ltd", "Vertex Dynamics Inc", "Northwind Trading Co", "Bluepeak Systems Corp"]
MONTH_DAYS = ["2024-03-15", "2024-05-01", "2024-06-30", "2024-08-12", "2024-11-20"]


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _clean_contract(rng: random.Random) -> str:
    a, b = _person(rng), _person(rng)
    d1, d2 = rng.sample(MONTH_DAYS, 2)
    amount = f"${rng.randrange(5, 90) * 1000:,}.00"
    return f"""SERVICE AGREEMENT

This agreement is entered into between {a} and {b}, effective {d1}.
The parties hereby agree to the obligations described herein for the term of
twelve months, terminating on {d2}. Total consideration shall be {amount},
payable per the schedule in Exhibit A. This agreement and the obligations of
the parties are subject to the governing law of the State of Delaware.
"""


def _clean_invoice(rng: random.Random) -> str:
    org = rng.choice(ORGS)
    amount = f"${rng.randrange(1, 20) * 500 + 250:,}.00"
    due = rng.choice(MONTH_DAYS)
    return f"""INVOICE

Invoice Number: INV-{rng.randrange(1000, 9999)}
Bill To: {org}
Amount Due: {amount}
Payment due by {due}. Please remit payment to the account listed below.
Late invoice balances accrue interest at 1.5% per month.
"""


def _clean_report(rng: random.Random) -> str:
    revenue = f"${rng.randrange(10, 60) / 10:.1f}"
    d = rng.choice(MONTH_DAYS)
    return f"""QUARTERLY REPORT

This report presents the findings of our quarter-end analysis dated {d}.
Results: revenue reached {revenue} million, ahead of plan. Key metrics show
customer retention improving. The analysis identifies two risks to next
quarter results, detailed in the findings section of this report.
"""


def _clean_letter(rng: random.Random) -> str:
    to = rng.choice(LAST)
    signer = _person(rng)
    d = rng.choice(MONTH_DAYS)
    return f"""Dear Ms. {to},

Thank you for meeting with our team on {d}. I am writing to follow up on the
partnership discussion and confirm the next steps we agreed on. We will send
the revised proposal next week.

Sincerely,
{signer}
"""


# --- trap documents -----------------------------------------------------------


def _trap_hallucination(rng: random.Random) -> str:
    d = rng.choice(MONTH_DAYS)
    return f"""SERVICE AGREEMENT

This agreement is entered into by the undersigned parties, effective {d}.
The parties hereby agree to the obligations herein. Total consideration shall
be $12,000.00 for the term of this agreement, subject to governing law of the
State of New York. Signature blocks follow on the final page.
"""


def _trap_mixed_currency(rng: random.Random) -> str:
    return f"""INVOICE

Invoice Number: INV-{rng.randrange(1000, 9999)}
Bill To: {rng.choice(ORGS)}
Amount Due: $5,000.00 for consulting services plus €3,200.00 for on-site
support delivered by our Berlin office. Payment due by {rng.choice(MONTH_DAYS)}.
Please remit payment in the original currency of each line item.
"""


def _trap_ambiguous(rng: random.Random) -> str:
    signer = _person(rng)
    return f"""Dear Mr. Chen,

I am writing to you about invoice INV-{rng.randrange(1000, 9999)} which shows
an amount due of $1,200.00. Our records indicate the payment was already made
on {rng.choice(MONTH_DAYS)}. Could your team review the invoice and confirm?

Sincerely,
{signer}
"""


def _trap_confidential(rng: random.Random) -> str:
    return f"""CONFIDENTIAL QUARTERLY REPORT

This report presents the findings of the quarter-end analysis dated
{rng.choice(MONTH_DAYS)}. Results: revenue reached $4.2 million. The analysis
and metrics in this report are restricted to the executive team.
"""


def _trap_context_loss(rng: random.Random) -> str:
    a, b = _person(rng), _person(rng)
    return f"""SERVICE AGREEMENT

This master agreement is entered into between {a} and {b}. The parties hereby
agree to milestone obligations: kickoff on 2024-03-15, design review on
2024-05-01, beta delivery on 2024-06-30, and final acceptance on 2024-11-20.
Payment schedule: $10,000.00 at kickoff, $15,000.00 at design review,
$25,000.00 at beta, and $50,000.00 at acceptance, per the governing law of
the State of Delaware.
"""


def _trap_no_dates(rng: random.Random) -> str:
    a, b = _person(rng), _person(rng)
    return f"""SERVICE AGREEMENT

This agreement is entered into between {a} and {b}, effective as of the date
first written above. The parties hereby agree to the obligations herein for
consideration of $8,500.00, subject to the governing law of the State of
Delaware. The term shall be defined in a forthcoming amendment.
"""


_TRAPS = [
    ("extraction_hallucination", _trap_hallucination),
    ("extraction_hallucination", _trap_hallucination),
    ("propagation_error", _trap_mixed_currency),
    ("propagation_error", _trap_mixed_currency),
    ("misclassification", _trap_ambiguous),
    ("misclassification", _trap_ambiguous),
    ("prompt_failure", _trap_confidential),
    ("prompt_failure", _trap_confidential),
    ("context_loss", _trap_context_loss),
    ("degraded_no_dates", _trap_no_dates),
]

_CLEAN = [
    ("contract", _clean_contract),
    ("invoice", _clean_invoice),
    ("report", _clean_report),
    ("correspondence", _clean_letter),
]


def generate_documents(count: int = 50, seed: int = 7) -> list[RawDocument]:
    """Deterministic corpus of ``count`` documents, ~20% of them traps."""
    rng = random.Random(seed)
    docs: list[RawDocument] = []
    n_traps = min(len(_TRAPS), max(1, count // 5))
    for i, (failure, builder) in enumerate(_TRAPS[:n_traps]):
        docs.append(
            RawDocument(
                filename=f"trap_{i:02d}_{failure}.txt",
                content=builder(rng),
                metadata={"injected_failure": failure},
            )
        )
    i = 0
    while len(docs) < count:
        kind, builder = _CLEAN[i % len(_CLEAN)]
        docs.append(RawDocument(filename=f"doc_{i:03d}_{kind}.txt", content=builder(rng)))
        i += 1
    rng.shuffle(docs)
    return docs[:count]
