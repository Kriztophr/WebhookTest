import random

import pytest

from forensics.analysis.analyzer import BackwardAnalyzer
from forensics.config import Settings
from forensics.demo import documents as demo_docs
from forensics.models import RawDocument
from forensics.pipeline.runner import DocumentPipeline
from forensics.storage.store import TraceStore


@pytest.fixture()
def settings(tmp_path, monkeypatch) -> Settings:
    monkeypatch.setenv("FORENSICS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("FORENSICS_LLM_PROVIDER", "mock")
    return Settings()


@pytest.fixture()
def store(settings) -> TraceStore:
    return TraceStore(settings)


@pytest.fixture()
def pipeline() -> DocumentPipeline:
    return DocumentPipeline()


@pytest.fixture()
def analyzer() -> BackwardAnalyzer:
    return BackwardAnalyzer()


def make_doc(builder, filename: str = "test.txt", seed: int = 1) -> RawDocument:
    rng = random.Random(seed)
    return RawDocument(filename=filename, content=builder(rng))


@pytest.fixture()
def clean_contract() -> RawDocument:
    return make_doc(demo_docs._clean_contract, "contract.txt")


@pytest.fixture()
def hallucination_doc() -> RawDocument:
    return make_doc(demo_docs._trap_hallucination, "hallucination.txt")


@pytest.fixture()
def mixed_currency_doc() -> RawDocument:
    return make_doc(demo_docs._trap_mixed_currency, "mixed_currency.txt")


@pytest.fixture()
def ambiguous_doc() -> RawDocument:
    return make_doc(demo_docs._trap_ambiguous, "ambiguous.txt")


@pytest.fixture()
def confidential_doc() -> RawDocument:
    return make_doc(demo_docs._trap_confidential, "confidential.txt")


@pytest.fixture()
def context_loss_doc() -> RawDocument:
    return make_doc(demo_docs._trap_context_loss, "context_loss.txt")
