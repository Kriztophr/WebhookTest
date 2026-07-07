"""Environment-driven configuration.

Everything is overridable via environment variables so the same image runs in
dev (mock LLM, local sqlite) and prod (OpenAI, mounted volume) without code
changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    llm_provider: str = field(
        default_factory=lambda: os.getenv("FORENSICS_LLM_PROVIDER", "mock").lower()
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("FORENSICS_OPENAI_MODEL", "gpt-4o-mini")
    )
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("FORENSICS_DATA_DIR", "./data"))
    )
    otel_enabled: bool = field(
        default_factory=lambda: os.getenv("FORENSICS_OTEL_ENABLED", "0") == "1"
    )
    api_url: str = field(
        default_factory=lambda: os.getenv("FORENSICS_API_URL", "http://localhost:8000")
    )

    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def evals_dir(self) -> Path:
        return self.data_dir / "evals"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "forensics.db"


def get_settings() -> Settings:
    """Build settings from the current environment (cheap; no caching on purpose
    so tests can point FORENSICS_DATA_DIR at a tmp dir per test)."""
    return Settings()
