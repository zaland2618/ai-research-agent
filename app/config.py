"""Application settings, loaded from environment variables / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration. Every field can be overridden via the environment."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- LLM -----------------------------------------------------------------
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    llm_temperature: float = 0.2
    llm_timeout_seconds: float = 60.0

    # --- Web search ----------------------------------------------------------
    # tavily: 1000 free credits/month, no card. serpapi: 100 free searches/month.
    search_provider: Literal["tavily", "serpapi", "none"] = "tavily"
    tavily_api_key: str | None = None
    serpapi_api_key: str | None = None
    search_max_results: int = 5

    # --- Vector store (RAG) --------------------------------------------------
    # auto -> pgvector when database_url is set, otherwise the local JSON store.
    vector_backend: Literal["auto", "pgvector", "memory"] = "auto"
    database_url: str | None = None
    memory_store_path: Path = PROJECT_ROOT / "data" / "vector_store.json"
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    rag_top_k: int = 5

    # --- Orchestration -------------------------------------------------------
    max_subtasks: int = 4
    max_supervisor_steps: int = 12
    max_tool_iterations: int = 3

    # --- Tracing / API -------------------------------------------------------
    runs_dir: Path = PROJECT_ROOT / "data" / "runs"
    log_level: str = "INFO"
    # Runs the whole graph with deterministic stub LLM + search, so the system
    # is verifiable end-to-end without any API keys. Never enable in production.
    demo_mode: bool = False

    @property
    def use_demo_llm(self) -> bool:
        return self.demo_mode or not self.openai_api_key

    @property
    def resolved_vector_backend(self) -> Literal["pgvector", "memory"]:
        if self.vector_backend == "auto":
            return "pgvector" if self.database_url else "memory"
        return self.vector_backend


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton."""
    return Settings()
