"""Test fixtures: everything runs in demo mode against a throwaway data dir."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.config import Settings, get_settings


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    """Isolated settings: stub LLM, temp vector store, temp run log."""
    tmp: Path = tmp_path_factory.mktemp("research")
    return Settings(
        demo_mode=True,
        openai_api_key=None,
        search_provider="none",
        vector_backend="memory",
        memory_store_path=tmp / "vector_store.json",
        documents_dir=tmp / "documents",
        runs_dir=tmp / "runs",
        max_subtasks=3,
    )


@pytest.fixture(scope="session")
def api_env(tmp_path_factory: pytest.TempPathFactory):
    """Point the FastAPI app's own settings at a temp dir before it starts."""
    tmp: Path = tmp_path_factory.mktemp("api")
    overrides = {
        "DEMO_MODE": "true",
        "OPENAI_API_KEY": "",
        "SEARCH_PROVIDER": "none",
        "VECTOR_BACKEND": "memory",
        "MEMORY_STORE_PATH": str(tmp / "vector_store.json"),
        "DOCUMENTS_DIR": str(tmp / "documents"),
        "RUNS_DIR": str(tmp / "runs"),
    }
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    get_settings.cache_clear()
    yield tmp
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    get_settings.cache_clear()
