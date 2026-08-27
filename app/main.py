"""FastAPI entrypoint.

    POST /research        run the multi-agent graph on a topic
    POST /documents       add a document to the RAG corpus
    GET  /documents       what is currently indexed
    GET  /runs            run history (the future dashboard's data source)
    GET  /runs/{run_id}   one run with its full trace
    GET  /healthz         resolved runtime configuration
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.schemas import (
    IngestRequest,
    IngestResponse,
    ResearchRequest,
    ResearchResponse,
)
from app.service import ResearchOrchestrator
from app.tracing import configure_logging, registry

logger = logging.getLogger("research_agent")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the orchestrator once, at startup."""
    settings = get_settings()
    configure_logging(settings.log_level)
    app.state.orchestrator = ResearchOrchestrator(settings)
    if settings.use_demo_llm:
        logger.warning(
            "DEMO MODE: no OPENAI_API_KEY set, using stub LLM + stub embeddings. "
            "Set OPENAI_API_KEY in .env for real output."
        )
    yield


app = FastAPI(
    title="AI Research Agent",
    version="0.1.0",
    description="Multi-agent research system: supervisor, search, RAG and writer agents on LangGraph.",
    lifespan=lifespan,
)

# Open CORS so a local dashboard can call this directly. Lock down before deploying.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_orchestrator(request: Request) -> ResearchOrchestrator:
    return request.app.state.orchestrator


@app.get("/healthz")
def healthz(orchestrator: ResearchOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    """Liveness plus the configuration actually in effect."""
    return {"status": "ok", **orchestrator.describe()}


@app.post("/research", response_model=ResearchResponse)
def research(
    payload: ResearchRequest,
    orchestrator: ResearchOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    """Run the full supervisor -> workers -> writer loop on a topic.

    Synchronous on purpose: a run takes tens of seconds, and having the report
    come back in the response keeps the first version easy to test with curl.
    Move to a background task + polling on /runs/{run_id} when you add the UI.
    """
    try:
        result = orchestrator.run(payload.topic, payload.max_subtasks)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
    if not payload.include_trace:
        result.pop("trace", None)
    return result


@app.post("/documents", response_model=IngestResponse)
def ingest_document(
    payload: IngestRequest,
    orchestrator: ResearchOrchestrator = Depends(get_orchestrator),
) -> dict[str, Any]:
    """Chunk, embed and index one document for the RAG agent."""
    try:
        return orchestrator.index.ingest_text(payload.name, payload.content)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.get("/documents")
def list_documents(orchestrator: ResearchOrchestrator = Depends(get_orchestrator)) -> dict[str, Any]:
    """What the RAG agent can currently see."""
    return orchestrator.index.stats()


@app.get("/runs")
def list_runs(limit: int = 50) -> dict[str, Any]:
    """Run history: id, topic, status, timing. Feeds the run-history dashboard."""
    return {"runs": [record.to_dict(include_events=False) for record in registry.list(limit)]}


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    """One run with every traced agent step."""
    record = registry.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"unknown run_id: {run_id}")
    return record.to_dict()
