"""Shared plumbing for the agents."""

from __future__ import annotations

from dataclasses import dataclass

from langgraph.types import RunnableConfig

from app.config import Settings
from app.llm import LLM
from app.tools.retrieval import DocumentIndex
from app.tools.web_search import WebSearchTool
from app.tracing import RunTracer


@dataclass
class AgentDeps:
    """Everything the agents need, injected once when the graph is built."""

    settings: Settings
    llm: LLM
    search_tool: WebSearchTool
    index: DocumentIndex


def get_tracer(config: RunnableConfig | None) -> RunTracer:
    """Pull the per-run tracer out of the LangGraph config.

    LangGraph only injects ``config`` when the parameter is annotated as
    ``RunnableConfig`` -- annotating it ``dict`` silently passes None.
    """
    tracer = (config or {}).get("configurable", {}).get("tracer")
    if tracer is None:
        raise RuntimeError("no tracer in graph config; invoke via ResearchOrchestrator")
    return tracer
