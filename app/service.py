"""Wires everything together: settings -> LLM -> tools -> graph -> traced run."""

from __future__ import annotations

import logging
from typing import Any

from app.agents import AgentDeps
from app.config import Settings, get_settings
from app.graph.builder import build_graph
from app.llm import build_llm
from app.tools.retrieval import DocumentIndex
from app.tools.web_search import WebSearchTool
from app.tracing import RunTracer, registry

logger = logging.getLogger("research_agent")


class ResearchOrchestrator:
    """Owns the compiled graph and runs one research topic through it."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.llm = build_llm(self.settings)
        self.search_tool = WebSearchTool(self.settings)
        self.index = DocumentIndex(self.settings, self.llm)
        self.deps = AgentDeps(
            settings=self.settings,
            llm=self.llm,
            search_tool=self.search_tool,
            index=self.index,
        )
        self.graph = build_graph(self.deps)
        logger.info(
            "orchestrator ready: llm=%s search=%s vectors=%s",
            self.llm.model,
            self.search_tool.provider,
            self.settings.resolved_vector_backend,
        )

    def describe(self) -> dict[str, Any]:
        """Runtime configuration, for /healthz and the README's sanity check."""
        return {
            "llm_model": self.llm.model,
            "demo_mode": self.settings.use_demo_llm,
            "search_provider": self.search_tool.provider,
            "vector_backend": self.settings.resolved_vector_backend,
            "max_subtasks": self.settings.max_subtasks,
            "max_supervisor_steps": self.settings.max_supervisor_steps,
        }

    def run(self, topic: str, max_subtasks: int | None = None) -> dict[str, Any]:
        """Execute the graph for one topic and return the report + trace."""
        tracer = RunTracer(topic=topic, runs_dir=self.settings.runs_dir)
        registry.add(tracer.record)

        initial: dict[str, Any] = {
            "run_id": tracer.run_id,
            "topic": topic,
            "max_subtasks": max(1, min(max_subtasks, 8))
            if max_subtasks is not None
            else self.settings.max_subtasks,
            "plan": [],
            "findings": [],
            "errors": [],
            "step": 0,
            "next_agent": "",
            "report": None,
        }
        config = {
            "configurable": {"tracer": tracer},
            # Each sub-task costs 2 super-steps (worker + supervisor).
            "recursion_limit": self.settings.max_supervisor_steps * 2 + 10,
        }

        try:
            final_state = self.graph.invoke(initial, config=config)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            logger.exception("run %s failed", tracer.run_id)
            tracer.finish(error=message)
            raise

        report = final_state.get("report") or {}
        record = tracer.finish(report=report)
        return {
            "run_id": tracer.run_id,
            "topic": topic,
            "report": report,
            "plan": final_state.get("plan", []),
            "errors": final_state.get("errors", []),
            "duration_ms": record.duration_ms,
            "trace": [event.to_dict() for event in record.events],
        }
