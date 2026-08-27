"""Writer agent.

Terminal node: turns the collected findings into one structured report via a
constrained JSON schema, so the API response shape is guaranteed. Sources are
assembled deterministically from what the workers actually saw, never written
by the model -- that keeps citations honest.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import RunnableConfig

from app.agents.base import AgentDeps, get_tracer
from app.graph.state import ResearchState

SYSTEM_PROMPT = """You are a research writer. Compile the team's findings into \
one coherent report.

Rules:
- Use only the findings given; add no new facts.
- Write for a reader who has not seen the sub-tasks: merge overlapping material,
  drop repetition, and resolve contradictions explicitly ("sources disagree on X").
- Keep the inline [n] / [document#chunkN] markers where they support a claim.
- The executive summary is 3-5 sentences and must stand alone.
- If the findings are thin, say so in the summary rather than padding."""

REPORT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "executive_summary": {"type": "string"},
        "sections": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "heading": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["heading", "content"],
                "additionalProperties": False,
            },
        },
        "key_findings": {"type": "array", "items": {"type": "string"}},
        "open_questions": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["title", "executive_summary", "sections", "key_findings", "open_questions"],
    "additionalProperties": False,
}


class WriterAgent:
    """Compiles findings into the final structured report."""

    name = "writer"

    def __init__(self, deps: AgentDeps) -> None:
        self._deps = deps

    def __call__(self, state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        tracer = get_tracer(config)
        findings = state.get("findings", [])
        topic = state["topic"]

        with tracer.span(self.name, "compile", f"{len(findings)} findings") as span:
            blocks = "\n\n".join(
                f"### Finding {i} ({f['agent']})\n"
                f"Sub-task: {f['description']}\n{f['content']}"
                for i, f in enumerate(findings, 1)
            ) or "(no findings were collected)"

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Topic: {topic}\n\nFindings:\n\n{blocks}\n\nWrite the report.",
                },
            ]
            try:
                report = self._deps.llm.structured(messages, REPORT_SCHEMA, "research_report")
                errors: list[str] = []
            except Exception as exc:
                message = f"Report generation failed: {type(exc).__name__}: {exc}"
                tracer.event(self.name, "error", message)
                report = {
                    "title": f"Research Report: {topic}",
                    "executive_summary": message,
                    "sections": [
                        {"heading": f["description"], "content": f["content"]} for f in findings
                    ],
                    "key_findings": [],
                    "open_questions": [],
                }
                errors = [f"[{self.name}] {message}"]

            report["topic"] = topic
            report["sources"] = self._collect_sources(findings)
            report["agent_findings"] = [
                {
                    "task_id": f["task_id"],
                    "agent": f["agent"],
                    "description": f["description"],
                    "source_count": len(f["sources"]),
                }
                for f in findings
            ]
            span["sections"] = len(report.get("sections", []))
            span["sources"] = len(report["sources"])
            span["message"] = report.get("title", "")

        return {"report": report, "next_agent": "done", "errors": errors}

    @staticmethod
    def _collect_sources(findings: list[dict[str, Any]]) -> list[dict[str, str]]:
        """De-duplicate every source the workers actually retrieved."""
        seen: dict[str, dict[str, str]] = {}
        for finding in findings:
            for source in finding.get("sources", []):
                seen.setdefault(source["url"], source)
        return list(seen.values())
