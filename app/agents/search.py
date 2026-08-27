"""Search agent.

Given one sub-task, it runs an OpenAI tool-calling loop with the web_search
tool: the model decides the queries, reads the snippets, and may search again
before writing its findings. Every URL it saw is attached as a source.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import RunnableConfig

from app.agents.base import AgentDeps, get_tracer
from app.graph.state import Finding, ResearchState, current_task

SYSTEM_PROMPT = """You are a research analyst with a web search tool.

Work the assigned sub-task only -- do not answer the broader topic.
Search with focused keyword queries; search again if the first results are thin.
Then write 150-300 words of findings: concrete facts, figures, dates and named
entities, each attributed inline as [1], [2] matching the result numbers you saw.
If the evidence is weak or contradictory, say so explicitly. Never invent a source."""


class SearchAgent:
    """Gathers external information for one sub-task."""

    name = "search"

    def __init__(self, deps: AgentDeps) -> None:
        self._deps = deps

    def __call__(self, state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        tracer = get_tracer(config)
        task = current_task(state)
        if task is None:
            return {"errors": ["search agent invoked without a current sub-task"]}

        sources: list[dict[str, str]] = []

        def execute(tool_name: str, arguments: dict[str, Any]) -> str:
            """Run the web_search tool and remember what it returned."""
            if tool_name != self._deps.search_tool.name:
                return f"Unknown tool: {tool_name}"
            query = str(arguments.get("query", "")).strip() or task["description"]
            results = self._deps.search_tool(query)
            tracer.event(
                self.name,
                "search_results",
                f"{len(results)} results for {query!r}",
                data={"query": query, "urls": [r.url for r in results]},
            )
            for result in results:
                if result.url and all(result.url != s["url"] for s in sources):
                    sources.append({"title": result.title, "url": result.url})
            if not results:
                return f"No results for {query!r}."
            return "\n\n".join(
                f"[{i}] {r.title}\nURL: {r.url}\n{r.snippet}" for i, r in enumerate(results, 1)
            )

        with tracer.span(self.name, "run", task["description"]) as span:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Topic: {state['topic']}\n"
                        f"Sub-task: {task['description']}\n\n"
                        "Search, then report your findings."
                    ),
                },
            ]
            try:
                content = self._deps.llm.run_tools(
                    messages,
                    [self._deps.search_tool.openai_schema()],
                    execute,
                    tracer=tracer,
                    agent=self.name,
                    max_iterations=self._deps.settings.max_tool_iterations,
                )
                errors: list[str] = []
            except Exception as exc:
                content = f"Search failed: {type(exc).__name__}: {exc}"
                errors = [f"[{self.name}/{task['id']}] {content}"]
                tracer.event(self.name, "error", content)

            span["provider"] = self._deps.search_tool.provider
            span["sources"] = len(sources)
            span["message"] = f"{len(content)} chars, {len(sources)} sources"

        finding: Finding = {
            "task_id": task["id"],
            "agent": self.name,
            "description": task["description"],
            "content": content,
            "sources": sources,
        }
        return {"findings": [finding], "errors": errors}
