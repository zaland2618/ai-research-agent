"""RAG agent.

Retrieves from the private document corpus (pgvector when DATABASE_URL is set,
a local JSON store otherwise) and grounds an answer in the retrieved chunks.
Unlike the search agent it does not get a tool-calling loop -- retrieval is a
single deterministic step, which keeps the citation trail exact.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import RunnableConfig

from app.agents.base import AgentDeps, get_tracer
from app.graph.state import Finding, ResearchState, current_task

SYSTEM_PROMPT = """You answer strictly from the document excerpts provided.

Cite the excerpt you used inline as [document#chunkN], matching the labels given.
If the excerpts do not cover the sub-task, say exactly what is missing instead of
guessing. Never use outside knowledge -- the search agent handles that."""

MIN_SCORE = 0.05


class RagAgent:
    """Answers one sub-task from the uploaded document store."""

    name = "rag"

    def __init__(self, deps: AgentDeps) -> None:
        self._deps = deps

    def __call__(self, state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        tracer = get_tracer(config)
        task = current_task(state)
        if task is None:
            return {"errors": ["rag agent invoked without a current sub-task"]}

        query = f"{state['topic']} -- {task['description']}"
        errors: list[str] = []

        with tracer.span(self.name, "run", task["description"]) as span:
            try:
                chunks = [c for c in self._deps.index.search(query) if c.score > MIN_SCORE]
            except Exception as exc:
                message = f"Retrieval failed: {type(exc).__name__}: {exc}"
                tracer.event(self.name, "error", message)
                span["message"] = message
                finding: Finding = {
                    "task_id": task["id"],
                    "agent": self.name,
                    "description": task["description"],
                    "content": message,
                    "sources": [],
                }
                return {"findings": [finding], "errors": [f"[{self.name}/{task['id']}] {message}"]}

            tracer.event(
                self.name,
                "retrieved",
                f"{len(chunks)} chunks",
                data={
                    "query": query,
                    "chunks": [
                        {"citation": c.citation(), "score": round(c.score, 4)} for c in chunks
                    ],
                },
            )

            if not chunks:
                content = (
                    "No relevant excerpts found in the document store. "
                    "Ingest documents via POST /documents or scripts/ingest.py "
                    "for this agent to contribute."
                )
                sources: list[dict[str, str]] = []
            else:
                context = "\n\n".join(
                    f"[{c.citation()}] (similarity {c.score:.3f})\n{c.content}" for c in chunks
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Topic: {state['topic']}\n"
                            f"Sub-task: {task['description']}\n\n"
                            f"Excerpts:\n{context}\n\n"
                            "Report what these documents say about the sub-task."
                        ),
                    },
                ]
                try:
                    content = self._deps.llm.complete(messages)
                except Exception as exc:
                    content = f"Synthesis failed: {type(exc).__name__}: {exc}"
                    errors = [f"[{self.name}/{task['id']}] {content}"]
                    tracer.event(self.name, "error", content)
                sources = [
                    {"title": c.citation(), "url": f"document://{c.document_name}"} for c in chunks
                ]

            span["chunks"] = len(chunks)
            span["backend"] = self._deps.settings.resolved_vector_backend
            span["message"] = f"{len(chunks)} chunks used"

        finding = {
            "task_id": task["id"],
            "agent": self.name,
            "description": task["description"],
            "content": content,
            "sources": sources,
        }
        return {"findings": [finding], "errors": errors}
