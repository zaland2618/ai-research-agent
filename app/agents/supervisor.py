"""Supervisor agent.

Owns the plan. On its first turn it decomposes the topic into sub-tasks and
assigns each to a worker; on every later turn it marks finished sub-tasks,
picks the next pending one, and routes to that worker -- or to the writer when
the plan is exhausted (or the step budget runs out).

Worker agents never talk to each other; control always returns here.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import RunnableConfig

from app.agents.base import AgentDeps, get_tracer
from app.graph.state import ResearchState, SubTask

SYSTEM_PROMPT = """You are the supervisor of a research team. You break a \
research topic into a small number of concrete, non-overlapping sub-tasks and \
assign each to exactly one specialist:

- "search": has a web search tool. Use for current events, public data, \
market/industry facts, named products, anything that changes over time.
- "rag": can only retrieve from the user's private uploaded document corpus. \
Use for what internal documents say about the topic.

Rules:
- Produce at most {max_subtasks} sub-tasks, ordered so earlier ones inform later ones.
- Each description must be a self-contained instruction, not a bare keyword.
- Include exactly one "rag" sub-task when internal context could plausibly help.
- Never assign the writer; the report is compiled separately."""

# Strict JSON schema: OpenAI structured outputs require every property listed
# in `required` and additionalProperties: false at every level.
PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "subtasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "agent": {"type": "string", "enum": ["search", "rag"]},
                    "rationale": {"type": "string"},
                },
                "required": ["description", "agent", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["subtasks"],
    "additionalProperties": False,
}


class SupervisorAgent:
    """Plans, delegates, and decides when the research is done."""

    name = "supervisor"

    def __init__(self, deps: AgentDeps) -> None:
        self._deps = deps

    def __call__(self, state: ResearchState, config: RunnableConfig) -> dict[str, Any]:
        tracer = get_tracer(config)
        settings = self._deps.settings
        step = state.get("step", 0) + 1
        plan: list[SubTask] = [dict(task) for task in state.get("plan", [])]  # type: ignore[misc]

        if not plan:
            max_subtasks = state.get("max_subtasks") or settings.max_subtasks
            plan = self._plan(state["topic"], max_subtasks, tracer)

        # A sub-task is done once a finding carries its id.
        completed = {finding["task_id"] for finding in state.get("findings", [])}
        for task in plan:
            if task["id"] in completed:
                task["status"] = "done"

        pending = [task for task in plan if task["status"] == "pending"]
        budget_left = step < settings.max_supervisor_steps

        if pending and budget_left:
            task = pending[0]
            tracer.event(
                self.name,
                "delegate",
                f"-> {task['agent']}: {task['description']}",
                data={
                    "task_id": task["id"],
                    "agent": task["agent"],
                    "remaining": len(pending),
                    "step": step,
                },
            )
            return {
                "plan": plan,
                "step": step,
                "current_task_id": task["id"],
                "next_agent": task["agent"],
            }

        reason = "all sub-tasks complete" if not pending else "step budget exhausted"
        tracer.event(
            self.name,
            "delegate",
            f"-> writer ({reason})",
            data={"findings": len(state.get("findings", [])), "step": step},
        )
        return {"plan": plan, "step": step, "current_task_id": None, "next_agent": "writer"}

    # -- planning ----------------------------------------------------------
    def _plan(self, topic: str, max_subtasks: int, tracer) -> list[SubTask]:
        with tracer.span(self.name, "plan", f"decomposing {topic!r}") as span:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT.format(max_subtasks=max_subtasks)},
                {"role": "user", "content": f"Topic: {topic}\n\nProduce the sub-task plan."},
            ]
            try:
                raw = self._deps.llm.structured(messages, PLAN_SCHEMA, "research_plan")
                subtasks = raw.get("subtasks", [])[:max_subtasks]
            except Exception as exc:
                tracer.event(self.name, "plan_error", f"{type(exc).__name__}: {exc}")
                subtasks = []

            if not subtasks:  # never leave the graph without work to do
                subtasks = [
                    {
                        "description": f"Research the current state of: {topic}",
                        "agent": "search",
                        "rationale": "fallback plan",
                    }
                ]

            plan: list[SubTask] = [
                {
                    "id": f"t{index}",
                    "description": str(item["description"]),
                    "agent": "rag" if item.get("agent") == "rag" else "search",
                    "rationale": str(item.get("rationale", "")),
                    "status": "pending",
                }
                for index, item in enumerate(subtasks, start=1)
            ]
            span["subtasks"] = [{"id": t["id"], "agent": t["agent"], "description": t["description"]} for t in plan]
            span["message"] = f"{len(plan)} sub-tasks"
        return plan


def route_from_supervisor(state: ResearchState) -> str:
    """Conditional edge: which node runs next."""
    return state.get("next_agent", "writer")
