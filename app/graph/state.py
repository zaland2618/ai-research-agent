"""Shared graph state.

Every node receives this dict and returns a partial update. ``findings`` and
``errors`` use an ``operator.add`` reducer so worker agents append
concurrently-safely; everything else is last-write-wins and is owned by the
supervisor.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

AgentName = Literal["search", "rag", "writer"]


class SubTask(TypedDict):
    """One unit of work the supervisor delegates."""

    id: str
    description: str
    agent: AgentName
    rationale: str
    status: Literal["pending", "done"]


class Finding(TypedDict):
    """What a worker agent brings back."""

    task_id: str
    agent: str
    description: str
    content: str
    sources: list[dict[str, str]]


class ResearchState(TypedDict, total=False):
    """The graph's state channels."""

    run_id: str
    topic: str
    max_subtasks: int
    plan: list[SubTask]
    current_task_id: str | None
    next_agent: str
    findings: Annotated[list[Finding], operator.add]
    errors: Annotated[list[str], operator.add]
    step: int
    report: dict[str, Any] | None


def current_task(state: ResearchState) -> SubTask | None:
    """The sub-task the supervisor most recently delegated."""
    task_id = state.get("current_task_id")
    for task in state.get("plan", []):
        if task["id"] == task_id:
            return task
    return None
