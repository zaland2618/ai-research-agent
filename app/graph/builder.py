"""LangGraph wiring for the supervisor pattern.

    START -> supervisor -+-> search -+-> supervisor (loop)
                         +-> rag ----+
                         +-> writer ---> END

The supervisor is the only node with a conditional edge; workers always hand
control back to it, which is what makes this a supervisor architecture rather
than a fixed pipeline.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agents import (
    AgentDeps,
    RagAgent,
    SearchAgent,
    SupervisorAgent,
    WriterAgent,
    route_from_supervisor,
)
from app.graph.state import ResearchState


def build_graph(deps: AgentDeps):
    """Compile the multi-agent graph with its dependencies injected."""
    graph = StateGraph(ResearchState)

    graph.add_node("supervisor", SupervisorAgent(deps))
    graph.add_node("search", SearchAgent(deps))
    graph.add_node("rag", RagAgent(deps))
    graph.add_node("writer", WriterAgent(deps))

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {"search": "search", "rag": "rag", "writer": "writer"},
    )
    graph.add_edge("search", "supervisor")
    graph.add_edge("rag", "supervisor")
    graph.add_edge("writer", END)

    return graph.compile()
