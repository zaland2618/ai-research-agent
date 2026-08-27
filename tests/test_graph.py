"""End-to-end graph behaviour, using the deterministic demo LLM."""

from app.service import ResearchOrchestrator


def test_run_produces_plan_findings_and_report(test_settings):
    orchestrator = ResearchOrchestrator(test_settings)
    orchestrator.index.ingest_text(
        "notes.md",
        "Supervisor topologies enforce a step budget and cut runaway agent loops.",
    )

    result = orchestrator.run("supervisor patterns for multi-agent systems")

    assert result["run_id"]
    assert result["errors"] == []

    # The supervisor planned, and every sub-task was worked.
    plan = result["plan"]
    assert 1 <= len(plan) <= test_settings.max_subtasks
    assert all(task["status"] == "done" for task in plan)
    assert {task["agent"] for task in plan} <= {"search", "rag"}

    report = result["report"]
    assert report["title"]
    assert report["executive_summary"]
    assert report["sections"]
    assert len(report["agent_findings"]) == len(plan)


def test_trace_records_every_agent(test_settings):
    orchestrator = ResearchOrchestrator(test_settings)
    result = orchestrator.run("retrieval augmented generation evaluation")

    agents = {event["agent"] for event in result["trace"]}
    assert {"run", "supervisor", "writer"} <= agents
    assert any(event["event"] == "delegate" for event in result["trace"])

    # Traces are also durable on disk, one JSON object per line.
    log = test_settings.runs_dir / f"{result['run_id']}.jsonl"
    assert log.exists()
    assert len(log.read_text().strip().splitlines()) == len(result["trace"])


def test_step_budget_bounds_the_loop(test_settings):
    """A tiny budget must still terminate and still produce a report."""
    settings = test_settings.model_copy(update={"max_supervisor_steps": 2})
    result = ResearchOrchestrator(settings).run("agent observability tooling")

    assert result["report"]["title"]
    assert any(task["status"] == "pending" for task in result["plan"])


def test_rag_agent_reports_an_empty_corpus_instead_of_guessing(test_settings):
    settings = test_settings.model_copy(
        update={"memory_store_path": test_settings.runs_dir / "empty_store.json"}
    )
    orchestrator = ResearchOrchestrator(settings)
    result = orchestrator.run("what do our internal documents say about pgvector")

    rag_findings = [f for f in result["report"]["agent_findings"] if f["agent"] == "rag"]
    if rag_findings:  # the planner decides whether a rag sub-task is warranted
        assert all(f["source_count"] == 0 for f in rag_findings)
