"""HTTP surface: the contract a frontend will code against."""

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client(api_env):
    with TestClient(app) as test_client:
        yield test_client


def test_healthz_reports_configuration(client):
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["demo_mode"] is True
    assert body["vector_backend"] == "memory"


def test_research_returns_a_structured_report(client):
    response = client.post(
        "/research", json={"topic": "multi-agent orchestration frameworks", "max_subtasks": 2}
    )
    assert response.status_code == 200

    body = response.json()
    assert body["report"]["title"]
    assert body["report"]["sections"]
    assert body["trace"] is None  # omitted unless requested
    assert len(body["plan"]) <= 2


def test_research_can_include_the_trace(client):
    body = client.post(
        "/research", json={"topic": "vector database benchmarks", "include_trace": True}
    ).json()
    assert body["trace"]
    assert body["trace"][0]["event"] == "started"


def test_topic_is_validated(client):
    assert client.post("/research", json={"topic": "a"}).status_code == 422
    assert client.post("/research", json={}).status_code == 422


def test_run_history_is_queryable(client):
    run_id = client.post("/research", json={"topic": "agent evaluation metrics"}).json()["run_id"]

    listed = client.get("/runs").json()["runs"]
    assert run_id in [run["run_id"] for run in listed]
    assert "events" not in listed[0]  # the list view stays light

    detail = client.get(f"/runs/{run_id}").json()
    assert detail["status"] == "completed"
    assert detail["event_count"] == len(detail["events"])
    assert client.get("/runs/does-not-exist").status_code == 404


def test_documents_can_be_ingested_and_listed(client):
    body = client.post(
        "/documents",
        json={"name": "policy.md", "content": "Retrieval must cite the chunk it used. " * 50},
    ).json()
    assert body["chunks"] >= 1

    stats = client.get("/documents").json()
    assert "policy.md" in stats["document_names"]
