"""Request/response models for the HTTP API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=500, description="What to research")
    max_subtasks: int | None = Field(
        default=None, ge=1, le=8, description="Override the supervisor's sub-task budget"
    )
    include_trace: bool = Field(
        default=False, description="Return the full agent trace alongside the report"
    )


class ReportSection(BaseModel):
    heading: str
    content: str


class Report(BaseModel):
    title: str = ""
    topic: str = ""
    executive_summary: str = ""
    sections: list[ReportSection] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)
    sources: list[dict[str, str]] = Field(default_factory=list)
    agent_findings: list[dict[str, Any]] = Field(default_factory=list)


class ResearchResponse(BaseModel):
    run_id: str
    topic: str
    duration_ms: float | None = None
    report: Report
    plan: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    trace: list[dict[str, Any]] | None = None


class IngestRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)


class IngestResponse(BaseModel):
    document: str
    document_id: str | None = None
    chunks: int
