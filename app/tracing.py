"""Minimal tracing layer.

Every agent step is recorded as a structured event so a run can be replayed
later. Events go three places:

1. stdout, as human-readable log lines
2. an in-memory registry, served by ``GET /runs`` and ``GET /runs/{run_id}``
3. ``data/runs/<run_id>.jsonl``, one JSON object per line, so history survives
   a restart

This is deliberately dependency-free -- swap it for Langfuse/LangSmith later
without touching the agents, which only ever call ``tracer.event`` / ``span``.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Iterator

logger = logging.getLogger("research_agent")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass
class TraceEvent:
    """A single thing that happened during a run."""

    run_id: str
    seq: int
    ts: str
    agent: str
    event: str
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    duration_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunRecord:
    """Everything known about one research run."""

    run_id: str
    topic: str
    status: str = "running"
    started_at: str = field(default_factory=_now_iso)
    finished_at: str | None = None
    duration_ms: float | None = None
    events: list[TraceEvent] = field(default_factory=list)
    report: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self, include_events: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "topic": self.topic,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_ms": self.duration_ms,
            "event_count": len(self.events),
            "error": self.error,
        }
        if include_events:
            payload["events"] = [e.to_dict() for e in self.events]
            payload["report"] = self.report
        return payload


class RunTracer:
    """Collects events for a single run."""

    def __init__(self, topic: str, runs_dir: Path, run_id: str | None = None) -> None:
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.record = RunRecord(run_id=self.run_id, topic=topic)
        self._seq = 0
        self._started = time.perf_counter()
        self._runs_dir = runs_dir
        self._runs_dir.mkdir(parents=True, exist_ok=True)
        self._path = self._runs_dir / f"{self.run_id}.jsonl"
        self.event("run", "started", f"topic={topic!r}")

    # -- recording ---------------------------------------------------------
    def event(
        self,
        agent: str,
        event: str,
        message: str = "",
        data: dict[str, Any] | None = None,
        duration_ms: float | None = None,
    ) -> TraceEvent:
        """Record one event and emit it to the log + the run's JSONL file."""
        self._seq += 1
        evt = TraceEvent(
            run_id=self.run_id,
            seq=self._seq,
            ts=_now_iso(),
            agent=agent,
            event=event,
            message=message,
            data=data or {},
            duration_ms=duration_ms,
        )
        self.record.events.append(evt)
        logger.info(
            "[%s] %-10s %-16s %s",
            self.run_id,
            agent,
            event,
            message,
            extra={"trace": evt.to_dict()},
        )
        try:
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(evt.to_dict(), default=str) + "\n")
        except OSError as exc:  # tracing must never break a run
            logger.warning("could not persist trace event: %s", exc)
        return evt

    @contextmanager
    def span(self, agent: str, event: str, message: str = "") -> Iterator[dict[str, Any]]:
        """Time a block of work; yields a dict you can stuff result data into."""
        started = time.perf_counter()
        self.event(agent, f"{event}:start", message)
        payload: dict[str, Any] = {}
        try:
            yield payload
        except Exception as exc:
            self.event(
                agent,
                f"{event}:error",
                f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )
            raise
        self.event(
            agent,
            f"{event}:end",
            payload.pop("message", ""),
            data=payload,
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    # -- lifecycle ---------------------------------------------------------
    def finish(self, report: dict[str, Any] | None = None, error: str | None = None) -> RunRecord:
        self.record.report = report
        self.record.error = error
        self.record.status = "failed" if error else "completed"
        self.record.finished_at = _now_iso()
        self.record.duration_ms = (time.perf_counter() - self._started) * 1000
        self.event(
            "run",
            "finished",
            self.record.status,
            duration_ms=self.record.duration_ms,
        )
        return self.record


class RunRegistry:
    """In-memory index of runs, backed by the JSONL files on disk."""

    def __init__(self) -> None:
        self._runs: dict[str, RunRecord] = {}
        self._lock = Lock()

    def add(self, record: RunRecord) -> None:
        with self._lock:
            self._runs[record.run_id] = record

    def get(self, run_id: str) -> RunRecord | None:
        with self._lock:
            return self._runs.get(run_id)

    def list(self, limit: int = 50) -> list[RunRecord]:
        with self._lock:
            runs = sorted(self._runs.values(), key=lambda r: r.started_at, reverse=True)
        return runs[:limit]


registry = RunRegistry()


def configure_logging(level: str = "INFO") -> None:
    """Console logging; keep it boring so the trace lines stay readable."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
