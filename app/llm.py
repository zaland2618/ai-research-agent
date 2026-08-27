"""Thin wrapper over the OpenAI API.

Three things every agent needs, and nothing else:

* ``complete``   -- plain chat completion
* ``structured`` -- chat completion constrained to a JSON schema
* ``run_tools``  -- a tool-calling loop (the model picks the tool + arguments)
* ``embed``      -- embeddings for the RAG agent

``DemoLLM`` implements the same surface with deterministic canned responses so
the whole graph can be exercised end-to-end without an API key.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Callable, Protocol

from app.config import Settings
from app.tracing import RunTracer

Messages = list[dict[str, Any]]
ToolExecutor = Callable[[str, dict[str, Any]], str]


class LLM(Protocol):
    """Interface the agents code against."""

    model: str

    def complete(self, messages: Messages, temperature: float | None = None) -> str: ...

    def structured(
        self, messages: Messages, schema: dict[str, Any], schema_name: str
    ) -> dict[str, Any]: ...

    def run_tools(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        execute: ToolExecutor,
        tracer: RunTracer | None = None,
        agent: str = "agent",
        max_iterations: int = 3,
    ) -> str: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAILLM:
    """Real OpenAI-backed client."""

    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI  # imported lazily so demo mode needs no key

        self._settings = settings
        self._client = OpenAI(
            api_key=settings.openai_api_key, timeout=settings.llm_timeout_seconds
        )
        self.model = settings.openai_model

    def complete(self, messages: Messages, temperature: float | None = None) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=(
                self._settings.llm_temperature if temperature is None else temperature
            ),
        )
        return response.choices[0].message.content or ""

    def structured(
        self, messages: Messages, schema: dict[str, Any], schema_name: str
    ) -> dict[str, Any]:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self._settings.llm_temperature,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
        )
        return json.loads(response.choices[0].message.content or "{}")

    def run_tools(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        execute: ToolExecutor,
        tracer: RunTracer | None = None,
        agent: str = "agent",
        max_iterations: int = 3,
    ) -> str:
        """Let the model call tools until it answers or we hit the iteration cap."""
        convo: Messages = list(messages)
        for iteration in range(max_iterations):
            response = self._client.chat.completions.create(
                model=self.model,
                messages=convo,
                tools=tools,
                temperature=self._settings.llm_temperature,
            )
            message = response.choices[0].message
            if not message.tool_calls:
                return message.content or ""

            convo.append(message.model_dump(exclude_none=True))
            for call in message.tool_calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                if tracer:
                    tracer.event(
                        agent,
                        "tool_call",
                        f"{name}({json.dumps(args, default=str)[:160]})",
                        data={"iteration": iteration, "tool": name, "arguments": args},
                    )
                try:
                    result = execute(name, args)
                except Exception as exc:  # a failed tool is a result, not a crash
                    result = f"Tool error: {type(exc).__name__}: {exc}"
                    if tracer:
                        tracer.event(agent, "tool_error", result, data={"tool": name})
                convo.append(
                    {"role": "tool", "tool_call_id": call.id, "content": result[:12000]}
                )

        # Cap reached: ask once more, without tools, for a final answer.
        convo.append(
            {
                "role": "user",
                "content": "Tool budget exhausted. Answer now using what you have.",
            }
        )
        return self.complete(convo)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.embeddings.create(
            model=self._settings.openai_embedding_model,
            input=texts,
            encoding_format="float",
        )
        return [item.embedding for item in response.data]


class DemoLLM:
    """Deterministic stand-in used when no OPENAI_API_KEY is configured.

    It produces structurally valid (but obviously fake) output so you can run
    the graph, the API and the traces end-to-end offline.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.model = "demo-stub"

    # -- helpers -----------------------------------------------------------
    @staticmethod
    def _last_user(messages: Messages) -> str:
        for message in reversed(messages):
            if message.get("role") == "user":
                return str(message.get("content", ""))
        return ""

    @staticmethod
    def _topic(text: str) -> str:
        match = re.search(r"(?:Topic|TOPIC):\s*(.+)", text)
        if match:
            return match.group(1).strip().splitlines()[0]
        return text.strip().splitlines()[0][:120] if text.strip() else "the topic"

    # -- LLM surface -------------------------------------------------------
    def complete(self, messages: Messages, temperature: float | None = None) -> str:
        prompt = self._last_user(messages)
        return (
            f"[demo] Synthesised answer for: {self._topic(prompt)}. "
            "Set OPENAI_API_KEY (and unset DEMO_MODE) for real model output."
        )

    def structured(
        self, messages: Messages, schema: dict[str, Any], schema_name: str
    ) -> dict[str, Any]:
        prompt = self._last_user(messages)
        topic = self._topic(prompt)
        if schema_name == "research_plan":
            return {
                "subtasks": [
                    {
                        "description": f"Gather recent public information about {topic}.",
                        "agent": "search",
                        "rationale": "External sources cover current developments.",
                    },
                    {
                        "description": f"Find what the uploaded documents say about {topic}.",
                        "agent": "rag",
                        "rationale": "Internal corpus may hold specifics the web lacks.",
                    },
                    {
                        "description": f"Identify risks, limitations and open questions for {topic}.",
                        "agent": "search",
                        "rationale": "A balanced report needs counterpoints.",
                    },
                ]
            }
        if schema_name == "research_report":
            findings = re.findall(r"### Finding \d+ \(([a-z]+)\)\n(.+?)(?=\n### |\Z)", prompt, re.S)
            sections = [
                {
                    "heading": f"Finding from the {agent} agent",
                    "content": body.strip()[:600] or "No content returned.",
                }
                for agent, body in findings
            ] or [{"heading": "Overview", "content": f"[demo] No findings collected for {topic}."}]
            return {
                "title": f"Research Report: {topic}",
                "executive_summary": (
                    f"[demo] This report compiles {len(sections)} agent findings on {topic}. "
                    "Running with real API keys replaces this with model-written prose."
                ),
                "sections": sections,
                "key_findings": [s["heading"] for s in sections],
                "open_questions": [f"What evidence would change the conclusions on {topic}?"],
            }
        return {}

    def run_tools(
        self,
        messages: Messages,
        tools: list[dict[str, Any]],
        execute: ToolExecutor,
        tracer: RunTracer | None = None,
        agent: str = "agent",
        max_iterations: int = 3,
    ) -> str:
        """Call the first tool once with the task text, then summarise it."""
        query = self._topic(self._last_user(messages))
        tool_name = tools[0]["function"]["name"] if tools else ""
        if not tool_name:
            return self.complete(messages)
        args = {"query": query}
        if tracer:
            tracer.event(agent, "tool_call", f"{tool_name}({query!r})", data={"tool": tool_name, "arguments": args})
        try:
            result = execute(tool_name, args)
        except Exception as exc:
            result = f"Tool error: {type(exc).__name__}: {exc}"
        return f"[demo] Summary of {tool_name} results for {query!r}:\n{result[:1500]}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Hash-based pseudo-embeddings: stable, cheap, and good enough that
        identical/overlapping text scores higher than unrelated text."""
        dim = self._settings.embedding_dim
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * dim
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.md5(token.encode()).digest()
                index = int.from_bytes(digest[:4], "big") % dim
                vector[index] += 1.0 if digest[4] % 2 else -1.0
            norm = math.sqrt(sum(v * v for v in vector)) or 1.0
            vectors.append([v / norm for v in vector])
        return vectors


def build_llm(settings: Settings) -> LLM:
    """Pick the real client or the offline stub."""
    return DemoLLM(settings) if settings.use_demo_llm else OpenAILLM(settings)
