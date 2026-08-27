# AI Research Agent

A multi-agent research system: give it a topic, and a **supervisor** agent plans
the work, delegates to a **search** agent and a **RAG** agent, then a **writer**
agent compiles everything into a structured report. Orchestrated with
[LangGraph](https://langchain-ai.github.io/langgraph/), served by FastAPI, and
traced step-by-step so you can see exactly what each agent decided and why.

```bash
curl -X POST http://127.0.0.1:8000/research \
  -H 'Content-Type: application/json' \
  -d '{"topic": "supervisor patterns for multi-agent LLM systems"}'
```

---

## Architecture

```mermaid
graph LR
    START([topic]) --> S{supervisor}
    S -->|sub-task| W1[search agent<br/>web_search tool]
    S -->|sub-task| W2[RAG agent<br/>pgvector retrieval]
    S -->|plan complete| W3[writer agent]
    W1 --> S
    W2 --> S
    W3 --> END([structured report])
```

The defining property of the **supervisor pattern** is that workers never talk
to each other. Control always returns to the supervisor, which re-evaluates the
plan after every finding. That one constraint is what keeps runs bounded and
debuggable — a peer-to-peer design where any agent can hand off to any other
tends to loop.

Each edge back to the supervisor is one *super-step*. The supervisor holds a
hard step budget (`MAX_SUPERVISOR_STEPS`), so a run always terminates, even if a
worker keeps returning thin results.

### The agents

| Agent | File | What it does |
|---|---|---|
| **Supervisor** | `app/agents/supervisor.py` | Decomposes the topic into sub-tasks via a JSON-schema-constrained LLM call, assigns each to one specialist, marks them done as findings arrive, and routes to the writer when the plan is exhausted or the budget runs out. |
| **Search** | `app/agents/search.py` | Runs an OpenAI **tool-calling loop** over the `web_search` tool. The model writes its own queries, reads the snippets, and may search again (up to `MAX_TOOL_ITERATIONS`) before reporting. Every URL it saw is attached to the finding. |
| **RAG** | `app/agents/rag.py` | Embeds the sub-task, retrieves the top-k chunks from the vector store, and answers strictly from those excerpts with `[document#chunkN]` citations. Deliberately *not* a tool loop — a single deterministic retrieval keeps the citation trail exact. |
| **Writer** | `app/agents/writer.py` | Merges all findings into one report against a strict JSON schema, so the API response shape is guaranteed. Sources are assembled from what the workers actually retrieved, never written by the model. |

### Design decisions worth knowing

- **Structured outputs everywhere.** The plan and the report both use OpenAI's
  `json_schema` response format with `strict: true`. No JSON parsing failures,
  no "sometimes it returns markdown".
- **Dependency injection over globals.** Agents receive an `AgentDeps` bundle
  (settings, LLM, tools, index) when the graph is built, so tests can swap any
  of them. The per-run tracer arrives through the LangGraph config.
- **Two vector backends behind one interface.** pgvector when `DATABASE_URL` is
  set, a local JSON store otherwise — so the project clones and runs with no
  database.
- **Demo mode.** With no `OPENAI_API_KEY`, the whole graph runs against a
  deterministic stub LLM and stub embeddings. The wiring, the traces and the API
  are all exercisable without spending anything.

---

## Quickstart

```bash
cd ai-research-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # add OPENAI_API_KEY and TAVILY_API_KEY
python scripts/ingest.py      # index data/documents/ for the RAG agent
uvicorn app.main:app --reload
```

Then, in another terminal:

```bash
curl -s http://127.0.0.1:8000/healthz | python -m json.tool

curl -s -X POST http://127.0.0.1:8000/research \
  -H 'Content-Type: application/json' \
  -d '{"topic": "the state of agentic RAG in 2026", "max_subtasks": 3}' \
  | python -m json.tool
```

Interactive docs at <http://127.0.0.1:8000/docs>.

### Running without API keys

Leave `OPENAI_API_KEY` unset (or set `DEMO_MODE=true`) and everything still runs
end-to-end with obviously-fake `[demo]` content. Useful for testing the graph,
the endpoints and the trace format without spend. `/healthz` reports
`"demo_mode": true` so you always know which mode you are in.

---

## Configuration

All settings live in `.env` (see `.env.example` for the annotated version).

| Variable | Default | Notes |
|---|---|---|
| `OPENAI_API_KEY` | — | Planning, tool calling, synthesis and embeddings. Unset ⇒ demo mode. |
| `OPENAI_MODEL` | `gpt-4o-mini` | Cheap enough for multi-agent loops; swap up for better reports. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | 1536-dim, ~$0.02 / 1M tokens. |
| `SEARCH_PROVIDER` | `tavily` | `tavily`, `serpapi`, or `none` (stubbed results). |
| `TAVILY_API_KEY` | — | **Recommended.** ~1000 credits/month free, no card, snippets built for LLMs → [tavily.com](https://tavily.com) |
| `SERPAPI_API_KEY` | — | Alternative: 100 searches/month free, raw Google results → [serpapi.com](https://serpapi.com) |
| `VECTOR_BACKEND` | `auto` | `auto` picks pgvector when `DATABASE_URL` is set, else the JSON store. |
| `DATABASE_URL` | — | Postgres + pgvector. Free tier: [neon.tech](https://neon.tech) |
| `CHUNK_SIZE_TOKENS` / `CHUNK_OVERLAP_TOKENS` | `500` / `50` | Chunking for ingestion. |
| `RAG_TOP_K` | `5` | Chunks retrieved per sub-task. |
| `MAX_SUBTASKS` | `4` | Ceiling on the supervisor's plan. |
| `MAX_SUPERVISOR_STEPS` | `12` | Hard step budget — the loop's safety rail. |
| `MAX_TOOL_ITERATIONS` | `3` | Search rounds per sub-task. |

**Which search provider?** Tavily. Its free tier needs no card, and it returns
pre-summarised content rather than raw SERP HTML, which means fewer tokens per
result and less prompt engineering. SerpAPI is there if you specifically want
Google's ranking.

---

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/research` | Run the graph on a topic. Body: `{"topic": str, "max_subtasks": int?, "include_trace": bool?}` |
| `POST` | `/documents` | Chunk, embed and index one document. Body: `{"name": str, "content": str}` |
| `GET` | `/documents` | What the RAG agent can currently see. |
| `GET` | `/runs` | Run history — id, topic, status, timing. |
| `GET` | `/runs/{run_id}` | One run with every traced agent step. |
| `GET` | `/healthz` | Liveness plus the resolved configuration. |

`POST /research` is synchronous: a real run takes tens of seconds and the report
comes back in the response, which keeps it easy to test with curl. When you add
the dashboard, move this to a background task and poll `/runs/{run_id}`.

<details>
<summary>Response shape</summary>

```json
{
  "run_id": "ef4787812387",
  "topic": "supervisor patterns for multi-agent LLM systems",
  "duration_ms": 18234.5,
  "report": {
    "title": "...",
    "executive_summary": "...",
    "sections": [{"heading": "...", "content": "..."}],
    "key_findings": ["..."],
    "open_questions": ["..."],
    "sources": [{"title": "...", "url": "..."}],
    "agent_findings": [{"task_id": "t1", "agent": "search", "description": "...", "source_count": 5}]
  },
  "plan": [{"id": "t1", "description": "...", "agent": "search", "rationale": "...", "status": "done"}],
  "errors": [],
  "trace": null
}
```
</details>

---

## Tracing

Every agent step is recorded as a structured event (`app/tracing.py`) and lands
in three places: stdout, an in-memory registry served by `/runs`, and
`data/runs/<run_id>.jsonl` so history survives a restart.

```
[ef4787812387] supervisor plan:end         3 sub-tasks
[ef4787812387] supervisor delegate         -> search: Gather recent public information about ...
[ef4787812387] search     tool_call        web_search({"query": "multi-agent LLM supervisor 2026"})
[ef4787812387] search     search_results   5 results
[ef4787812387] search     run:end          1841 chars, 5 sources
[ef4787812387] supervisor delegate         -> rag: Find what the uploaded documents say about ...
[ef4787812387] rag        retrieved        4 chunks
[ef4787812387] supervisor delegate         -> writer (all sub-tasks complete)
[ef4787812387] writer     compile:end      Research Report: ...
```

Each event carries `run_id`, `seq`, `ts`, `agent`, `event`, `message`, a `data`
payload and `duration_ms` — enough to render a run-history dashboard directly
from `GET /runs/{run_id}` without touching the backend. Agents only ever call
`tracer.event()` / `tracer.span()`, so swapping in Langfuse or LangSmith later
means rewriting one file.

---

## The RAG corpus

Drop `.txt` / `.md` files into `data/documents/` and run:

```bash
python scripts/ingest.py                  # everything in data/documents/
python scripts/ingest.py path/to/file.md  # specific files
```

Or POST them: `POST /documents {"name": "...", "content": "..."}`.

### Using pgvector

The schema matches the QueryDocs RAG chatbot (`documents` / `chunks`, 1536-dim
embeddings, HNSW cosine index), so an existing Neon database works as-is:

```bash
pip install "psycopg[binary]"
export DATABASE_URL='postgresql://user:pass@host/db?sslmode=require'
python scripts/init_db.py     # creates the extension, tables and index
python scripts/ingest.py
```

Retrieval uses the `<=>` cosine-distance operator against the HNSW index. With
`VECTOR_BACKEND=auto` (the default), setting `DATABASE_URL` is the only switch
you need to flip.

---

## Project structure

```
app/
  main.py            FastAPI app + routes
  service.py         ResearchOrchestrator: builds deps, runs the graph, owns the tracer
  config.py          pydantic-settings configuration
  schemas.py         request/response models
  tracing.py         trace events, run records, the run registry
  llm.py             OpenAI wrapper (complete / structured / run_tools / embed) + demo stub
  agents/
    base.py          AgentDeps + tracer accessor
    supervisor.py    planning, delegation, routing
    search.py        web search tool loop
    rag.py           retrieval + grounded synthesis
    writer.py        final report compilation
  graph/
    state.py         ResearchState channels and reducers
    builder.py       LangGraph node/edge wiring
  tools/
    web_search.py    Tavily / SerpAPI / stub
    retrieval.py     chunk -> embed -> store -> retrieve
  store/
    base.py          VectorStore protocol
    chunking.py      sentence-aware overlapping chunker
    memory_store.py  local JSON backend
    pgvector_store.py Postgres backend
scripts/
  ingest.py          index documents
  init_db.py         create the pgvector schema
tests/               graph, API and chunking tests (run against the demo LLM)
```

## Tests

```bash
pip install pytest
pytest -q
```

The suite runs entirely in demo mode — no API keys, no network, no database —
and covers the graph loop, the step budget, the trace format, and every endpoint.

## Notes on cost

A run makes roughly `2 + 2×subtasks` model calls: one planning call, one or two
per sub-task, one report call. With `gpt-4o-mini` and 3 sub-tasks that is
fractions of a cent; the web search credits are usually the binding constraint.
`MAX_SUBTASKS` and `MAX_SUPERVISOR_STEPS` are the two dials that bound it.

## Next steps

- Run history dashboard, reading `/runs` and `/runs/{run_id}`
- Background execution + streaming (`/research` returns a `run_id` immediately,
  stream events over SSE)
- A critic agent between the workers and the writer, to challenge thin findings
- LangGraph checkpointing so a failed run resumes instead of restarting

## Requirements

Python 3.11+. Tested on Python 3.14 with LangGraph 1.2, FastAPI 0.141,
OpenAI SDK 3.3, Pydantic 2.13.

## License

[MIT](LICENSE) © Zaland Aman Khan
