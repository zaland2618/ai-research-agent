# Internal Memo: Agent Platform Review (Q1)

## Context

Over the last two quarters the platform team shipped three LLM-backed features:
a document Q&A assistant (retrieval over a pgvector corpus), an internal
support triage bot, and an early multi-agent research prototype. This memo
records what we learned, for anyone designing the next system.

## What worked

Retrieval-augmented generation was the cheapest reliability win we found.
Grounding answers in a 1536-dimension embedding index (text-embedding-3-small)
cut hallucinated answers in the document assistant from roughly one in four
responses to under one in twenty, measured on a 200-question internal eval set.
Chunk size mattered more than model choice: 500-token chunks with 50 tokens of
overlap outperformed both 200-token and 1000-token chunking.

Structured outputs (JSON schema-constrained responses) removed an entire class
of parsing failures. Before we adopted them, roughly 6% of responses needed a
retry because of malformed JSON; afterwards, effectively zero.

## What did not work

Our first multi-agent prototype used a fully autonomous peer-to-peer design:
any agent could hand off to any other. It looped. Runs regularly exceeded 40
model calls without converging, and the cost per run was 8-12x a single-agent
baseline for no measurable quality gain.

Replacing it with a supervisor topology fixed this. One planner decomposes the
request, delegates each sub-task to exactly one specialist, and holds a hard
step budget. Median run cost dropped to about 2.5x the single-agent baseline,
which we consider acceptable for research-style tasks.

## Open questions

1. We have no reliable automated quality metric for long-form research reports.
   Human review remains the bottleneck.
2. Web search cost is unpredictable: query volume per run varies by 5x depending
   on how the planner decomposes the topic.
3. We have not tested how the supervisor behaves when a specialist fails
   repeatedly -- current behaviour is to record the failure and continue.

## Recommendation

Standardise on the supervisor pattern with explicit step budgets, structured
outputs at every agent boundary, and full per-step tracing. Tracing was the
single most useful debugging affordance we added: without a per-step record of
which agent decided what, multi-agent failures are nearly impossible to
diagnose after the fact.
