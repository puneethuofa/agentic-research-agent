# Autonomous Research Agent

A multi-step, self-correcting research agent built on **LangGraph**. Give it a question;
it plans a research strategy, dynamically picks tools to execute each step (live web
search, local RAG retrieval, or calculation), critiques its own findings, autonomously
loops back to fill gaps it finds, and writes a sourced report — with a human approval
gate before any external calls are made.

```
python -m src.cli "How does async web frameworks' adoption compare to sync frameworks in 2026, and what's the TAM for API tooling?"
```

## Why this exists

RAG (retrieve-then-generate) and agentic AI are different architectures. RAG answers a
question from a fixed retrieval step. An agentic system **plans**, **chooses actions
dynamically**, **evaluates its own output**, and **decides whether to keep going** —
a loop, not a pipeline. This project is that loop, implemented for real:

| Capability | Where it lives |
|---|---|
| Multi-step planning | `planner_node` — LLM decomposes the question into typed steps |
| Dynamic tool selection | `executor_node` — picks web search / RAG / calculator per step type at runtime |
| Autonomous decision loop | `critic_node` — decides pass/fail on its own and can re-plan without a human, bounded by `max_iterations` |
| Tool-use orchestration | `src/agent/graph.py` — LangGraph `StateGraph` with conditional edges driving the loop |
| Human-in-the-loop safety | `human_approval_node` — the agent proposes a plan and **stops** until a human approves it, before any tool executes |
| RAG, repositioned | `rag_retrieve` — the FAISS/LangChain retrieval pattern still exists, but now as *one tool the agent chooses*, not the whole system |

## Architecture

```mermaid
graph TD
    A[planner] --> B[human_approval]
    B -- approved --> C[executor]
    B -- rejected --> Z[END]
    C -- steps remain --> C
    C -- plan exhausted --> D[critic]
    D -- insufficient & iterations left --> C
    D -- sufficient or out of iterations --> E[report_writer]
    E --> Z2[END]
```

The state object (`src/agent/state.py`) is the agent's working memory — plan, findings,
critique, iteration count — inspected by conditional edges to decide where execution
goes next. Nothing about the control flow is hardcoded into a linear script.

## Real-world framing

This mirrors how research/analyst teams actually want AI assistance: not "answer this
from a vector store," but "go figure this out, check your own work, tell me what you're
still unsure about, and don't touch anything external without me signing off on the
plan first." The included sample knowledge base (`src/knowledge_base/sample_docs/`)
simulates an internal wiki (glossary, prior findings, research standards) that the agent
consults alongside live web search — the kind of hybrid internal+external research a
competitive-intelligence, due-diligence, or market-research workflow needs.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY

# Build the local RAG index from the sample knowledge base
python -m src.agent.rag.ingest

# Run it
python -m src.cli "Your research question here"

# Skip the interactive approval prompt (e.g. for scripted/demo runs)
python -m src.cli "Your research question here" --auto-approve --max-iterations 2
```

## Testing

```bash
pytest -v
```

Node and graph logic are tested with the LLM and tools mocked, so the suite runs
fully offline with no API key — including an end-to-end test that exercises a real
critic-triggered loop back to the executor (`tests/test_graph_structure.py`).

## Project layout

```
src/
  agent/
    state.py       # AgentState schema — the shared memory the graph reads/writes
    llm.py          # Anthropic API wrapper (+ JSON-mode helper)
    tools.py        # web_search, rag_retrieve, calculator — dynamically dispatched
    nodes.py        # planner / human_approval / executor / critic / report_writer
    graph.py        # LangGraph StateGraph wiring + conditional routing
    rag/
      ingest.py     # builds the FAISS index from sample_docs
      retriever.py  # loads the index, exposes retrieve()
  knowledge_base/
    sample_docs/    # sample internal docs the RAG tool searches
  cli.py            # entrypoint
tests/
  test_tools.py
  test_nodes_mocked.py
  test_graph_structure.py
```

## Extending it

- Swap `duckduckgo_search` for a paid search API (Tavily, Serper) for higher-quality results.
- Add a `code_execution` step type for steps that need to run generated Python (e.g. against
  a fetched dataset).
- Persist state with a LangGraph checkpointer to support pausing a run and resuming the
  approval step from a separate process (e.g. a Slack approval button).
- Swap the single critic pass for a second LLM persona (adversarial reviewer) for a stronger
  reflection signal.

## License

MIT
