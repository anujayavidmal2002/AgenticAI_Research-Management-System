# Agentic AI Research and Knowledge Management System

A multi-agent system for autonomous research, document analysis, and knowledge retrieval.

- **LangGraph** orchestrates specialist agents with conditional edges, a self-correction loop, and a human-in-the-loop pause.
- **RAG** over documents stored in **Qdrant**, with Google Gemini embeddings.
- **MCP**: web search runs as a separate MCP tool server; the research agent is an MCP client.
- **PostgreSQL** checkpoints every run, so runs survive restarts and can be resumed later.
- **FastAPI** service, **Docker** Compose stack, and an offline **evaluation** script.

## Architecture

```
POST /research
   │
   ▼
plan ──► retrieve ──► [web_search via MCP] ──► write ──► evaluate ──┬─► finalize ──► END
 (planner)  (Qdrant RAG)     (web agent)       (writer)   (judge)    │
                                                 ▲           │      │
                                                 └── revise ─┘      ▼
                                                 (≤ max_revisions)  human_review ◄── interrupt
                                                 ▲                    │
                                                 └──── revise ────────┴── approve ──► finalize
```

| Agent node   | Responsibility                                                          |
|--------------|-------------------------------------------------------------------------|
| `plan`       | Splits the question into sub-tasks (JSON output)                        |
| `retrieve`   | Embeds each sub-task and searches Qdrant (top-k, de-duplicated)         |
| `web_search` | Calls the `web_search` tool on the MCP server (optional, `use_web`)     |
| `write`      | Drafts an answer that cites sources as `[S1]`, `[S2]`, ...               |
| `evaluate`   | LLM-as-judge: scores faithfulness and lists unsupported claims          |
| `human_review` | Interrupt point. A reviewer approves or requests a revision           |
| `finalize`   | Marks the run `completed` or `completed_low_confidence`                 |

## Project layout

```
app/
  config.py            settings from environment / .env
  llm.py               Google Gemini chat and embedding wrappers
  runtime.py           builds the LLM, Qdrant, checkpointer and graph from settings
  main.py              FastAPI endpoints
  graph/
    state.py           shared LangGraph state (reducers for list fields)
    nodes.py           agent nodes and routing functions
    workflow.py        graph wiring, edges and interrupt
  rag/
    chunking.py        word-based chunking with overlap
    vector_store.py    Qdrant wrapper (idempotent upserts, cosine search)
    ingest.py          chunk -> embed -> store
  mcp_tools/
    server.py          MCP tool server (FastMCP, stdio)
    client.py          MCP client used by the web agent
eval/
  corpus/              sample documents
  golden.json          questions with expected keywords
  run_eval.py          offline evaluation script
tests/                 unit and integration tests (offline, no API key needed)
```

## Quick start (local, without Docker)

Requires Python 3.11+.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)
```

Start Qdrant (needed for retrieval). Either run it with Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant:v1.12.4
```

Start the API:

```bash
uvicorn app.main:app --reload
```

Open http://localhost:8000/docs for the interactive API.

## Try it

Ingest a document:

```bash
curl -X POST localhost:8000/documents -H "Content-Type: application/json" \
  -d '{"source": "apollo.txt", "text": "Apollo 11 landed on the Moon on 20 July 1969."}'
```

Start a research run. With `require_review` true it pauses before the final step:

```bash
curl -X POST localhost:8000/research -H "Content-Type: application/json" \
  -d '{"query": "When did Apollo 11 land on the Moon?", "require_review": true}'
```

The response includes `thread_id`, `status: "awaiting_review"`, the draft `answer`, and `sources`. Approve it, or ask for a revision:

```bash
curl -X POST localhost:8000/research/<thread_id>/review -H "Content-Type: application/json" \
  -d '{"decision": "revise", "comment": "Mention the crew members"}'
```

## Endpoints

| Method | Path                            | Purpose                                              |
|--------|---------------------------------|------------------------------------------------------|
| GET    | `/health`                       | Liveness and checkpoint backend                      |
| POST   | `/documents`                    | Ingest a text document into the vector store         |
| POST   | `/research`                     | Start a run; returns the draft or final answer       |
| GET    | `/research/{thread_id}`         | Current state of a run                               |
| POST   | `/research/{thread_id}/review`  | Approve or request revision of a paused run (409 if not paused) |

## Evaluation

```bash
python -m eval.run_eval --min-recall 0.6
```

Ingests `eval/corpus`, runs every question in `eval/golden.json` with auto-approval, and reports:

- **keyword recall**: share of expected facts present in the answer
- **judge score**: the evaluate agent's faithfulness score

Results are written to `eval/results.json`. The script exits with status 1 if recall falls below the threshold, so it can gate a CI job.

## Tests

```bash
pytest -q
```

The tests use a fake LLM and embedder and an in-memory Qdrant, so they need no API keys. They cover chunking, vector search and re-ingest idempotency, the full graph (completion, self-correction loop, revision cap, human pause/approve, reviewer feedback reaching the writer), and an MCP stdio round-trip.

## Docker

```bash
cp .env.example .env         # set GEMINI_API_KEY
docker compose up --build
```

This starts the API on port 8000, Qdrant on 6333, and PostgreSQL on 5432. In Compose the app uses PostgreSQL for checkpoints, so paused reviews survive a container restart.

## Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `GEMINI_API_KEY` | (required) | Google Gemini key for chat and embeddings |
| `CHAT_MODEL` | `gemini-3.5-flash-lite` | Model for planner, writer and judge |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `gemini-embedding-001` / `768` | Dimension must match the Qdrant collection; changing it requires a new collection |
| `QDRANT_URL` / `QDRANT_COLLECTION` | `http://localhost:6333` / `documents` | Vector store (Qdrant server) |
| `QDRANT_PATH` | empty | Set to a folder (e.g. `./qdrant_local`) to use embedded Qdrant with no server; overrides `QDRANT_URL` |
| `DATABASE_URL` | empty | PostgreSQL for checkpoints; empty means in-memory |
| `TAVILY_API_KEY` | empty | Enables real web search in the MCP tool; empty returns no results |
| `TOP_K` | `4` | Chunks retrieved per sub-task |
| `MAX_REVISIONS` | `2` | Maximum judge-driven rewrites per run |
| `EVAL_PASS_THRESHOLD` | `0.7` | Judge score needed to skip revision |
| `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS` | `200` / `40` | Chunking |

## Design notes

- **Why LangGraph:** the workflow is an explicit state machine with conditional edges, capped loops, and interrupts. This gives control over branching and human checkpoints that a generic agent loop does not.
- **Why the agents are injected:** `Deps` takes the LLM, embedder, store and web tool as arguments, so the graph is tested offline and each provider can be swapped.
- **Why MCP for web search:** the tool lives in its own process behind a standard protocol. Any MCP-compatible client can reuse it.
- **Why idempotent ingestion:** point IDs derive from `source` and chunk index, so re-ingesting a document overwrites it instead of duplicating it.
- **Why an iteration cap:** the judge-driven rewrite loop always terminates, and low-confidence answers are labelled rather than hidden.

## Known limitations

- The MCP client starts a new tool-server process for each web search. A production system would keep a long-lived session.
- Long-term memory is the per-thread checkpoint history. There is no cross-session knowledge store beyond the ingested documents.
- The judge is an LLM and can be wrong. Calibrate it against human labels before relying on its scores.
- Auth on the API is not implemented.
