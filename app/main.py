"""FastAPI service. Run with: uvicorn app.main:app --reload"""

import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.config import get_settings
from app.graph.nodes import source_list
from app.runtime import create_runtime


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.runtime = create_runtime(get_settings())
    yield


app = FastAPI(
    title="Agentic AI Research and Knowledge Management System",
    version="0.1.0",
    lifespan=lifespan,
)


class DocumentIn(BaseModel):
    source: str = Field(min_length=1, max_length=255)
    text: str = Field(min_length=1)


class ResearchIn(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    require_review: bool = True
    use_web: bool = False


class ReviewIn(BaseModel):
    decision: Literal["approve", "revise"]
    comment: str = Field(default="", max_length=2000)


def _present(request: Request, thread_id: str) -> dict:
    runtime = request.app.state.runtime
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = runtime.graph.get_state(config)
    values = snapshot.values
    if not values:
        raise HTTPException(status_code=404, detail="Unknown research thread")

    awaiting = "human_review" in snapshot.next
    return {
        "thread_id": thread_id,
        "status": "awaiting_review" if awaiting else values.get("status"),
        "answer": values.get("answer"),
        "eval_score": values.get("eval_score"),
        "iterations": values.get("iterations"),
        "sub_tasks": values.get("sub_tasks", []),
        "sources": [
            {"label": s["label"], "source": s["source"], "url": s["url"]} for s in source_list(values)
        ],
    }


@app.get("/health")
def health(request: Request) -> dict:
    runtime = request.app.state.runtime
    return {"status": "ok", "checkpoints": runtime.checkpoint_backend}


@app.post("/documents", status_code=201)
def ingest_document(body: DocumentIn, request: Request) -> dict:
    chunks = request.app.state.runtime.ingest(body.source, body.text)
    return {"source": body.source, "chunks": chunks}


@app.post("/research", status_code=201)
def start_research(body: ResearchIn, request: Request) -> dict:
    runtime = request.app.state.runtime
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    runtime.graph.invoke(
        {"query": body.query, "require_review": body.require_review, "use_web": body.use_web},
        config,
    )
    return _present(request, thread_id)


@app.get("/research/{thread_id}")
def get_research(thread_id: str, request: Request) -> dict:
    return _present(request, thread_id)


@app.post("/research/{thread_id}/review")
def review_research(thread_id: str, body: ReviewIn, request: Request) -> dict:
    runtime = request.app.state.runtime
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = runtime.graph.get_state(config)
    if "human_review" not in snapshot.next:
        raise HTTPException(status_code=409, detail="This research run is not awaiting review")

    # Write the decision as if the human_review node produced it, then resume the run.
    runtime.graph.update_state(
        config,
        {"review_decision": body.decision, "review_comment": body.comment},
        as_node="human_review",
    )
    runtime.graph.invoke(None, config)
    return _present(request, thread_id)
