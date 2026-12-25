"""Agent nodes and routing functions for the research workflow.

Each node is a specialist agent:
  plan        - planning agent: splits the question into sub-tasks
  retrieve    - retrieval agent: searches Qdrant (RAG)
  web_search  - web agent: calls the search tool over MCP
  write       - writer agent: drafts a cited answer
  evaluate    - judge agent: checks the draft against the sources
  human_review- pause point for a human reviewer (graph interrupts here)
  finalize    - marks the run complete
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.graph.state import ResearchState
from app.rag.vector_store import VectorStore

PLANNER_SYSTEM = (
    "You are the planning agent. Decompose the user's research question into focused sub-tasks, "
    "each answerable by searching a document store. Respond with JSON only."
)
WRITER_SYSTEM = (
    "You are the writing agent. Answer the question using ONLY the numbered sources provided. "
    "Cite sources inline like [S1]. If the sources do not contain the answer, say so explicitly."
)
JUDGE_SYSTEM = (
    "You are the evaluation judge. Check whether every factual claim in the answer is supported "
    "by the sources. Respond with JSON only."
)


@dataclass
class Deps:
    """Everything the agents need. Injected so tests can substitute fakes."""

    llm: Any
    embedder: Any
    store: VectorStore
    web_search: Callable[[str, int], list[dict]]
    top_k: int = 4
    max_sub_tasks: int = 4
    pass_threshold: float = 0.7
    max_revisions: int = 2
    web_results_per_query: int = 5


def source_list(state: ResearchState) -> list[dict[str, Any]]:
    """All sources (documents then web results) with stable labels S1, S2, ..."""
    items: list[dict[str, Any]] = []
    for doc in state.get("documents", []):
        items.append({"label": "", "source": doc["source"], "text": doc["text"], "url": None})
    for web in state.get("web_results", []):
        items.append(
            {
                "label": "",
                "source": web.get("title") or web.get("url", ""),
                "text": web.get("snippet", ""),
                "url": web.get("url"),
            }
        )
    for i, item in enumerate(items, start=1):
        item["label"] = f"S{i}"
    return items


def format_sources(state: ResearchState) -> str:
    lines = [f"[{s['label']}] ({s['source']}) {s['text']}" for s in source_list(state)]
    return "\n\n".join(lines) or "(no sources found)"


def make_nodes(deps: Deps) -> dict[str, Callable[[ResearchState], dict[str, Any]]]:
    def plan(state: ResearchState) -> dict[str, Any]:
        data = deps.llm.complete_json(
            PLANNER_SYSTEM,
            f"Question: {state['query']}\n"
            + 'Return JSON of the form {"sub_tasks": ["..."]} with at most '
            + f"{deps.max_sub_tasks} items.",
        )
        tasks = [t.strip() for t in data.get("sub_tasks", []) if isinstance(t, str) and t.strip()]
        tasks = tasks[: deps.max_sub_tasks] or [state["query"]]
        return {"sub_tasks": tasks, "iterations": 0, "status": "planned"}

    def retrieve(state: ResearchState) -> dict[str, Any]:
        vectors = deps.embedder.embed(state["sub_tasks"])
        seen: dict[str, dict[str, Any]] = {}
        for task, vector in zip(state["sub_tasks"], vectors):
            for chunk in deps.store.search(vector, deps.top_k):
                seen.setdefault(
                    chunk.id,
                    {
                        "id": chunk.id,
                        "source": chunk.source,
                        "text": chunk.text,
                        "score": chunk.score,
                        "sub_task": task,
                    },
                )
        return {"documents": list(seen.values()), "status": "retrieved"}

    def web_search(state: ResearchState) -> dict[str, Any]:
        try:
            results = deps.web_search(state["query"], deps.web_results_per_query)
        except Exception as exc:  # a failing tool must not kill the whole run
            return {"web_results": [], "status": f"web search unavailable: {exc}"}
        return {"web_results": results, "status": "web_searched"}

    def write(state: ResearchState) -> dict[str, Any]:
        feedback = state.get("review_comment") or state.get("critique") or ""
        prompt = f"Question: {state['query']}\n\nSources:\n{format_sources(state)}\n"
        if feedback:
            prompt += f"\nRevise the answer to address this feedback: {feedback}\n"
        answer = deps.llm.complete_text(WRITER_SYSTEM, prompt)
        return {
            "answer": answer,
            "iterations": state.get("iterations", 0) + 1,
            "critique": "",
            "review_comment": "",
            "review_decision": None,
            "status": "drafted",
        }

    def evaluate(state: ResearchState) -> dict[str, Any]:
        data = deps.llm.complete_json(
            JUDGE_SYSTEM,
            f"Question: {state['query']}\n\nSources:\n{format_sources(state)}\n\n"
            f"Answer:\n{state.get('answer', '')}\n\n"
            + 'Return JSON of the form {"score": <number 0..1>, "unsupported_claims": ["..."]}.',
        )
        try:
            score = float(data.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        score = max(0.0, min(1.0, score))

        claims = [c for c in data.get("unsupported_claims", []) if isinstance(c, str)]
        if claims:
            critique = "Remove or fix unsupported claims: " + "; ".join(claims)
        elif score < deps.pass_threshold:
            critique = "Improve factual grounding in the sources."
        else:
            critique = ""
        return {"eval_score": score, "critique": critique, "status": "evaluated"}

    def human_review(state: ResearchState) -> dict[str, Any]:
        # The graph interrupts before this node. The reviewer's decision is written
        # with update_state(as_node="human_review") and then the run is resumed.
        return {"status": "awaiting_review"}

    def finalize(state: ResearchState) -> dict[str, Any]:
        low_confidence = state.get("eval_score", 0.0) < deps.pass_threshold
        return {"status": "completed_low_confidence" if low_confidence else "completed"}

    return {
        "plan": plan,
        "retrieve": retrieve,
        "web_search": web_search,
        "write": write,
        "evaluate": evaluate,
        "human_review": human_review,
        "finalize": finalize,
    }


def make_routers(deps: Deps) -> dict[str, Callable[[ResearchState], str]]:
    max_drafts = 1 + deps.max_revisions

    def after_retrieve(state: ResearchState) -> str:
        return "web_search" if state.get("use_web") else "write"

    def after_evaluate(state: ResearchState) -> str:
        passed = state.get("eval_score", 0.0) >= deps.pass_threshold
        out_of_drafts = state.get("iterations", 0) >= max_drafts
        if not (passed or out_of_drafts):
            return "write"  # self-correction loop: rewrite using the judge's critique
        return "human_review" if state.get("require_review") else "finalize"

    def after_review(state: ResearchState) -> str:
        if state.get("review_decision") == "revise" and state.get("iterations", 0) < max_drafts:
            return "write"
        return "finalize"

    return {
        "after_retrieve": after_retrieve,
        "after_evaluate": after_evaluate,
        "after_review": after_review,
    }
