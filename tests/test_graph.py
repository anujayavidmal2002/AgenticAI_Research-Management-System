import uuid

from langgraph.checkpoint.memory import MemorySaver
from qdrant_client import QdrantClient

from app.graph.nodes import Deps
from app.graph.workflow import build_graph
from app.rag.ingest import ingest_text
from app.rag.vector_store import VectorStore
from tests.fakes import FakeEmbedder, FakeLLM

DOC = (
    "Apollo 11 landed on the Moon on 20 July 1969. Neil Armstrong and Buzz Aldrin walked "
    "on the surface while Michael Collins orbited above."
)
QUESTION = "When did Apollo 11 land on the Moon?"


def make_graph(llm, max_revisions=2):
    embedder = FakeEmbedder()
    store = VectorStore(QdrantClient(":memory:"), "test", FakeEmbedder.dim)
    ingest_text("apollo.txt", DOC, embedder, store, chunk_size=12, overlap=2)
    deps = Deps(
        llm=llm,
        embedder=embedder,
        store=store,
        web_search=lambda query, n: [],
        top_k=3,
        pass_threshold=0.7,
        max_revisions=max_revisions,
    )
    return build_graph(deps, MemorySaver())


def config():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_run_completes_when_judge_passes():
    graph = make_graph(FakeLLM(scores=(0.9,)))
    out = graph.invoke({"query": QUESTION, "require_review": False, "use_web": False}, config())

    assert out["status"] == "completed"
    assert out["iterations"] == 1
    assert out["documents"], "retrieval should have found chunks"
    assert "[S1]" in out["answer"]


def test_low_score_triggers_self_correction_loop():
    llm = FakeLLM(scores=(0.3, 0.9))
    graph = make_graph(llm)
    out = graph.invoke({"query": QUESTION, "require_review": False, "use_web": False}, config())

    assert out["iterations"] == 2
    assert out["status"] == "completed"
    assert out["eval_score"] == 0.9


def test_revision_cap_stops_loop_and_flags_low_confidence():
    graph = make_graph(FakeLLM(scores=(0.1,)), max_revisions=2)
    out = graph.invoke({"query": QUESTION, "require_review": False, "use_web": False}, config())

    assert out["iterations"] == 3  # 1 draft + 2 revisions
    assert out["status"] == "completed_low_confidence"


def test_human_review_pauses_then_approval_finishes():
    graph = make_graph(FakeLLM(scores=(0.9,)))
    cfg = config()
    graph.invoke({"query": QUESTION, "require_review": True, "use_web": False}, cfg)

    snapshot = graph.get_state(cfg)
    assert "human_review" in snapshot.next, "graph should be paused before human_review"

    graph.update_state(cfg, {"review_decision": "approve"}, as_node="human_review")
    out = graph.invoke(None, cfg)
    assert out["status"] == "completed"
    assert out["iterations"] == 1


def test_reviewer_revision_comment_reaches_the_writer():
    llm = FakeLLM(scores=(0.9, 0.9))
    graph = make_graph(llm)
    cfg = config()
    graph.invoke({"query": QUESTION, "require_review": True, "use_web": False}, cfg)

    graph.update_state(
        cfg,
        {"review_decision": "revise", "review_comment": "Mention the crew members"},
        as_node="human_review",
    )
    graph.invoke(None, cfg)

    assert "Mention the crew members" in llm.prompts[-1]
    assert graph.get_state(cfg).values["iterations"] == 2
    assert "human_review" in graph.get_state(cfg).next  # paused again for approval
