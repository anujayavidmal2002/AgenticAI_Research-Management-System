"""Builds the production object graph from settings: LLM, embeddings, Qdrant, checkpointer, graph."""

from dataclasses import dataclass
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from qdrant_client import QdrantClient

from app.config import Settings
from app.graph.nodes import Deps
from app.graph.workflow import build_graph
from app.llm import GeminiEmbedder, GeminiLLM
from app.mcp_tools.client import web_search as mcp_web_search
from app.rag.ingest import ingest_text
from app.rag.vector_store import VectorStore


@dataclass
class Runtime:
    settings: Settings
    graph: Any
    embedder: Any
    store: VectorStore
    checkpoint_backend: str

    def ingest(self, source: str, text: str) -> int:
        return ingest_text(
            source,
            text,
            self.embedder,
            self.store,
            self.settings.chunk_size_words,
            self.settings.chunk_overlap_words,
        )


def _postgres_checkpointer(database_url: str):
    import psycopg
    from psycopg.rows import dict_row
    from langgraph.checkpoint.postgres import PostgresSaver

    conn = psycopg.connect(database_url, autocommit=True, prepare_threshold=0, row_factory=dict_row)
    saver = PostgresSaver(conn)
    saver.setup()  # creates checkpoint tables on first run
    return saver


def create_runtime(settings: Settings) -> Runtime:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set. Add it to .env or the environment.")

    llm = GeminiLLM(settings.gemini_api_key, settings.chat_model)
    embedder = GeminiEmbedder(settings.gemini_api_key, settings.embedding_model, settings.embedding_dim)
    if settings.qdrant_path:
        qdrant = QdrantClient(path=settings.qdrant_path)  # embedded, single-process
    else:
        qdrant = QdrantClient(url=settings.qdrant_url)
    store = VectorStore(
        qdrant,
        settings.qdrant_collection,
        settings.embedding_dim,
    )

    if settings.database_url:
        checkpointer = _postgres_checkpointer(settings.database_url)
        backend = "postgres"
    else:
        checkpointer = MemorySaver()
        backend = "memory"

    deps = Deps(
        llm=llm,
        embedder=embedder,
        store=store,
        web_search=mcp_web_search,
        top_k=settings.top_k,
        max_sub_tasks=settings.max_sub_tasks,
        pass_threshold=settings.eval_pass_threshold,
        max_revisions=settings.max_revisions,
    )
    graph = build_graph(deps, checkpointer)
    return Runtime(
        settings=settings,
        graph=graph,
        embedder=embedder,
        store=store,
        checkpoint_backend=backend,
    )
