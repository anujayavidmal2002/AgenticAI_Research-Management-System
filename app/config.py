from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration, read from environment variables or a .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM / embeddings (Google Gemini)
    gemini_api_key: str = ""
    chat_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768  # gemini-embedding-001 supports 768/1536/3072 via output_dimensionality

    # Vector store
    qdrant_url: str = "http://localhost:6333"
    # If set, use Qdrant's embedded mode (a local folder, no server needed). Overrides qdrant_url.
    qdrant_path: str = ""
    qdrant_collection: str = "documents"

    # Checkpoints / thread state. Empty -> in-memory (lost on restart).
    database_url: str = ""

    # Web search provider used by the MCP tool server. Empty -> web search returns nothing.
    tavily_api_key: str = ""

    # Retrieval and workflow limits
    top_k: int = 4
    max_sub_tasks: int = 4
    chunk_size_words: int = 200
    chunk_overlap_words: int = 40
    eval_pass_threshold: float = 0.7
    max_revisions: int = 2


@lru_cache
def get_settings() -> Settings:
    return Settings()
