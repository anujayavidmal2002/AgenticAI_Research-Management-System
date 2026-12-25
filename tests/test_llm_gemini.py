"""Checks the Gemini wrappers' request and response handling using a stub client (no network)."""

from types import SimpleNamespace

from app import llm as llm_module


class _StubModels:
    def __init__(self):
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(("generate", model, contents, config))
        return SimpleNamespace(text='{"score": 0.8}' if config.response_mime_type else "plain answer")

    def embed_content(self, model, contents, config):
        self.calls.append(("embed", model, contents, config))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2]) for _ in contents])


class _StubClient:
    def __init__(self, api_key):
        self.models = _StubModels()


def _patch_client(monkeypatch):
    monkeypatch.setattr(llm_module.genai, "Client", _StubClient)


def test_complete_text_passes_system_prompt_and_returns_text(monkeypatch):
    _patch_client(monkeypatch)
    llm = llm_module.GeminiLLM("key", "gemini-test")
    assert llm.complete_text("be brief", "hello") == "plain answer"

    _, model, contents, config = llm.client.models.calls[0]
    assert model == "gemini-test"
    assert contents == "hello"
    assert config.system_instruction == "be brief"


def test_complete_json_parses_json_mode_response(monkeypatch):
    _patch_client(monkeypatch)
    llm = llm_module.GeminiLLM("key", "gemini-test")
    assert llm.complete_json("judge", "check") == {"score": 0.8}
    assert llm.client.models.calls[0][3].response_mime_type == "application/json"


def test_embedder_requests_fixed_dimension_and_returns_vectors(monkeypatch):
    _patch_client(monkeypatch)
    embedder = llm_module.GeminiEmbedder("key", "emb-test", dim=768)
    vectors = embedder.embed(["one", "two"])

    assert vectors == [[0.1, 0.2], [0.1, 0.2]]
    config = embedder.client.models.calls[0][3]
    assert config.output_dimensionality == 768


def test_embedder_returns_empty_for_no_input(monkeypatch):
    _patch_client(monkeypatch)
    assert llm_module.GeminiEmbedder("key", "emb-test", dim=768).embed([]) == []
