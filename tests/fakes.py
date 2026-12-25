"""Deterministic stand-ins for the LLM and embedder so tests run offline and free."""

import zlib

from app.graph.nodes import JUDGE_SYSTEM, PLANNER_SYSTEM


class FakeLLM:
    def __init__(self, scores=(0.9,)):
        self.scores = list(scores)
        self.drafts = 0
        self.prompts: list[str] = []

    def complete_json(self, system: str, user: str) -> dict:
        if system == PLANNER_SYSTEM:
            return {"sub_tasks": ["Apollo 11 landing date"]}
        if system == JUDGE_SYSTEM:
            score = self.scores.pop(0) if len(self.scores) > 1 else self.scores[0]
            return {"score": score, "unsupported_claims": [] if score >= 0.7 else ["claim"]}
        raise AssertionError(f"unexpected system prompt: {system[:40]}")

    def complete_text(self, system: str, user: str) -> str:
        self.drafts += 1
        self.prompts.append(user)
        return f"Draft {self.drafts} [S1]"


class FakeEmbedder:
    dim = 64

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.01] * self.dim  # small base value keeps vectors non-zero
            for word in text.lower().split():
                vec[zlib.crc32(word.encode()) % self.dim] += 1.0
            vectors.append(vec)
        return vectors
