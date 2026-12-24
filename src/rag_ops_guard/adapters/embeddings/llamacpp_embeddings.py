from __future__ import annotations

import math

import httpx


class LlamaCppEmbeddingAdapter:
    def __init__(
        self,
        base_url: str,
        model: str,
        dimension: int = 1024,
        timeout_seconds: float = 60.0,
        *,
        api_key: str | None = None,
    ) -> None:
        self._dimension = dimension
        self._url = f"{base_url.rstrip('/')}/embeddings"
        self._model = model
        self._timeout = timeout_seconds
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = httpx.post(
            self._url,
            json={"model": self._model, "input": texts},
            headers=self._headers,
            timeout=self._timeout,
            trust_env=False,
        )
        response.raise_for_status()
        data = sorted(response.json()["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise ValueError("embedding response indexes do not match input")
        return [self._normalize(item["embedding"]) for item in data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _normalize(self, vector: list[float]) -> list[float]:
        if len(vector) != self._dimension or not all(math.isfinite(v) for v in vector):
            raise ValueError("invalid embedding dimensions or non-finite values")
        norm = math.sqrt(sum(value * value for value in vector))
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("invalid embedding norm")
        return [float(value / norm) for value in vector]
