import re
import zlib
from typing import Literal, Protocol

import httpx
import numpy as np

DIMENSIONS = 512
Purpose = Literal["document", "query"]
TOKEN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    # Cosine similarity above which a passage counts as relevant on its own.
    min_similarity: float

    def embed(self, texts: list[str], purpose: Purpose) -> list[np.ndarray]: ...


class HashingEmbedder:
    """Offline embedder built from hashed character trigrams.

    It tolerates typos and word endings but does not understand synonyms, so it
    is meant for local development and tests rather than production search.
    """

    min_similarity = 0.55

    def embed(self, texts: list[str], purpose: Purpose) -> list[np.ndarray]:
        return [self._embed_one(text) for text in texts]

    @staticmethod
    def _embed_one(text: str) -> np.ndarray:
        vector = np.zeros(DIMENSIONS, dtype=np.float32)
        for token in TOKEN.findall(text.lower()):
            padded = f"^{token}$"
            for i in range(len(padded) - 2):
                digest = zlib.crc32(padded[i : i + 3].encode())
                vector[digest % DIMENSIONS] += 1.0 if digest & 0x80000000 else -1.0
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return vector / norm


class VoyageEmbedder:
    min_similarity = 0.5
    batch_size = 100

    def __init__(self, api_key: str, model: str, client: httpx.Client | None = None) -> None:
        self._model = model
        self._client = client or httpx.Client(timeout=30)
        self._headers = {"Authorization": f"Bearer {api_key}"}

    def embed(self, texts: list[str], purpose: Purpose) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            response = self._client.post(
                "https://api.voyageai.com/v1/embeddings",
                headers=self._headers,
                json={
                    "input": texts[start : start + self.batch_size],
                    "model": self._model,
                    "input_type": purpose,
                    "output_dimension": DIMENSIONS,
                },
            )
            response.raise_for_status()
            items = sorted(response.json()["data"], key=lambda item: item["index"])
            vectors.extend(np.asarray(item["embedding"], dtype=np.float32) for item in items)
        return vectors
