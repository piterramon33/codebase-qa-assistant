"""Embedding backends for the dense half of hybrid search.

``FastEmbedEmbedder`` runs a local ONNX model, so code never leaves the machine.
``HashEmbedder`` needs no model download; it is a lexical stand-in for offline use
and tests, not a semantic model.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

from .bm25 import tokenize

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str
    dim: int

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        from fastembed import TextEmbedding

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)
        self.dim = len(self.embed_query("dimension probe"))

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed([text]))).tolist()


class HashEmbedder:
    """Feature hashing over code tokens and their character trigrams.

    Deterministic and instant. Similar spellings land near each other
    (``tokenize`` / ``tokenizer``), but there is no notion of meaning.
    """

    def __init__(self, dim: int = 384) -> None:
        self.name = f"hash-{dim}"
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        features: Counter[str] = Counter()
        for token in tokenize(text):
            features[token] += 1.0
            padded = f"^{token}$"
            for index in range(len(padded) - 2):
                features["#" + padded[index : index + 3]] += 0.3
        vector = [0.0] * self.dim
        for feature, weight in features.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign * (1.0 + math.log(weight)) if weight >= 1 else sign * weight
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def load_embedder(name: str | None) -> Embedder | None:
    """``"none"`` disables dense search, ``"hash"`` is offline, anything else is a fastembed model."""
    if name is None or name == "":
        name = DEFAULT_MODEL
    if name == "none":
        return None
    if name == "hash" or name.startswith("hash-"):
        dim = int(name.split("-", 1)[1]) if "-" in name else 384
        return HashEmbedder(dim)
    try:
        return FastEmbedEmbedder(name)
    except Exception as exc:  # model download or onnxruntime failure
        raise RuntimeError(
            f"Could not load embedding model {name!r}: {exc}\n"
            "Use --embedder hash for an offline lexical stand-in, or --embedder none for BM25 only."
        ) from exc
