"""Dense embedders. Both candidates are multilingual XLM-R models covering Sinhala."""

from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

log = logging.getLogger(__name__)

# multilingual-E5 was trained with these prefixes; omitting them costs several recall points.
_PREFIXES = {
    "intfloat/multilingual-e5-large": ("query: ", "passage: "),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
}
_MAX_SEQ = {"BAAI/bge-m3": 1024, "intfloat/multilingual-e5-large": 512}


class Embedder:
    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = _MAX_SEQ.get(model_name, 512)
        self.q_prefix, self.p_prefix = _PREFIXES.get(model_name, ("", ""))

    @property
    def dim(self) -> int:
        return self.model.get_embedding_dimension()

    def embed_documents(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        # Sort by length so batches pad less; restore the original order afterwards.
        order = np.argsort([len(t) for t in texts])
        vecs = self.model.encode(
            [self.p_prefix + texts[i] for i in order],
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 200,
            convert_to_numpy=True,
        )
        out = np.empty_like(vecs)
        out[order] = vecs
        return out.astype(np.float32)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        return self.model.encode(
            [self.q_prefix + q for q in queries],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)


@lru_cache(maxsize=4)
def get_embedder(model_name: str, device: str = "cpu") -> Embedder:
    log.info("loading embedder %s", model_name)
    return Embedder(model_name, device)
