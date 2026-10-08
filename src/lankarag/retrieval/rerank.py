"""Cross-encoder reranking with bge-reranker-v2-m3.

Bi-encoders (the dense retriever) embed query and passage independently, so they can't
model token-level interactions; a cross-encoder reads them together and scores relevance
directly. It is ~100x too slow to run over the whole corpus, so it reorders the fused top-N.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from sentence_transformers import CrossEncoder

log = logging.getLogger(__name__)


class Reranker:
    def __init__(
        self, model_name: str, device: str = "cpu", max_length: int = 512, int8: bool = False
    ) -> None:
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        if int8 and device == "cpu":
            # Dynamic int8 quantisation of the Linear layers: ~2-3x faster on CPU for a
            # small ranking-quality cost (measured in the README's latency table).
            import torch

            self.model.model = torch.ao.quantization.quantize_dynamic(
                self.model.model, {torch.nn.Linear}, dtype=torch.qint8
            )
        # Scores are deterministic, and ablation runs re-score the same (query, passage)
        # pairs many times; bounded so a long-lived server doesn't grow without limit.
        self._cache: dict[tuple[str, str], float] = {}
        self._cache_max = 50_000

    def score(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        if not passages:
            return []
        todo = [p for p in dict.fromkeys(passages) if (query, p) not in self._cache]
        if todo:
            scores = self.model.predict(
                [(query, p) for p in todo], batch_size=batch_size, show_progress_bar=False
            )
            if len(self._cache) + len(todo) > self._cache_max:
                self._cache.clear()
            self._cache.update({(query, p): float(s) for p, s in zip(todo, scores, strict=True)})
        return [self._cache[(query, p)] for p in passages]


@lru_cache(maxsize=2)
def get_reranker(model_name: str, device: str = "cpu") -> Reranker:
    from lankarag.config import get_settings

    s = get_settings()
    log.info("loading reranker %s (int8=%s)", model_name, s.reranker_int8)
    return Reranker(model_name, device, max_length=s.reranker_max_length, int8=s.reranker_int8)
