from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from norma.retrieval import fuse_channels


@dataclass(frozen=True)
class RetrievalHit:
    asset_id: int
    rank: int
    score: float
    source: str
    payload: dict[str, Any] | None = None


@dataclass(frozen=True)
class FusedHit:
    asset_id: int
    score: float
    sources: list[str]


def weighted_rrf(
    result_lists: dict[str, list[RetrievalHit]], *, weights: dict[str, float] | None = None, k: int = 60
) -> list[FusedHit]:
    """Fuse ranks without assuming scores from different models are comparable via ``norma``."""
    rankings = {name: [str(hit.asset_id) for hit in hits] for name, hits in result_lists.items()}
    active_weights = {name: max(0.0, float((weights or {}).get(name, 1.0))) for name in rankings}
    fused = fuse_channels(rankings, weights=active_weights, rrf_k=k)
    fused.sort(key=lambda item: (-item.score, int(item.doc_id)))
    return [FusedHit(int(hit.doc_id), hit.score, list(hit.channel_ranks.keys())) for hit in fused]
