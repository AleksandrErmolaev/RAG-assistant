from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: list[tuple[float, list[str]]],
    k: int = 60,
) -> dict[str, float]:
    fused: dict[str, float] = defaultdict(float)
    for weight, ids in rankings:
        for rank, chunk_id in enumerate(ids, start=1):
            fused[chunk_id] += weight / (k + rank)
    return dict(fused)
