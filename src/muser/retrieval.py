"""Exact chunked retrieval, graph search and short/long interest fusion."""

import math
from dataclasses import dataclass

import torch

from .model import candidate_scores


def best(scores, ids, k):
    """Stable tie break on ascending catalog ID, including across chunks."""
    order = ids.argsort(dim=-1, stable=True)
    values = scores.gather(-1, order)
    rank = values.argsort(dim=-1, descending=True, stable=True)[..., :k]
    keep = order.gather(-1, rank)
    return scores.gather(-1, keep), ids.gather(-1, keep)


@torch.no_grad()
def exact(model, interests, k, chunk_size=1024):
    if k < 1 or chunk_size < 1:
        raise ValueError("k and chunk_size must be positive")
    b = interests.shape[0]
    values = interests.new_empty(b, 0)
    ids = torch.empty(b, 0, dtype=torch.long, device=interests.device)
    for begin in range(1, model.catalog_size + 1, chunk_size):
        part = torch.arange(
            begin, min(begin + chunk_size, model.catalog_size + 1), device=interests.device
        )
        scores, _ = model.score(interests, part)
        values, ids = best(
            torch.cat((values, scores), 1), torch.cat((ids, part.expand(b, -1)), 1), k
        )
    return values, ids


@dataclass(frozen=True)
class InterestSnapshot:
    vectors: torch.Tensor
    as_of: int
    version: str


def fuse(snapshot, short, *, version, short_start, beta):
    """Eq. 14 with an explicit serving weight and an exclusive cache boundary."""
    if version != snapshot.version or short_start < snapshot.as_of:
        raise ValueError("model version mismatch or overlapping time ranges")
    if short.shape != snapshot.vectors.shape or not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("incompatible interest shapes or invalid beta")
    return beta * short + (1 - beta) * snapshot.vectors.detach()


class BeamIndex:
    """Small-catalog, deterministic hierarchy with Euclidean links and neural re-scoring."""

    @torch.no_grad()
    def __init__(self, model, neighbors=8, block_size=256):
        if neighbors < 1 or block_size < 1:
            raise ValueError("neighbors and block_size must be positive")
        self.temperature = model.cfg.temperature
        self.vectors = model.embed(
            torch.arange(1, model.catalog_size + 1, device=model.queries.device)
        ).detach()
        ids = torch.arange(model.catalog_size, device=self.vectors.device)
        self.layers = []
        while True:
            graph = {}
            for part in ids.split(block_size):
                distances = torch.cdist(self.vectors[part], self.vectors[ids])
                distances.masked_fill_(part[:, None] == ids, torch.inf)
                nearest = distances.argsort(dim=1, stable=True)[:, : min(neighbors, len(ids) - 1)]
                graph.update({int(i): row.tolist() for i, row in zip(part, ids[nearest])})
            self.layers.append(graph)
            if len(ids) <= neighbors + 1:
                break
            ids = ids[::2]

    @torch.no_grad()
    def search(self, interests, k, beam=16, rounds=2):
        if k < 1 or beam < k or rounds < 1:
            raise ValueError("require beam >= k > 0 and positive rounds")
        outputs = []
        for query in interests:
            anchors = list(self.layers[-1])
            for layer in reversed(self.layers):
                for _ in range(rounds):
                    pool = sorted(set(anchors).union(*(layer[i] for i in anchors)))
                    # Sparse or disconnected layers can otherwise return fewer than k.
                    if len(pool) < min(k, len(layer)):
                        pool = sorted(set(pool).union(list(layer)[:k]))
                    ids = torch.tensor(pool, device=query.device)
                    scores, _ = candidate_scores(query[None], self.vectors[ids], self.temperature)
                    values, kept = best(scores[0], ids, beam)
                    anchors = kept.tolist()
            outputs.append((values[:k], kept[:k] + 1))
        return tuple(torch.stack(part) for part in zip(*outputs))
