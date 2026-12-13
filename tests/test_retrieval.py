import math

import pytest
import torch

from muser.metrics import metrics
from muser.retrieval import BeamIndex, InterestSnapshot, exact, fuse


def test_chunked_search_matches_exhaustive_search(model):
    heads = model(torch.tensor([[2, 4], [4, 6]]))
    scores, ids = exact(model, heads, 9, chunk_size=4)
    expected = model.score(heads, torch.arange(1, 31))[0]
    values, indices = expected.sort(descending=True)
    torch.testing.assert_close(scores, values[:, :9])
    assert torch.equal(ids, indices[:, :9] + 1)


def test_tie_order_and_catalog_cap(model):
    with torch.no_grad():
        model.id_map.weight.zero_()
        model.semantic_map.weight.zero_()
    _, ids = exact(model, model(torch.tensor([[1, 2]])), 60, chunk_size=7)
    assert ids[0].tolist() == list(range(1, 31))


def test_beam_unique_sorted_and_exact_rescored(model):
    query = model(torch.tensor([[3, 2], [5, 4]]))
    graph = BeamIndex(model, neighbors=2, block_size=7)
    scores, indices = graph.search(query, 8, beam=9)
    assert indices.shape == (2, 8)
    assert all(len(set(row)) == 8 for row in indices.tolist())
    assert (scores[:, 1:] <= scores[:, :-1]).all()
    torch.testing.assert_close(scores, model.score(query, indices)[0])
    with pytest.raises(ValueError):
        graph.search(query, 10, beam=2)


def test_beam_recovers_full_catalog_when_all_items_requested(model):
    query = model(torch.tensor([[1, 2, 3]]))
    graph = BeamIndex(model, neighbors=3)
    values, ids = graph.search(query, 30, beam=30)
    expected, full = exact(model, query, 30)
    torch.testing.assert_close(values, expected)
    assert torch.equal(ids, full)


def test_fusion_contract_and_gradient():
    long = torch.ones(1, 2, 3, requires_grad=True)
    short = torch.zeros(1, 2, 3, requires_grad=True)
    stored = InterestSnapshot(long, 100, "v1")
    result = fuse(stored, short, version="v1", short_start=100, beta=0.25)
    torch.testing.assert_close(result, torch.full_like(result, 0.75))
    result.sum().backward()
    assert long.grad is None
    torch.testing.assert_close(short.grad, torch.full_like(short, 0.25))
    for version, start, beta in [("v2", 100, 0.2), ("v1", 99, 0.2), ("v1", 100, 2)]:
        with pytest.raises(ValueError):
            fuse(stored, short, version=version, short_start=start, beta=beta)


def test_metrics_unknown_items_count_as_misses():
    result = metrics([["a", "b"]], [["b", "c"]], ["a", "b"], 2)
    assert result["recall"] == 0.5 and result["mrr"] == 0.5
    assert result["ndcg"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert result["unseen_targets"] == 1 and result["coverage"] == 1
    with pytest.raises(ValueError):
        metrics([["a", "a"]], [["a"]], ["a", "b"], 2)
