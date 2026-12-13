import math
from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from muser import Config, MuSeR
from muser.model import candidate_scores, compress
from muser.objective import contrastive, objective, orthogonality


def test_recency_windows_and_partial_tails(cfg):
    raw = torch.arange(1, 12, dtype=torch.float).view(1, -1, 1)
    values, valid = compress(raw, torch.ones(1, 11, dtype=torch.bool), cfg)
    assert values.flatten().tolist() == [11, 10, 9 + 8, 7 + 6, 5 + 4 + 3 + 2, 1]
    assert valid.all()


def test_invalid_suffix_and_padding_payload(cfg):
    x = torch.tensor([[[1.0], [2.0], [3.0], [999.0]]])
    values, valid = compress(x, torch.tensor([[True, True, True, False]]), cfg)
    assert values[valid].flatten().tolist() == [3, 2, 1]
    with pytest.raises(ValueError, match="right padded"):
        compress(x, torch.tensor([[True, False, True, False]]), cfg)


def test_attention_mask_and_batch_invariance(model):
    first = torch.tensor([[3, 4, 5]])
    mixed = torch.tensor([[3, 4, 5, 0, 0, 0, 0, 0], [4, 5, 3, 2, 1, 6, 7, 8]])
    heads, attention = model(mixed, return_attention=True)
    torch.testing.assert_close(heads[0], model(first)[0], atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(attention.sum(-1), torch.ones(2, 3))
    assert attention[0, :, 3:].count_nonzero() == 0


def test_empty_history_backward_and_cold_row(model):
    cold = model(torch.empty(1, 0, dtype=torch.long))
    mixed = model(torch.tensor([[0, 0, 0], [1, 2, 3]]))
    torch.testing.assert_close(cold[0], mixed[0], atol=2e-6, rtol=1e-5)
    mixed[..., 0].sum().backward()
    assert torch.isfinite(model.cold.grad).all() and model.cold.grad.abs().sum() > 0


def test_temporal_scale_without_full_attention():
    cfg = Config(max_history=100000, recent=800, middle_end=2000)
    values = torch.ones(1, 100000, 1)
    out, mask = compress(values, torch.ones(1, 100000, dtype=torch.bool), cfg)
    assert mask.sum().item() == 800 + 75 + math.ceil(98000 / 64)
    assert out.sum().item() == 100000


def test_query_attention_matches_eq9(model):
    saved = []
    hook = model.encoder.register_forward_hook(lambda module, args, output: saved.append(output))
    out = model(torch.tensor([[1, 2, 3, 4, 5]]))
    hook.remove()
    h = saved[0][0]
    manual = torch.stack([(q @ h.T / math.sqrt(h.shape[1])).softmax(0) @ h for q in model.queries])
    torch.testing.assert_close(out[0], manual)


def test_candidate_mixture_matches_eq10():
    heads = torch.tensor([[[2.0, 0.0], [0.0, 1.0]]])
    candidates = torch.eye(2)
    scores, alpha = candidate_scores(heads, candidates, 0.5)
    expected = torch.tensor([2.0, 0.0]).softmax(0)
    torch.testing.assert_close(alpha[0, 0], expected)
    torch.testing.assert_close(alpha[0, 1], expected.flip(0))
    torch.testing.assert_close(
        scores[0, 0], F.normalize(expected * torch.tensor([2.0, 1.0]), dim=0)[0]
    )


def test_separate_denominator_for_each_positive():
    heads = torch.tensor([[[1.0, 0.0]]], requires_grad=True)
    pos = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]])
    neg = torch.tensor([[[-1.0, 0.0], [1.0, 0.0]]])
    loss = contrastive(
        heads, pos, neg, torch.tensor([[True, True, False]]), torch.tensor([[True, False]]), 1.0
    )
    expected = math.log1p(math.exp(-2)) + math.log1p(math.exp(-1))
    assert loss.item() == pytest.approx(expected, rel=1e-6)
    loss.sum().backward()
    assert torch.isfinite(heads.grad).all()


def test_orthogonality_uses_raw_off_diagonals():
    x = torch.tensor([[[2.0, 0.0], [3.0, 0.0]]])
    assert orthogonality(x).item() == 18
    assert orthogonality(x[:, :1]).item() == 0
    assert orthogonality(torch.eye(3)[None]).item() == 0


def test_training_gradient_reaches_semantics_and_queries(model):
    losses = objective(
        model,
        torch.tensor([[1, 2, 3], [4, 5, 0]]),
        torch.tensor([[6, 7], [8, 0]]),
        torch.tensor([[9, 10], [11, 12]]),
    )
    losses["loss"].backward()
    for p in (model.item_ids.weight, model.queries, model.semantic_map.weight, model.fusion):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert model.item_ids.weight.grad[0].count_nonzero() == 0
    assert not model.semantics.requires_grad


def test_id_only_and_disabled_compression(cfg):
    cfg = replace(cfg, interests=1, middle_stride=1, early_stride=1)
    model = MuSeR(10, cfg)
    heads, attention = model(torch.arange(1, 11).view(1, -1), return_attention=True)
    assert heads.shape == (1, 1, cfg.width) and attention.shape[-1] == 10
    assert model.embed(torch.tensor([0])).count_nonzero() == 0


@pytest.mark.parametrize(
    "change",
    [
        {"heads": 5},
        {"temperature": 0},
        {"middle_stride": 0},
        {"recent": 9, "middle_end": 2},
        {"interests": -1},
    ],
)
def test_config_validation(cfg, change):
    with pytest.raises(ValueError):
        replace(cfg, **change)
