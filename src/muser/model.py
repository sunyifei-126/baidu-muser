"""MuSeR equations 2–10. Histories arrive oldest first with right padding."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config


def _sum_windows(x, valid, stride):
    b, length, d = x.shape
    if not length:
        return x, valid
    # A final partial window survives even when length is not divisible by stride.
    stride = min(stride, length)
    extra = (-length) % stride
    x = F.pad(x, (0, 0, 0, extra))
    valid = F.pad(valid, (0, extra))
    return x.reshape(b, -1, stride, d).sum(2), valid.reshape(b, -1, stride).any(2)


def compress(x, valid, cfg):
    """Return newest-first pooled embeddings and a True-for-real mask."""
    if x.ndim != 3 or valid.shape != x.shape[:2] or valid.dtype != torch.bool:
        raise ValueError("expected [B,T,D] values and a boolean [B,T] mask")
    if valid.shape[1] > cfg.max_history:
        raise ValueError("history exceeds max_history")
    if (valid[:, 1:] & ~valid[:, :-1]).any():
        raise ValueError("history must be right padded")
    length = valid.sum(1, keepdim=True)
    offset = torch.arange(x.shape[1], device=x.device)
    index = (length - 1 - offset).clamp_min(0)
    newest = x.gather(1, index.unsqueeze(-1).expand_as(x))
    newest = newest.masked_fill(~valid.unsqueeze(-1), 0)
    split = (slice(0, cfg.recent), slice(cfg.recent, cfg.middle_end), slice(cfg.middle_end, None))
    parts = [
        _sum_windows(newest[:, s], valid[:, s], k)
        for s, k in zip(split, (1, cfg.middle_stride, cfg.early_stride))
    ]
    return torch.cat([v for v, _ in parts], 1), torch.cat([m for _, m in parts], 1)


def sinusoidal(length, width, device):
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, width, 2, device=device) / width)
    angle = torch.arange(length, device=device)[:, None] * freq
    return torch.stack((angle.sin(), angle.cos()), -1).flatten(1)[:, :width]


def candidate_scores(interests, items, temperature):
    """Eq. 10, then cosine between each mixed vector and its candidate."""
    if interests.ndim != 3 or items.ndim not in (2, 3):
        raise ValueError("expected interests [B,M,D] and candidates [C,D] or [B,C,D]")
    similarities = F.normalize(interests, dim=-1) @ F.normalize(items, dim=-1).transpose(-1, -2)
    weights = (similarities / temperature).softmax(dim=1).transpose(1, 2)
    mixed = weights @ interests
    return F.cosine_similarity(mixed, items, dim=-1), weights


class MuSeR(nn.Module):
    def __init__(self, catalog_size: int, config=None, semantics=None):
        super().__init__()
        if type(catalog_size) is not int or catalog_size < 1:
            raise ValueError("catalog must contain items")
        self.cfg = cfg = config or Config()
        self.catalog_size = catalog_size
        self.item_ids = nn.Embedding(catalog_size + 1, cfg.width, padding_idx=0)
        self.id_map = nn.Linear(cfg.width, cfg.width, bias=False)
        nn.init.eye_(self.id_map.weight)
        if semantics is None:
            semantics = torch.empty(catalog_size, 0)
        if (
            semantics.ndim != 2
            or semantics.shape[0] != catalog_size
            or not torch.isfinite(semantics).all()
        ):
            raise ValueError("semantics must be a finite [catalog_size, semantic_width] tensor")
        self.register_buffer("semantics", F.pad(semantics.detach().float().clone(), (0, 0, 1, 0)))
        self.semantic_map = (
            nn.Linear(semantics.shape[1], cfg.width, bias=False) if semantics.shape[1] else None
        )
        self.fusion = (
            nn.Parameter(torch.tensor([0.7, 0.3]).log()) if self.semantic_map is not None else None
        )
        block = nn.TransformerEncoderLayer(
            cfg.width,
            cfg.heads,
            dim_feedforward=4 * cfg.width,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            block, cfg.layers, norm=nn.LayerNorm(cfg.width), enable_nested_tensor=False
        )
        self.queries = nn.Parameter(torch.randn(cfg.interests, cfg.width) * 0.1)
        self.cold = nn.Parameter(torch.randn(cfg.width) * 0.1)

    def embed(self, ids):
        identity = self.id_map(self.item_ids(ids))
        if self.semantic_map is None:
            return identity
        weights = self.fusion.softmax(0)
        return weights[0] * identity + weights[1] * self.semantic_map(self.semantics[ids])

    def forward(self, history, *, return_attention=False):
        if history.ndim != 2 or history.dtype != torch.long or history.shape[0] == 0:
            raise ValueError("history must be a nonempty batch of long integer rows")
        if history.shape[1] == 0:
            history = history.new_zeros(history.shape[0], 1)
        tokens, valid = compress(self.embed(history), history != 0, self.cfg)
        # Cold rows use exactly one trainable token. Nonempty histories get no extra token.
        empty = ~valid.any(1)
        tokens = tokens.clone()
        tokens[empty, 0] = self.cold
        valid = valid.clone()
        valid[empty, 0] = True
        positions = sinusoidal(tokens.shape[1], self.cfg.width, tokens.device).to(tokens)
        hidden = self.encoder(tokens + positions, src_key_padding_mask=~valid)
        logits = self.queries @ hidden.transpose(1, 2) / math.sqrt(self.cfg.width)
        attention = logits.masked_fill(~valid[:, None], -torch.inf).softmax(-1)
        interests = attention @ hidden
        return (interests, attention) if return_attention else interests

    def score(self, interests, item_ids):
        return candidate_scores(interests, self.embed(item_ids), self.cfg.temperature)
