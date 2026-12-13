"""Next-K contrastive objective with one common negative set per history."""

import torch
from torch.nn import functional as F


def orthogonality(interests):
    """Eq. 12 uses unnormalized vectors and retains M² in the denominator."""
    gram = interests @ interests.transpose(1, 2)
    diagonal = torch.eye(gram.shape[-1], device=gram.device, dtype=torch.bool)
    return gram.masked_fill(diagonal, 0).square().mean(dim=(1, 2))


def contrastive(interests, positive, negative, pos_mask, neg_mask, temperature):
    """Sum over queries and valid positives. Other positives never enter the denominator."""
    if not pos_mask.any(1).all() or not neg_mask.any(1).all():
        raise ValueError("each row needs at least one positive and negative")
    heads = F.normalize(interests, dim=-1)
    pos = heads @ F.normalize(positive, dim=-1).transpose(1, 2) / temperature
    neg = heads @ F.normalize(negative, dim=-1).transpose(1, 2) / temperature
    log_neg = torch.logsumexp(neg.masked_fill(~neg_mask[:, None], -torch.inf), -1, keepdim=True)
    terms = F.softplus(log_neg - pos)
    return terms.masked_fill(~pos_mask[:, None], 0).sum((1, 2))


def objective(model, history, positives, negatives):
    interests = model(history)
    pred = contrastive(
        interests,
        model.embed(positives),
        model.embed(negatives),
        positives != 0,
        negatives != 0,
        model.cfg.temperature,
    )
    orth = orthogonality(interests)
    return {
        "prediction": pred.mean(),
        "orthogonality": orth.mean(),
        "loss": (pred + model.cfg.orth_weight * orth).mean(),
    }
