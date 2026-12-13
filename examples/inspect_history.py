"""Inspect pooling, attention, and candidate-specific mixtures on CPU."""

import torch

from muser import Config, MuSeR
from muser.model import compress
from muser.retrieval import InterestSnapshot, fuse

torch.manual_seed(17)
torch.set_num_threads(1)
cfg = Config(recent=3, middle_end=19, max_history=128)
model = MuSeR(80, cfg).eval()
history = torch.arange(1, 81).view(1, -1)
with torch.no_grad():
    tokens, valid = compress(model.embed(history), history.ne(0), cfg)
    heads, attention = model(history, return_attention=True)
    scores, weights = model.score(heads, torch.tensor([2, 7]))
    snapshot = InterestSnapshot(model(history[:, :65]), as_of=65, version="v1")
    blended = fuse(snapshot, model(history[:, 65:]), version="v1", short_start=65, beta=0.3)
    print("Valid pooled tokens", valid.sum().item())
    print("Query attention", attention[0].round(decimals=3))
    print("Candidate mixture weights", weights[0].round(decimals=3))
    print("Cosine scores", scores[0].tolist())
    print("Cached and fresh interest shape", tuple(blended.shape))
