"""CPU training, checkpoint loading, retrieval, and chronological evaluation."""

import hashlib
import json
import math
import random
from pathlib import Path

import torch

from .config import Config
from .data import (
    TrainingPrefixes,
    batch_prefixes,
    boundaries,
    holdout,
    key,
    load_events,
    load_semantics,
    padded,
    records,
    synthetic,
    train_core,
    write_rows,
)
from .metrics import metrics
from .model import MuSeR
from .objective import objective
from .retrieval import BeamIndex, exact


def training_signature(histories, before):
    digest = hashlib.sha256()
    for user, events in sorted(histories.items()):
        for t, item in events:
            if t >= before:
                break
            digest.update(json.dumps([user, t, item], ensure_ascii=True).encode() + b"\n")
    return digest.hexdigest()


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("format") != 1:
        raise ValueError("unsupported checkpoint format")
    cfg = Config(**state["config"])
    catalog = state["catalog"]
    if not catalog or sorted(set(catalog)) != catalog:
        raise ValueError("corrupt catalog")
    model = MuSeR(len(catalog), cfg, state["weights"]["semantics"][1:])
    model.load_state_dict(state["weights"], strict=True)
    model.eval()
    return model, catalog, state


def lr_scale(step, total, warmup):
    if step <= warmup:
        return step / warmup
    progress = (step - warmup - 1) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def fit(events, output, cfg=None, *, features=None, core=1, epochs=2, seed=17):
    if type(epochs) is not int or epochs < 1:
        raise ValueError("epochs must be positive")
    cfg = cfg or Config()
    histories = load_events(events)
    validation, test = boundaries(histories)
    users, catalog = train_core(histories, validation, core)
    data = TrainingPrefixes(histories, users, catalog, validation, cfg)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = MuSeR(len(catalog), cfg, load_semantics(features, catalog))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    order = list(range(len(data.offsets)))
    total = math.ceil(len(order) / cfg.batch_size) * epochs
    step, skipped = 0, 0
    epoch_losses = []
    for _ in range(epochs):
        rng.shuffle(order)
        seen, loss_sum = 0, 0.0
        for offset in range(0, len(order), cfg.batch_size):
            rows = [data.sample(i, rng) for i in order[offset : offset + cfg.batch_size]]
            skipped += sum(not row.negatives for row in rows)
            rows = [row for row in rows if row.negatives]
            if not rows:
                continue
            step += 1
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * lr_scale(step, total, cfg.warmup)
            optimizer.zero_grad(set_to_none=True)
            losses = objective(model, *batch_prefixes(rows))
            if not torch.isfinite(losses["loss"]):
                raise FloatingPointError("non-finite objective")
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            seen += len(rows)
            loss_sum += losses["loss"].item() * len(rows)
        if not seen:
            raise ValueError("no training prefix has an eligible negative")
        epoch_losses.append(loss_sum / seen)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": 1,
            "weights": model.state_dict(),
            "config": cfg.as_dict(),
            "catalog": catalog,
            "validation": validation,
            "test": test,
            "seed": seed,
            "core": core,
            "epochs": epochs,
            "signature": training_signature(histories, validation),
        },
        output,
    )
    return {
        "items": len(catalog),
        "train_users": len(users),
        "steps": step,
        "skipped": skipped,
        "epoch_loss": epoch_losses,
        "validation_start": validation,
        "test_start": test,
    }


@torch.no_grad()
def retrieve(model, catalog, queries, *, k=10, mode="exact", chunk_size=1024, beam=32):
    if mode not in ("exact", "beam"):
        raise ValueError("mode must be exact or beam")
    index = BeamIndex(model) if mode == "beam" else None
    for start in range(0, len(queries), model.cfg.batch_size):
        batch = queries[start : start + model.cfg.batch_size]
        interests = model(padded([history for _, history in batch]))
        if index is None:
            scores, ids = exact(model, interests, k, chunk_size)
        else:
            scores, ids = index.search(interests, k, beam)
        _, weights = model.score(interests, ids)
        for (query, history), row, values, mixes in zip(
            batch, ids.tolist(), scores.tolist(), weights.tolist()
        ):
            yield {
                "query": query,
                "history_length": len(history),
                "recommendations": [
                    {"item": catalog[i - 1], "score": score, "interest_weights": alpha}
                    for i, score, alpha in zip(row, values, mixes)
                ],
            }


def predict(checkpoint, queries, output, **options):
    model, catalog, _ = load(checkpoint)
    mapping = {i: idx + 1 for idx, i in enumerate(catalog)}
    inputs = []
    seen = set()
    unknown = 0
    for row in records(queries):
        qid = key(row["query"])
        if qid in seen or not isinstance(row["history"], list):
            raise ValueError("provide unique queries with list histories")
        seen.add(qid)
        ids = [mapping.get(key(item)) for item in row["history"]]
        unknown += ids.count(None)
        inputs.append((qid, [i for i in ids if i is not None][-model.cfg.max_history :]))
    if not inputs:
        raise ValueError("empty query file")
    write_rows(output, retrieve(model, catalog, inputs, **options))
    return {"queries": len(inputs), "unknown_history_items": unknown}


def evaluate(checkpoint, events, *, split="test", k=10, **options):
    model, catalog, state = load(checkpoint)
    histories = load_events(events)
    if training_signature(histories, state["validation"]) != state["signature"]:
        raise ValueError("training partition differs from checkpoint")
    if split not in ("validation", "test"):
        raise ValueError("split must be validation or test")
    start, stop = (
        (state["validation"], state["test"]) if split == "validation" else (state["test"], None)
    )
    rows = list(holdout(histories, start, stop, catalog, model.cfg))
    if not rows:
        raise ValueError("no queries in evaluation window")
    outputs = retrieve(model, catalog, [(u, h) for u, h, _ in rows], k=k, **options)
    rankings = [[rec["item"] for rec in row["recommendations"]] for row in outputs]
    return metrics(rankings, [targets for _, _, targets in rows], catalog, k)


def demo(directory, *, epochs=2, seed=17):
    directory = Path(directory)
    generated = synthetic(directory, seed)
    events, checkpoint = directory / "events.jsonl", directory / "model.pt"
    report = {
        "data": generated,
        "fit": fit(
            events, checkpoint, features=directory / "features.jsonl", epochs=epochs, seed=seed
        ),
    }
    report["validation"] = evaluate(checkpoint, events, split="validation")
    report["test"] = evaluate(checkpoint, events)
    report["predict"] = predict(
        checkpoint, directory / "queries.jsonl", directory / "predictions.jsonl"
    )
    (directory / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report
