"""Chronological partitions, training-only catalogs, and next-K prefixes."""

import gzip
import json
import math
import random
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence


def records(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"expected an object at line {number}")
            yield row


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def key(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("IDs must be nonempty strings")
    return value


def stamp(value):
    if type(value) is not int or value < 0:
        raise ValueError("timestamps must be nonnegative integers")
    return value


def convert_amazon(source, output):
    """Stream only the three fields required by the implicit feedback task."""
    if Path(source).resolve() == Path(output).resolve():
        raise ValueError("select a separate output file")
    count = 0

    def converted():
        nonlocal count
        for row in records(source):
            count += 1
            yield {
                "user": key(row["user_id"]),
                "item": key(row["parent_asin"]),
                "time": stamp(row["timestamp"]),
            }

    write_rows(output, converted())
    if not count:
        raise ValueError("no reviews in source")
    return {"events": count}


def synthetic(directory, seed=17):
    """Generate two alternating affinities per user and a local feature table."""
    directory = Path(directory)
    rng = random.Random(seed)
    items = [f"sku-{i:03d}" for i in range(72)]
    features = [
        {"item": item, "vector": [float(i // 12 == j) for j in range(6)]}
        for i, item in enumerate(items)
    ]
    events = []
    for t in range(72):
        for u in range(20):
            category = (u + 2 * ((t // 6) % 2)) % 6
            if rng.random() < 0.12:
                category = rng.randrange(6)
            item = items[category * 12 + rng.randrange(12)]
            events.append({"user": f"u{u:02d}", "item": item, "time": 1000 + t})
    write_rows(directory / "events.jsonl", events)
    write_rows(directory / "features.jsonl", features)
    write_rows(
        directory / "queries.jsonl",
        [
            {"query": "returning", "history": [e["item"] for e in events if e["user"] == "u00"]},
            {"query": "cold", "history": []},
        ],
    )
    return {"users": 20, "events": len(events), "items": len(items)}


def load_events(path):
    histories = defaultdict(list)
    for row in records(path):
        histories[key(row["user"])].append((stamp(row["time"]), key(row["item"])))
    if not histories:
        raise ValueError("empty event file")
    return {user: sorted(set(events)) for user, events in sorted(histories.items())}


def boundaries(histories):
    times = sorted({t for events in histories.values() for t, _ in events})
    if len(times) < 3:
        raise ValueError("need at least three distinct timestamps")
    first = min(len(times) - 2, max(1, int(0.7 * len(times))))
    second = min(len(times) - 1, max(first + 1, int(0.8 * len(times))))
    return times[first], times[second]


def train_core(histories, before, k):
    """Iterative k-core on distinct training edges. No holdout labels participate."""
    if type(k) is not int or k < 1:
        raise ValueError("core must be positive")
    edges = {u: {i for t, i in seq if t < before} for u, seq in histories.items()}
    while True:
        users = {u: items for u, items in edges.items() if len(items) >= k}
        counts = defaultdict(int)
        for items in users.values():
            for i in items:
                counts[i] += 1
        catalog = {i for i, n in counts.items() if n >= k}
        if not catalog:
            raise ValueError("no items survive training core filtering")
        if len(users) == len(edges) and len(catalog) == len(counts):
            return set(users), sorted(catalog)
        edges = {u: items & catalog for u, items in users.items()}


def load_semantics(path, catalog):
    if path is None:
        return None
    selected = {}
    wanted = set(catalog)
    width = None
    for row in records(path):
        item = key(row["item"])
        if item not in wanted:
            continue
        vector = row["vector"]
        if (
            not isinstance(vector, list)
            or not vector
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector)
        ):
            raise ValueError("expected a finite, nonempty feature vector")
        if item in selected or (width is not None and len(vector) != width):
            raise ValueError("duplicate item or inconsistent feature width")
        selected[item] = vector
        width = len(vector)
    if len(selected) != len(catalog):
        raise ValueError("provide a vector for every training item, or omit --features")
    return torch.tensor([selected[i] for i in catalog], dtype=torch.float32)


def negatives_for(size, excluded, count, rng):
    """Uniform without replacement. Fall back to enumeration for dense exclusions."""
    available = size - len(excluded)
    n = min(count, available)
    if n <= 0:
        return []
    if available < 3 * n or 2 * available < size:
        return rng.sample([i for i in range(1, size + 1) if i not in excluded], n)
    result = set()
    while len(result) < n:
        draw = rng.randint(1, size)
        if draw not in excluded:
            result.add(draw)
    return sorted(result)


@dataclass(frozen=True)
class Prefix:
    history: list[int]
    positives: list[int]
    negatives: list[int]


def next_distinct(events, start, stop, k):
    """Keep the entire timestamp group that reaches K distinct items."""
    items = {}
    for pos in range(start, stop):
        t, item = events[pos]
        items[item] = None
        if len(items) >= k and (pos + 1 == stop or events[pos + 1][0] != t):
            break
    return list(items)


class TrainingPrefixes:
    """Store one sequence per user plus offsets. Prefixes are sliced on demand."""

    def __init__(self, histories, users, catalog, before, cfg):
        self.cfg = cfg
        self.size = len(catalog)
        mapping = {item: i + 1 for i, item in enumerate(catalog)}
        self.sequences = {}
        self.offsets = []
        for user in sorted(users):
            seq = [
                (t, mapping[item]) for t, item in histories[user] if t < before and item in mapping
            ]
            self.sequences[user] = seq
            starts = [j for j, (t, _) in enumerate(seq) if j == 0 or seq[j - 1][0] != t]
            self.offsets.extend((user, j) for j in starts[:: cfg.train_stride])

    def sample(self, index, rng):
        user, start = self.offsets[index]
        seq = self.sequences[user]
        recent = seq[max(0, start - self.cfg.max_history) : start]
        history = [item for _, item in recent]
        positive = next_distinct(seq, start, len(seq), self.cfg.next_k)
        excluded = set(history).union(positive)
        negative = negatives_for(self.size, excluded, self.cfg.negatives, rng)
        return Prefix(history, positive, negative)


def padded(sequences):
    if not sequences:
        raise ValueError("empty batch")
    return pad_sequence(
        [torch.tensor(seq, dtype=torch.long) for seq in sequences], batch_first=True
    )


def batch_prefixes(rows):
    return tuple(
        padded([getattr(row, field) for row in rows])
        for field in ("history", "positives", "negatives")
    )


def holdout(histories, start, stop, catalog, cfg):
    """One query per active user, evaluated at the beginning of the window."""
    mapping = {item: idx + 1 for idx, item in enumerate(catalog)}
    for user, seq in sorted(histories.items()):
        left = bisect_left(seq, (start,))
        right = bisect_left(seq, (stop,)) if stop is not None else len(seq)
        if left == right:
            continue
        history = [mapping[i] for _, i in seq[:left] if i in mapping]
        targets = next_distinct(seq, left, right, cfg.next_k)
        yield user, history[-cfg.max_history :], targets
