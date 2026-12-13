import gzip
import json
import random

import pytest

from muser.data import (
    TrainingPrefixes,
    boundaries,
    convert_amazon,
    holdout,
    load_events,
    load_semantics,
    negatives_for,
    records,
    train_core,
    write_rows,
)


def test_core_prunes_to_fixed_point_without_using_holdout():
    rows = {
        "a": [(1, "a"), (2, "b"), (3, "c")],
        "b": [(1, "a"), (2, "b")],
        "c": [(1, "c"), (2, "d"), (9, "a")],
        "d": [(1, "d"), (9, "b")],
    }
    assert train_core(rows, 5, 2) == ({"a", "b"}, ["a", "b"])


def test_ties_do_not_split_prefix_or_positive_group(cfg):
    rows = {"u": [(1, "a"), (2, "b"), (2, "c"), (2, "d"), (3, "e"), (4, "f")]}
    data = TrainingPrefixes(rows, {"u"}, list("abcdefg"), 4, cfg)
    assert data.offsets == [("u", 0), ("u", 1), ("u", 4)]
    prefix = data.sample(1, random.Random(3))
    assert prefix.history == [1] and prefix.positives == [2, 3, 4]
    assert set(prefix.negatives).isdisjoint(prefix.history + prefix.positives)
    assert data.sample(2, random.Random(5)).positives == [5]


def test_per_window_holdout_includes_unseen_targets(cfg):
    rows = {"u": [(1, "x"), (2, "a"), (3, "b"), (4, "new"), (5, "a"), (6, "x")]}
    assert list(holdout(rows, 4, 6, ["a", "b"], cfg)) == [("u", [1, 2], ["new", "a"])]
    assert list(holdout(rows, 6, None, ["a", "b"], cfg)) == [("u", [1, 2, 1], ["x"])]


def test_global_time_boundaries_and_duplicates(tmp_path):
    path = tmp_path / "events.jsonl"
    rows = [{"user": "u", "item": str(i), "time": i} for i in reversed(range(10))]
    write_rows(path, rows + [rows[-1]])
    seq = load_events(path)
    assert len(seq["u"]) == 10
    assert boundaries(seq) == (7, 8)


def test_uniform_sampling_is_unique_and_respects_exclusions():
    rng = random.Random(2)
    draws = negatives_for(1000, {1, 2, 3}, 50, rng)
    assert len(set(draws)) == 50 and min(draws) > 3 and max(draws) <= 1000
    assert negatives_for(4, {1, 3, 4}, 8, rng) == [2]
    assert negatives_for(2, {1, 2}, 8, rng) == []


def test_amazon_adapter_gzip_strips_unneeded_fields(tmp_path):
    raw, out = tmp_path / "reviews.jsonl.gz", tmp_path / "events.jsonl.gz"
    with gzip.open(raw, "wt") as handle:
        handle.write(
            json.dumps(
                {
                    "user_id": "u",
                    "parent_asin": "a",
                    "timestamp": 1234,
                    "text": "omitted",
                    "rating": 3,
                }
            )
        )
    assert convert_amazon(raw, out) == {"events": 1}
    assert list(records(out)) == [{"user": "u", "item": "a", "time": 1234}]


def test_semantic_alignment_and_missing_features(tmp_path):
    path = tmp_path / "features.jsonl"
    write_rows(path, [{"item": i, "vector": [x]} for i, x in [("b", 2), ("a", 1), ("c", 3)]])
    assert load_semantics(path, ["a", "b"]).flatten().tolist() == [1, 2]
    with pytest.raises(ValueError, match="every training item"):
        load_semantics(path, ["d"])


@pytest.mark.parametrize("field,value", [("time", True), ("time", -1), ("user", ""), ("item", 7)])
def test_bad_input(tmp_path, field, value):
    path = tmp_path / "bad.jsonl"
    write_rows(path, [{"user": "u", "item": "i", "time": 1, field: value}])
    with pytest.raises(ValueError):
        load_events(path)
