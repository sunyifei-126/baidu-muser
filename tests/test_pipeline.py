import json
import os
import subprocess
import sys

import pytest
import torch

from muser.data import records, synthetic, write_rows
from muser.pipeline import evaluate, fit, load, predict


@pytest.mark.parametrize("use_features", [True, False])
def test_training_checkpoint_and_unseen_history(cfg, tmp_path, use_features):
    synthetic(tmp_path)
    events = tmp_path / "events.jsonl"
    target = tmp_path / "model.pt"
    features = tmp_path / "features.jsonl" if use_features else None
    result = fit(events, target, cfg, epochs=1, features=features)
    assert result["steps"] > 0
    model, catalog, _ = load(target)
    hist = torch.tensor([[1, 3, 5]])
    restored, other, _ = load(target)
    assert model.cfg == cfg and catalog == other
    torch.testing.assert_close(model(hist), restored(hist))
    query = tmp_path / "q.jsonl"
    output = tmp_path / "out.jsonl"
    write_rows(query, [{"query": "one", "history": ["new", catalog[0]]}])
    assert predict(target, query, output, k=4)["unknown_history_items"] == 1
    recs = list(records(output))[0]["recommendations"]
    assert len(recs) == 4 and sum(recs[0]["interest_weights"]) == pytest.approx(1)
    report = evaluate(target, events, k=5)
    assert report["queries"] == 20 and 0 <= report["recall"] <= 1
    with events.open("a") as f:
        f.write(json.dumps({"user": "new", "item": "x", "time": 0}) + "\n")
    with pytest.raises(ValueError, match="partition"):
        evaluate(target, events)


def test_cli_runs_from_outside_repository(tmp_path):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-m", "muser.cli", "demo", "--output", "out", "--epochs", "1"]
    result = subprocess.run(
        cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=True, timeout=90
    )
    assert json.loads(result.stdout)["test"]["queries"] == 20
    assert len(list(records(tmp_path / "out/predictions.jsonl"))) == 2
