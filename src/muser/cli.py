import argparse
import json
from pathlib import Path

import torch

from .config import Config
from .data import convert_amazon, synthetic
from .pipeline import demo, evaluate, fit, predict


def main():
    parser = argparse.ArgumentParser(description="MuSeR multi-interest sequence retrieval")
    parser.add_argument("--threads", type=int, default=1)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "generate", "amazon", "train", "evaluate", "predict"):
        p = commands.add_parser(name)
        if name != "evaluate":
            p.add_argument("--output", required=True)
        if name in ("demo", "generate", "train"):
            p.add_argument("--seed", type=int, default=17)
        if name in ("demo", "train"):
            p.add_argument("--epochs", type=int, default=2)
        if name == "amazon":
            p.add_argument("--reviews", required=True, help="Amazon Reviews 2023 JSONL or JSONL.gz")
        if name in ("train", "evaluate"):
            p.add_argument("--events", required=True)
        if name == "train":
            p.add_argument("--config", help="JSON object overriding Config defaults")
            p.add_argument("--features", help="Precomputed item vectors in JSONL")
            p.add_argument(
                "--core", type=int, default=1, help="Minimum distinct training neighbors"
            )
        if name in ("evaluate", "predict"):
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--k", type=int, default=10)
            p.add_argument("--mode", choices=("exact", "beam"), default="exact")
            p.add_argument("--beam", type=int, default=32)
            p.add_argument("--chunk-size", type=int, default=1024)
        if name == "predict":
            p.add_argument("--queries", required=True)
        if name == "evaluate":
            p.add_argument("--split", choices=("validation", "test"), default="test")
    args = vars(parser.parse_args())
    if args["threads"] < 1:
        parser.error("threads must be positive")
    torch.set_num_threads(args.pop("threads"))
    command = args.pop("command")
    try:
        if command in ("demo", "generate"):
            fn = demo if command == "demo" else synthetic
            result = fn(args.pop("output"), **args)
        elif command == "amazon":
            result = convert_amazon(args["reviews"], args["output"])
        elif command == "train":
            path = args.pop("config")
            cfg = Config(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else Config()
            result = fit(cfg=cfg, **args)
        elif command == "predict":
            result = predict(**args)
        else:
            result = evaluate(**args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
