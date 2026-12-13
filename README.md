# MuSeR · Multi-interest retrieval for long sequences

[中文](README.zh-CN.md) · [Paper](https://arxiv.org/abs/2609.23677)

This PyTorch project turns an ordered interaction history into multiple interest vectors, then scores each candidate with a different mixture of those interests. It implements [MuSeR: Scalable Long-sequence Recommendation with Multi-interest Modeling](https://arxiv.org/abs/2609.23677) by Yongkang Fu et al.

[Method and shapes](docs/method.md) · [Data and Amazon adapter](docs/data.md) · [Experiments](docs/experiments.md) · [Validation](docs/validation.md)

## What's included

- A three-scale history encoder keeps recent actions intact and pools older events in wider windows.
- Learned queries extract multiple interests. A candidate-specific gate selects their mixture, and each result includes the mixture weights.
- Training combines next-K contrastive prediction with an off-diagonal Gram penalty. Optional content vectors share the item space with ID embeddings.
- Exact retrieval scans the catalog in bounded chunks. A local graph index supports approximate beam search. The Python API also blends cached and recent interests.
- The CLI converts Amazon Reviews 2023 records, fits a training-only catalog, saves a checkpoint, and evaluates Recall, NDCG, MRR, hit rate and coverage.

## Run a complete example

Use Python 3.11 or newer. The demo runs on CPU and generates its inputs locally.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
muser demo --output outputs/demo
```

Open `outputs/demo/predictions.jsonl` to inspect the top ten results for a returning user and an empty history. The directory also contains the input events, feature table, query file, checkpoint and `metrics.json`. The demo uses 20 synthetic users with alternating interests across six categories. Each user's history is ordered from oldest to newest.

For an individual query, write this line to `outputs/query.jsonl`.

```json
{"query":"visit-1","history":["sku-012","sku-014","sku-031","sku-032"]}
```

```bash
muser predict --checkpoint outputs/demo/model.pt --queries outputs/query.jsonl --k 5 --output outputs/top5.jsonl
```

Each output line contains the query ID, the number of retained events and a sorted `recommendations` list. This is the first recommendation from the recorded demo's returning-user query, rounded to four decimal places.

```json
{"item":"sku-032","score":0.3721,"interest_weights":[0.2504,0.2170,0.2606,0.2720]}
```

The score is cosine similarity after mixing. The weights sum to one across interests for **this item**. Compare two candidates in the same query to see how their mixtures change.

## Follow an event through the model

Consider eleven interactions labeled 1 to 11 in time order. With two full-resolution events, a middle boundary at six and pooling strides of two and four, the six resulting tokens are shown below. Each bracket represents a sum of item vectors.

```text
recent          middle                 early
[11] [10]       [9,8] [7,6]            [5,4,3,2] [1]
    └───────────────┬──────────────────────┘
           positions + Transformer
                    ↓
           M learned query vectors
                    ↓
          candidate-specific mixture → top K
```

The final partial window keeps event 1. Run `python examples/inspect_history.py` to print query attention, candidate weights and a cached-interest fusion example.

## Train and evaluate separately

```bash
muser generate --output outputs/data
muser train --events outputs/data/events.jsonl --features outputs/data/features.jsonl --epochs 2 --output outputs/model.pt
muser evaluate --checkpoint outputs/model.pt --events outputs/data/events.jsonl --split validation --k 10
muser evaluate --checkpoint outputs/model.pt --events outputs/data/events.jsonl --split test --k 10
muser evaluate --checkpoint outputs/model.pt --events outputs/data/events.jsonl --mode beam --beam 16 --k 10
```

Drop `--features` for the ID-only path. The [data guide](docs/data.md) explains the timestamp split, training-only k-core, negative sampling, treatment of unknown items and public-data conversion. The [experiment guide](docs/experiments.md) gives controlled comparisons for compression, interest count, semantics and search.

## Implementation scope

[Equations 2–13](https://arxiv.org/html/2609.23677v1) map to the encoder, interest selection, feature fusion and training objective. Equation 14 is exposed as a cache-fusion function. The paper leaves some serving and preprocessing details open. This project uses sum pooling, an explicit cosine score after interest mixing, and deterministic graph levels. ID and precomputed content vectors are supported. The artificial features are category indicators. Text distillation, production multi-objective scoring and distributed cache management remain outside this implementation.

The default configuration uses width 32 and four queries. [paper.json](examples/paper.json) carries the reported backbone settings and the public history limit of 50. [long.json](examples/long.json) enables up to 100,000 interactions with a compact encoder. These settings exercise different regimes. See [the method guide](docs/method.md) for the resulting token counts and memory costs.

| Start here | What to inspect |
| --- | --- |
| [data.py](src/muser/data.py) | Time groups, vocabulary, next-K targets and sampled negatives |
| [model.py](src/muser/model.py) | Recency windows, padding, item fusion, queries and candidate gates |
| [objective.py](src/muser/objective.py) | Per-positive denominators and orthogonality |
| [retrieval.py](src/muser/retrieval.py) | Exact search, graph search and snapshot fusion |
| [pipeline.py](src/muser/pipeline.py) | Training, checkpoint contract, prediction and evaluation |

```bash
ruff check src tests examples
python -m pytest -q
python -m build
```

Project code is distributed under the [MIT license](LICENSE). The [citation file](CITATION.cff) includes the paper reference.
