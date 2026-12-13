# Data contract

All files use one JSON object per line in UTF-8. A `.gz` suffix selects gzip. Supply a common integer time unit throughout a dataset.

| Input | Example row |
| --- | --- |
| Events | `{"user":"u1","item":"a","time":1700000000}` |
| Optional features | `{"item":"a","vector":[0.3,0.5,-0.2]}` |
| Prediction queries | `{"query":"visit-1","history":["a","b","a"]}` |

IDs are nonempty strings and times are nonnegative integers. Each event is one implicit interaction. Exact duplicate triples collapse. Events are ordered by time with item ID as a deterministic tie break. Prediction queries contain only events already known to the caller, oldest first. Query IDs must be unique in a file. The caller supplies the feature snapshot and is responsible for ensuring it was available at scoring time.

## Partitions and targets

1. Split the sorted **distinct timestamps** at approximately 70% and 80%, with at least one timestamp in each partition. Training, validation and test are disjoint in time. This is a global split, so event counts can differ from those proportions.
2. Compute an iterative k-core on distinct training user–item edges. Remove users and items with degree below `--core` until stable. The default is 1. Training item IDs are sorted and assigned indices starting at one. Zero is reserved for padding.
3. Form one training sample at every `train_stride`-th timestamp group for each eligible user, including the first empty prefix. Keep the latest `max_history` eligible historical events. The target set contains the next `next_k` distinct items within training. Include all items tied at the target boundary, even when this exceeds K. A final prefix may have fewer targets.
4. Sample unique negatives uniformly from the training catalog, excluding all retained prefix items and all targets of this sample. Use all eligible negatives when the pool is small. Count and skip prefixes with an empty pool. Training fails if no usable prefix remains.
5. At evaluation, use one query per active user at the start of the chosen window. Test histories may include validation events. Targets come only from that window. Unknown history items are omitted, and unknown targets count as misses. A user with no known history receives the cold token. Previously seen items remain eligible because repeat interactions are valid.

The checkpoint stores cutoffs, a training partition fingerprint, sorted item IDs, configuration, model parameters and any frozen feature table. Evaluation requires the original training partition. Prediction needs only the checkpoint and a query file. A feature row is required for every training item in content mode. Extra rows are ignored. Vectors must have one common positive width and finite values. Fit any preprocessing only on training data.

## Amazon Reviews 2023

Use the [McAuley Lab dataset page](https://amazon-reviews-2023.github.io/) to obtain a raw category review JSONL file under its applicable terms. The paper considers Musical Instruments, Industrial and Scientific, and Video Games. Keep downloaded files and generated artifacts outside the source tree or in ignored directories. The example below assumes the local review file has been named `data/reviews.jsonl.gz`.

```bash
muser amazon --reviews data/reviews.jsonl.gz --output outputs/amazon.jsonl.gz
muser train --events outputs/amazon.jsonl.gz --core 5 --config examples/paper.json --epochs 2 --output outputs/amazon.pt
muser evaluate --checkpoint outputs/amazon.pt --events outputs/amazon.jsonl.gz --split validation --k 10
muser evaluate --checkpoint outputs/amazon.pt --events outputs/amazon.jsonl.gz --split test --k 10
```

The streaming converter keeps only `user_id`, `parent_asin` and `timestamp`. All reviews count as interactions regardless of star rating. No review text or item metadata is embedded automatically. If content vectors are available, align them by parent ASIN and pass `--features` to training. The converter streams records, while training and evaluation keep user sequences in memory. Begin with a manageable subset on a CPU. A small subset may have an empty 5-core.

The original preprocessing description leaves the split unit and detailed target construction open. The project filters only the training graph to protect the evaluation boundary and explicitly counts unseen targets. These decisions affect comparability with published results.

The dataset is described by Hou et al. in [Bridging Language and Items for Retrieval and Recommendation](https://arxiv.org/abs/2403.03952), 2024. The repository distributes code and a synthetic generator. Obtain the external data directly from its publisher.
