# Controlled comparisons

Generate one event file, keep it fixed and change a single modeling decision per run. Use the same validation window to select settings. Reserve the later test window for the final comparison. The model seed controls initialization and training sampling. For a multi-seed experiment, regenerate no data between runs and vary only `train --seed`.

```bash
muser generate --output outputs/data --seed 17
muser train --events outputs/data/events.jsonl --features outputs/data/features.jsonl --output outputs/full.pt --seed 17
muser train --events outputs/data/events.jsonl --output outputs/id-only.pt --seed 17
muser evaluate --events outputs/data/events.jsonl --checkpoint outputs/full.pt --split validation --k 10
muser evaluate --events outputs/data/events.jsonl --checkpoint outputs/id-only.pt --split validation --k 10
```

A JSON file passed through `--config` overrides default fields. Train each variant from scratch.

| Question | Override or switch | What stays fixed |
| --- | --- | --- |
| What does pooling cost? | `{"middle_stride":1,"early_stride":1}` | Same raw history and embedding width |
| How much does the older prefix add? | `{"max_history":8}` | Recent segment of the compact configuration |
| How useful are multiple queries? | `{"interests":1}` | Backbone and candidate score |
| Does the Gram penalty matter? | `{"orth_weight":0}` | Number of queries and loss denominators |
| Do content features help? | Omit `--features` | Training catalog, raw events and split |
| Does graph search change recall? | `evaluate --mode beam --beam 16` | Same fitted checkpoint and K |

`examples/ablation.json` combines one interest and no compression as a simple joint baseline. Use the individual changes above to attribute differences. Exact and graph retrieval both report relevance against held-out items. To measure search fidelity separately, compare the intersection of their top-K item sets for matched queries.

## Metrics

Recall divides unique hits by the number of distinct target items. Binary NDCG uses logarithmic discounts with the ideal list capped at K. MRR is the reciprocal rank of the first hit within K, and hit rate is the fraction of queries with a hit. These four metrics are macro averages over queries. Coverage divides the number of different recommended items by training catalog size. The report also includes unseen targets and total targets.

## Configuration boundaries

`examples/paper.json` uses six Transformer layers, eight attention heads, width 512, six interest queries, temperature 0.07, dropout 0.1 and a history limit of 50. The paper reports a 768-dimensional text representation. The project infers content width from your feature file, and uses ID-only embeddings when it is omitted. A short public history does not exercise the industrial pooling thresholds.

`examples/long.json` keeps those thresholds and uses a smaller encoder to explore longer inputs. The 100,000-event setting is a capacity limit. The generator emits 72 events per user. Changing the capacity alone cannot create longer histories. Collect timing and memory measurements on the hardware and sequence lengths you actually use.
