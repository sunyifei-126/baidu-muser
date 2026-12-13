# Executed checks

The local run on 2026-12-13 used macOS arm64, Python 3.12.13, PyTorch 2.15.0, pytest 9.2.0 and Ruff 0.17.7. The CPU examples used one intra-op thread.

| Check | Observed result |
| --- | --- |
| `ruff check src tests examples` | Passed |
| `python -m pytest -q` | 36 tests passed |
| `python examples/inspect_history.py` | Five pooled tokens from 80 actions, four interests, two candidate mixtures and a snapshot blend |
| `muser demo --output outputs/demo` | Two epochs, 22 optimizer steps, checkpoint reload, validation and test retrieval, two prediction requests |
| Approximate retrieval | Beam width 16, ten results per query, 20 test queries |
| ID-only ablation | One query, strides 1 and 1, one epoch, validation at K=5 |
| Source and wheel build | Both artifacts built with `python -m build --no-isolation` |
| Installed wheel | Imported from a fresh environment outside the checkout and ran a one-epoch CLI demo |
| Long-history forward | One 100,000-event artificial sequence, 2,407 tokens, six interests of width 64, finite output |

## What the tests check

The numerical tests compare recency windows with hand-computed sums, Eq. 9 with a direct dot-product read, Eq. 10 with a two-interest example, Eq. 11 with separate positive denominators and Eq. 12 with known inner products. Other checks cover empty rows, masked payloads, semantic gradients, exact retrieval against a full score matrix, stable ties, graph re-scoring, snapshot alignment, temporal boundaries, unknown targets and checkpoint consistency. The Amazon adapter test uses an artificial compressed review record.

## Interpreting the example

The default demo used seed 17, 1,440 artificial interactions, 72 items and 20 users. The test window contained 40 target items across 20 queries. Exact retrieval returned Recall@10 of 0.225 and NDCG@10 of 0.1161 in that run. Beam search with width 16 returned 0.200 and 0.1077 on the same checkpoint. These values describe a single synthetic run. Repeating the commands produces local prediction files and metrics for inspection.

The long-history check ran inference with [long.json](../examples/long.json). It did not measure production latency or train on real long histories. Amazon benchmark training, external semantic encoders, distributed serving and online effects were not evaluated.
