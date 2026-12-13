# From events to a ranked list

[MuSeR, Sections II–IV](https://arxiv.org/html/2609.23677v1) defines the history representation, interest gate, training objective and serving design. Here `B` denotes batch size, `T` raw history length, `L` compressed length, `D` width, `M` number of interests and `C` candidates in one scoring chunk.

| Paper | Code | Output |
| --- | --- | --- |
| Eqs. 2–6 | `model.compress` reverses each valid prefix and pools three disjoint regions | `[B,L,D]` and a boolean mask |
| Eqs. 7–8 | `MuSeR.forward` adds sinusoidal positions and encodes valid tokens | `[B,L,D]` |
| Eq. 9 | Learned queries attend over the length axis with scale `1/sqrt(D)` | `[B,M,D]` |
| Eq. 10 | `candidate_scores` applies a temperature softmax over interests | weights `[B,C,M]` and scores `[B,C]` |
| Section II-D | `MuSeR.embed` projects the ID and optional content vectors | final axis `D` |
| Eqs. 11–13 | `objective.py` combines separate contrastive terms and orthogonality | scalar batch mean |
| Eq. 14 | `retrieval.fuse` interpolates cached and recent heads | `[B,M,D]` |

## Temporal compression

Inputs are oldest first and right padded with zero. The gather operation reverses only the valid events in each row. Offset zero then means the newest event. Let `r = min(T, recent)` and `m = min(T, middle_end)` for one valid history. The exact token count is

```text
L = r + ceil((m - r) / middle_stride) + ceil((T - m) / early_stride)
```

The two ceilings retain partial windows. Padding contributes zero and a window is visible only when it contains an event. An empty row receives one trainable cold token. The Transformer attends bidirectionally within a strict historical prefix. Future items are supplied only to the loss.

With `recent=800`, `middle_end=2000` and strides 16 and 64, a 100,000-event history becomes 2,407 tokens. For a 50-event sequence the same boundaries keep all 50 events. The demo uses smaller boundaries to exercise every region. Embedding and pooling cost scales with raw length. Self-attention operates on the compressed length and still has quadratic pairwise work in `L`. Batch memory also depends on the longest row and candidate chunk size.

## Interests and training

The learned interest queries and the Transformer's internal attention heads are separate parameters. Item embeddings share a table across history, positives, negatives and retrieval. In the content-enabled path, separate bias-free projections are combined with trainable softmax coefficients initialized to 0.7 and 0.3. Input content vectors stay fixed. The ID-only path uses one projection.

For each query and positive, write `s+` for temperature-scaled cosine similarity and `s−` for the shared vector of negative logits. The contrastive contribution is

```text
softplus(logsumexp(s−) − s+)
```

This computes each positive's denominator separately without materializing a four-dimensional tensor. Other positives are excluded from that denominator. Invalid negative entries are masked before logsumexp. Valid contributions sum over interests and positives, then average over users in the batch. A user with more targets contributes more terms.

The orthogonality term squares the off-diagonal entries of the **raw** interest Gram matrix and divides by `M²`, including both ordered pairs. The single-interest penalty is zero. The final loss combines the two terms with `orth_weight`. AdamW, linear warmup, cosine decay and gradient clipping at 1.0 follow Section IV-A. The local runner uses CPU float32.

## Serving choices

For every candidate, similarities are normalized across the M interests. Their weighted sum uses the original interest vectors. The final ranking score is the cosine between that mixture and the candidate. The paper describes richer business objectives in deployment without specifying the full scoring network. This project's cosine score gives a transparent retrieval rule.

`exact` scores every catalog item once per query, merging chunk leaders and resolving ties by ascending internal ID. The score and weights use the same gate in training diagnostics and serving. Repeated interactions remain eligible.

`BeamIndex` builds a small hierarchy by retaining every second catalog row at each coarser level. Links use Euclidean nearest neighbors in the fused item space. A query begins with the coarsest nodes, expands outgoing links, rescoring the union with the candidate gate, and keeps the best beam at each round. Sparse pools are filled from that level in ID order if fewer than K candidates are available. This deterministic construction uses quadratic distance work and is intended for small catalogs. The index stores an embedding snapshot and must be rebuilt after weight changes. It does not implement distributed HNSW or a learned multi-objective ranker.

`InterestSnapshot` represents events strictly before `as_of`. Provide a version identifier for the immutable model and use a recent segment starting at or after that boundary. `fuse` rejects version mismatch and overlap, detaches the cache, and uses an explicit weight `beta` for the recent segment. The application manages cache refresh, model identifiers and load-based scheduling.
