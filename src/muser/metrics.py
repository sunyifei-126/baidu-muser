import math


def metrics(rankings, targets, catalog, k):
    if not rankings or len(rankings) != len(targets) or k <= 0:
        raise ValueError("need paired rankings and labels and positive k")
    known = set(catalog)
    served = set()
    recall = ndcg = mrr = hit_rate = 0.0
    missing = total = 0
    for prediction, truth in zip(rankings, targets):
        relevant = set(truth)
        if not relevant or len(set(prediction)) != len(prediction) or set(prediction) - known:
            raise ValueError("empty labels, duplicate predictions or out-of-catalog recommendation")
        missing += len(relevant - known)
        total += len(relevant)
        served.update(prediction[:k])
        hits = [rank for rank, item in enumerate(prediction[:k], 1) if item in relevant]
        recall += len(hits) / len(relevant)
        ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
        ndcg += sum(1 / math.log2(i + 1) for i in hits) / ideal
        if hits:
            mrr += 1 / hits[0]
            hit_rate += 1
    n = len(rankings)
    return {
        "queries": n,
        "k": k,
        "recall": recall / n,
        "ndcg": ndcg / n,
        "mrr": mrr / n,
        "hit_rate": hit_rate / n,
        "coverage": len(served) / len(known),
        "unseen_targets": missing,
        "targets": total,
    }
