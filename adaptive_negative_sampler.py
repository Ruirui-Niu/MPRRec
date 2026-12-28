import numpy as np


def adaptive_hard_negative_sampling(
    candidates,
    max_negative=200,
    temperature=0.2,
    seed=123,
):


    if len(candidates) <= max_negative:
        return list(range(len(candidates)))

    scores = np.asarray(
        [float(c.get("pps_original", 0.0)) for c in candidates],
        dtype=np.float64,
    )

    order = np.argsort(scores)[::-1]

    sorted_scores = scores[order]

    best_score = float(sorted_scores[0])

    gaps = best_score - sorted_scores

    weights = np.exp(
        -gaps / max(float(temperature), 1e-6)
    )

    weights[0] = 0.0

    total = weights.sum()

    if total <= 1e-12:
        weights = np.ones_like(weights)
        weights[0] = 0.0
        total = weights.sum()

    weights /= total

    rng = np.random.default_rng(
        int(seed)
    )

    k = min(
        int(max_negative),
        len(candidates) - 1
    )

    selected = rng.choice(
        order[1:] if len(order) > 1 else order,
        size=k,
        replace=False,
        p=(
            weights[1:] / weights[1:].sum()
            if len(order) > 1 and weights[1:].sum() > 0
            else None
        ),
    )

    return selected.tolist()
