from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


FEATURE_NAMES = [
    "pps_on_mes",
    "mes_best",
    "kge_affinity",
    "path_prob_best",
    "path_reward_best",
    "pps_top3_mean",
    "mes_top3_mean",
    "relation_diversity",
    "support_saturation",
    "pps_stability",
]

FEATURE_SETS = {
    "pps_only": ["pps_on_mes"],
    "single_path": [
        "pps_on_mes",
        "mes_best",
        "kge_affinity",
        "path_prob_best",
        "path_reward_best",
    ],
    "multipath_only": [
        "pps_top3_mean",
        "mes_top3_mean",
        "relation_diversity",
        "support_saturation",
        "pps_stability",
    ],
    "full": FEATURE_NAMES,
}


DEFAULT_PRIOR = np.asarray(
    [0.34, 0.14, 0.12, 0.07, 0.07, 0.08, 0.06, 0.04, 0.03, 0.05],
    dtype=np.float32,
)


def _to_float(x, default=0.0) -> float:
    try:
        v = float(x)
    except Exception:
        return float(default)
    if math.isnan(v):
        return float(default)
    return v


def _safe_denominator(x: float, eps: float = 1e-12) -> float:
    x = _to_float(x)
    if abs(x) >= eps:
        return x
    return eps if x >= 0 else -eps


def original_mes(
    score: float,
    prob: float,
    entropy: float,
    reward: float,
    path,
    mean_score: float,
    mean_prob: float,
    mean_entropy: float,
    mean_reward: float,
    eps: float = 1e-12,
) -> float:
    reward_diff = reward - mean_reward
    entropy_diff = entropy - mean_entropy

    reward_gain = (reward + reward_diff) / _safe_denominator(
        reward - reward_diff, eps
    )
    entropy_gain = entropy + entropy_diff
    plen = max(len(path), 1)
    value = reward_gain * entropy_gain / float(plen)
    return _to_float(value)


def original_pps(
    score: float,
    prob: float,
    entropy: float,
    reward: float,
    path,
    mean_score: float,
    mean_prob: float,
    mean_entropy: float,
    mean_reward: float,
    eps: float = 1e-12,
) -> float:
    score_diff = score - mean_score
    reward_diff = reward - mean_reward
    entropy_diff = entropy - mean_entropy

    reward_gain = (reward + reward_diff) / _safe_denominator(
        reward - reward_diff, eps
    )
    affinity_gain = score + score_diff
    entropy_gain = entropy + entropy_diff
    value = (reward_gain + affinity_gain) * entropy_gain
    return _to_float(value)


def _finite_vector(values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if finite.any():
        lo = float(np.min(arr[finite]))
        hi = float(np.max(arr[finite]))
        med = float(np.median(arr[finite]))
        arr[np.isnan(arr)] = med
        arr[np.isposinf(arr)] = hi
        arr[np.isneginf(arr)] = lo
    else:
        arr[:] = 0.0
    return arr


def percentile_rank(values: Sequence[float]) -> np.ndarray:
    v = _finite_vector(values)
    n = len(v)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)

    order = np.argsort(v, kind="mergesort")
    sorted_v = v[order]
    ranks = np.zeros(n, dtype=np.float64)

    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        # 1-based average rank for ties.
        avg_rank = ((i + 1) + j) / 2.0
        ranks[order[i:j]] = avg_rank
        i = j
    return (ranks / float(n)).astype(np.float32)


def rank_normalize_feature_matrix(raw_x: np.ndarray) -> np.ndarray:

    raw_x = np.asarray(raw_x, dtype=np.float64)
    if raw_x.ndim != 2 or raw_x.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            "raw_x must have shape [n_candidates, %d], got %r"
            % (len(FEATURE_NAMES), raw_x.shape)
        )
    out = np.zeros_like(raw_x, dtype=np.float32)
    for j in range(raw_x.shape[1]):
        out[:, j] = percentile_rank(raw_x[:, j])
    return out


def relation_signature(path) -> Tuple:
    if path is None:
        return tuple()
    return tuple(step[0] for step in path[1:])


def aggregate_user_candidates(
    paths_by_pid: Dict[int, List[dict]],
) -> List[dict]:

    all_records = [
        rec
        for records in paths_by_pid.values()
        for rec in records
    ]
    if not all_records:
        return []

    mean_score = float(np.mean([_to_float(r["score"]) for r in all_records]))
    mean_prob = float(np.mean([_to_float(r["prob"]) for r in all_records]))
    mean_entropy = float(np.mean([_to_float(r["entropy"]) for r in all_records]))
    mean_reward = float(np.mean([_to_float(r["reward"]) for r in all_records]))

    candidates = []
    for pid, records in paths_by_pid.items():
        if not records:
            continue

        revised = []
        for r in records:
            score = _to_float(r["score"])
            prob = _to_float(r["prob"])
            entropy = _to_float(r["entropy"])
            reward = _to_float(r["reward"])
            path = r["path"]

            mes = original_mes(
                score, prob, entropy, reward, path,
                mean_score, mean_prob, mean_entropy, mean_reward,
            )
            pps = original_pps(
                score, prob, entropy, reward, path,
                mean_score, mean_prob, mean_entropy, mean_reward,
            )
            revised.append(
                {
                    "score": score,
                    "prob": prob,
                    "entropy": entropy,
                    "reward": reward,
                    "path": path,
                    "mes": mes,
                    "pps": pps,
                }
            )

        best = max(
            revised,
            key=lambda z: (
                z["mes"],
                z["prob"],
                z["reward"],
                z["entropy"],
            ),
        )

        pps_values = np.asarray([z["pps"] for z in revised], dtype=np.float64)
        mes_values = np.asarray([z["mes"] for z in revised], dtype=np.float64)
        prob_values = np.asarray([z["prob"] for z in revised], dtype=np.float64)
        reward_values = np.asarray([z["reward"] for z in revised], dtype=np.float64)

        pps_values = _finite_vector(pps_values)
        mes_values = _finite_vector(mes_values)
        prob_values = _finite_vector(prob_values)
        reward_values = _finite_vector(reward_values)

        topk = min(3, len(revised))
        pps_top3 = np.sort(pps_values)[-topk:]
        mes_top3 = np.sort(mes_values)[-topk:]

        sigs = {relation_signature(z["path"]) for z in revised}
        path_count = len(revised)
        diversity_ratio = len(sigs) / float(max(path_count, 1))

        # Saturates quickly so sheer path multiplicity cannot dominate ranking.
        support_saturation = 1.0 - math.exp(
            -min(path_count, 20) / 5.0
        )

        # Higher is better, hence negative dispersion.
        stability = -float(np.std(pps_values))

        raw_features = np.asarray(
            [
                best["pps"],
                best["mes"],
                best["score"],
                float(np.max(prob_values)),
                float(np.max(reward_values)),
                float(np.mean(pps_top3)),
                float(np.mean(mes_top3)),
                diversity_ratio,
                support_saturation,
                stability,
            ],
            dtype=np.float64,
        )

        candidates.append(
            {
                "pid": int(pid),
                "raw_features": raw_features,
                "pps_original": float(best["pps"]),
                "mes_best": float(best["mes"]),
                "explanation_path": best["path"],
                "path_count": int(path_count),
                "unique_relation_patterns": int(len(sigs)),
            }
        )

    return candidates


def normalized_candidate_matrix(candidates: List[dict]) -> np.ndarray:
    if not candidates:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    raw = np.vstack([c["raw_features"] for c in candidates])
    return rank_normalize_feature_matrix(raw)


def feature_mask(feature_set: str) -> np.ndarray:
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            "Unknown feature_set=%r. Choose from %s"
            % (feature_set, sorted(FEATURE_SETS))
        )
    enabled = set(FEATURE_SETS[feature_set])
    return np.asarray(
        [1.0 if n in enabled else 0.0 for n in FEATURE_NAMES],
        dtype=np.float32,
    )


def _inverse_softplus(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = np.maximum(x, 1e-5)
    return np.log(np.expm1(x))


class MonotonicPPS(nn.Module):


    def __init__(
        self,
        feature_set: str = "full",
        prior: Sequence[float] = DEFAULT_PRIOR,
        min_weight: float = 1e-6,
    ):
        super().__init__()
        prior = np.asarray(prior, dtype=np.float32)
        if prior.shape != (len(FEATURE_NAMES),):
            raise ValueError("prior has wrong shape")

        mask = feature_mask(feature_set)
        active_prior = prior * mask
        if active_prior.sum() <= 0:
            raise ValueError("feature_set enables no features")
        active_prior = active_prior / active_prior.sum()

        # Scale before inverse softplus to avoid extreme negative initialization.
        init_positive = np.maximum(active_prior * 5.0, 1e-3)
        self.raw_weight = nn.Parameter(
            torch.tensor(_inverse_softplus(init_positive), dtype=torch.float32)
        )
        self.register_buffer(
            "mask",
            torch.tensor(mask, dtype=torch.float32),
        )
        self.register_buffer(
            "prior_weight",
            torch.tensor(active_prior, dtype=torch.float32),
        )
        self.min_weight = float(min_weight)
        self.feature_set = feature_set

    def normalized_weights(self) -> torch.Tensor:
        positive = (F.softplus(self.raw_weight) + self.min_weight) * self.mask
        return positive / positive.sum().clamp_min(1e-12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.normalized_weights()
        return (x * w).sum(dim=-1)

    def contribution(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.normalized_weights()

    def anchor_loss(self) -> torch.Tensor:
        return torch.mean(
            (self.normalized_weights() - self.prior_weight) ** 2
        )


class FreeLinearPPS(nn.Module):

    def __init__(
        self,
        feature_set: str = "full",
        prior: Sequence[float] = DEFAULT_PRIOR,
    ):
        super().__init__()
        prior = np.asarray(prior, dtype=np.float32)
        mask = feature_mask(feature_set)
        active_prior = prior * mask
        active_prior = active_prior / max(float(active_prior.sum()), 1e-12)
        self.weight = nn.Parameter(torch.tensor(active_prior, dtype=torch.float32))
        self.register_buffer("mask", torch.tensor(mask, dtype=torch.float32))
        self.register_buffer(
            "prior_weight", torch.tensor(active_prior, dtype=torch.float32)
        )
        self.feature_set = feature_set

    def normalized_weights(self) -> torch.Tensor:
        # Returned for diagnostics only; weights can be negative.
        return self.weight * self.mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x * self.normalized_weights()).sum(dim=-1)

    def contribution(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.normalized_weights()

    def anchor_loss(self) -> torch.Tensor:
        return torch.mean(
            (self.normalized_weights() - self.prior_weight) ** 2
        )


def build_model(
    constraint: str,
    feature_set: str,
    prior: Sequence[float] = DEFAULT_PRIOR,
):
    if constraint == "monotonic":
        return MonotonicPPS(feature_set=feature_set, prior=prior)
    if constraint == "free":
        return FreeLinearPPS(feature_set=feature_set, prior=prior)
    raise ValueError("constraint must be one of {monotonic, free}")
