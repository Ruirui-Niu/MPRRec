from __future__ import annotations

import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from utils import USER, PRODUCT, PURCHASE, load_embed
from m4_monotonic_pps import (
    aggregate_user_candidates,
    normalized_candidate_matrix,
)


def _path_probability(probs) -> float:
    if probs is None or len(probs) == 0:
        return 0.0
    return float(np.prod(np.asarray(probs, dtype=np.float64)))


def _path_reward(rewards) -> float:
    if rewards is None:
        return 0.0
    return float(np.sum(np.asarray(rewards, dtype=np.float64)))


def _scalar_entropy(entropy) -> float:
    arr = np.asarray(entropy, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(arr.reshape(-1)[0])


def _flush_batch(
    batch_bucket,
    expected_batch_uids,
    user_embeds,
    purchase_embed,
    product_embeds,
    exclude_by_uid,
):
    for uid in expected_batch_uids:
        product_paths = batch_bucket.get(uid, {})
        if not product_paths:
            continue

        # KGE affinity is product-level and identical for all paths of (u, i).
        uvec = user_embeds[uid] + purchase_embed
        for pid, records in product_paths.items():
            score = float(np.dot(uvec, product_embeds[pid]))
            for rec in records:
                rec["score"] = score

        candidates = aggregate_user_candidates(product_paths)

        if exclude_by_uid is not None:
            excluded = set(exclude_by_uid.get(uid, []))
            if excluded:
                candidates = [
                    c for c in candidates
                    if c["pid"] not in excluded
                ]

        if not candidates:
            continue

        x = normalized_candidate_matrix(candidates)
        yield int(uid), candidates, x


def iter_user_candidates(
    path_file: str,
    dataset: str,
    source_uids: Sequence[int],
    batch_size: int = 32,
    exclude_by_uid: Optional[Dict[int, Sequence[int]]] = None,
) -> Iterator[Tuple[int, List[dict], np.ndarray]]:
    path_file = str(path_file)
    with open(path_file, "rb") as f:
        results = pickle.load(f)

    required = ["paths", "probs", "entropy", "rewards"]
    for k in required:
        if k not in results:
            raise KeyError("%s missing from %s" % (k, path_file))

    n = len(results["paths"])
    if not (
        len(results["probs"]) == n
        and len(results["entropy"]) == n
        and len(results["rewards"]) == n
    ):
        raise ValueError("Path pickle arrays have inconsistent lengths")

    source_uids = [int(u) for u in source_uids]
    uid_to_batch = {
        uid: idx // int(batch_size)
        for idx, uid in enumerate(source_uids)
    }
    total_batches = (
        (len(source_uids) + int(batch_size) - 1) // int(batch_size)
    )

    embeds = load_embed(dataset)
    user_embeds = embeds[USER]
    purchase_embed = embeds[PURCHASE][0]
    product_embeds = embeds[PRODUCT]

    current_batch = None
    bucket = defaultdict(lambda: defaultdict(list))

    def batch_uids(b):
        lo = b * int(batch_size)
        hi = min(lo + int(batch_size), len(source_uids))
        return source_uids[lo:hi]

    for i in range(n):
        path = results["paths"][i]
        probs = results["probs"][i]
        entropy = results["entropy"][i]
        rewards = results["rewards"][i]

        try:
            uid = int(path[0][2])
        except Exception:
            uid = None

        b = uid_to_batch.get(uid, None)
        if b is None:
            raise ValueError(
                "uid %r from path file is absent from supplied source_uids" % uid
            )

        if current_batch is None:
            current_batch = b

        if b < current_batch:
            raise ValueError(
                "Path file batch order went backwards (%d -> %d). "
                "Check batch_size and source user order." % (current_batch, b)
            )

        if b > current_batch:
            yield from _flush_batch(
                bucket,
                batch_uids(current_batch),
                user_embeds,
                purchase_embed,
                product_embeds,
                exclude_by_uid,
            )
            bucket = defaultdict(lambda: defaultdict(list))
            current_batch = b

        if path[-1][1] == PRODUCT:
            pid = int(path[-1][2])
            bucket[uid][pid].append(
                {
                    "score": 0.0,  # filled at flush time
                    "prob": _path_probability(probs),
                    "entropy": _scalar_entropy(entropy),
                    "reward": _path_reward(rewards),
                    "path": path,
                }
            )

        # Release large legacy objects progressively.
        for k in required:
            if isinstance(results[k], list):
                results[k][i] = None

    if current_batch is not None:
        yield from _flush_batch(
            bucket,
            batch_uids(current_batch),
            user_embeds,
            purchase_embed,
            product_embeds,
            exclude_by_uid,
        )
