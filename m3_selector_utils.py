from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import random
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def capture_rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda_all" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda_all"])


def save_rng_sidecar(checkpoint_path, state=None):
    if state is None:
        state = capture_rng_state()
    sidecar = str(checkpoint_path) + ".rng.pkl"
    save_pickle(state, sidecar)
    return sidecar


def restore_rng_sidecar(checkpoint_path):
    sidecar = str(checkpoint_path) + ".rng.pkl"
    if not os.path.exists(sidecar):
        return False
    restore_rng_state(load_pickle(sidecar))
    return True


def deterministic_selector_split(
    full_train_labels: Mapping[int, Sequence[int]],
    seed: int = 2026,
    val_user_ratio: float = 0.20,
    val_item_ratio: float = 0.20,
    min_items_for_validation: int = 2,
):
    if not (0.0 < val_user_ratio < 1.0):
        raise ValueError("val_user_ratio must be in (0, 1)")
    if not (0.0 < val_item_ratio < 1.0):
        raise ValueError("val_item_ratio must be in (0, 1)")

    full = {
        int(uid): [int(x) for x in items]
        for uid, items in full_train_labels.items()
    }
    eligible = sorted(
        uid for uid, items in full.items()
        if len(items) >= int(min_items_for_validation)
    )
    if not eligible:
        raise ValueError("No users have enough items for validation")

    rng = random.Random(seed)
    shuffled = eligible[:]
    rng.shuffle(shuffled)
    n_val_users = max(1, int(round(len(shuffled) * val_user_ratio)))
    val_users = set(shuffled[:n_val_users])

    selector_train = {}
    selector_val = {}

    for uid in sorted(full):
        items = list(full[uid])
        if uid not in val_users:
            selector_train[uid] = items
            continue

        urand = random.Random(seed * 1000003 + uid)
        perm = items[:]
        urand.shuffle(perm)

        n_val = max(1, int(round(len(items) * val_item_ratio)))
        n_val = min(n_val, len(items) - 1)
        val_items = perm[:n_val]
        train_items = perm[n_val:]

        if not train_items:
            raise AssertionError("Validation split removed all train items for uid=%r" % uid)

        selector_train[uid] = train_items
        selector_val[uid] = val_items

    return selector_train, selector_val, sorted(val_users)


def remove_validation_purchase_edges(kg, selector_val_labels):
    try:
        from knowledge_graph import USER, PRODUCT, PURCHASE
    except Exception as e:
        raise RuntimeError(
            "Run this script from the project root so knowledge_graph.py is importable"
        ) from e

    removed_forward = 0
    removed_reverse = 0
    missing_forward = 0
    missing_reverse = 0

    for uid, pids in selector_val_labels.items():
        for pid in pids:
            # USER -> PURCHASE -> PRODUCT
            try:
                old = list(kg.G[USER][uid][PURCHASE])
                new = [x for x in old if int(x) != int(pid)]
                removed_forward += len(old) - len(new)
                kg.G[USER][uid][PURCHASE] = tuple(new)
                if len(old) == len(new):
                    missing_forward += 1
            except Exception:
                missing_forward += 1

            # PRODUCT -> PURCHASE -> USER
            try:
                old = list(kg.G[PRODUCT][pid][PURCHASE])
                new = [x for x in old if int(x) != int(uid)]
                removed_reverse += len(old) - len(new)
                kg.G[PRODUCT][pid][PURCHASE] = tuple(new)
                if len(old) == len(new):
                    missing_reverse += 1
            except Exception:
                missing_reverse += 1

    if hasattr(kg, "compute_degrees"):
        kg.compute_degrees()

    return {
        "removed_forward_purchase_edges": int(removed_forward),
        "removed_reverse_purchase_edges": int(removed_reverse),
        "missing_forward_edges": int(missing_forward),
        "missing_reverse_edges": int(missing_reverse),
    }


def audit_validation_purchase_edges_absent(kg, selector_val_labels):
    from knowledge_graph import USER, PRODUCT, PURCHASE

    failures = []
    for uid, pids in selector_val_labels.items():
        for pid in pids:
            fwd = set(kg.G[USER][uid][PURCHASE])
            rev = set(kg.G[PRODUCT][pid][PURCHASE])
            if pid in fwd or uid in rev:
                failures.append((int(uid), int(pid)))
                if len(failures) >= 20:
                    return failures
    return failures


def _legal_relation_patterns():
    from knowledge_graph import PATH_PATTERN, SELF_LOOP
    allowed = set()
    for pattern_id, pattern in PATH_PATTERN.items():
        rels = tuple([SELF_LOOP] + [v[0] for v in pattern[1:]])
        allowed.add(rels)
    return allowed


def analyze_validation_candidate_paths(
    path_file: str,
    val_labels: Mapping[int, Sequence[int]],
    selector_train_labels: Optional[Mapping[int, Sequence[int]]] = None,
):
    try:
        from knowledge_graph import PRODUCT
    except Exception as e:
        raise RuntimeError(
            "Run from project root so knowledge_graph.py is importable"
        ) from e

    with open(path_file, "rb") as f:
        results = pickle.load(f)

    paths = results.get("paths", [])
    candidates_raw = {int(uid): set() for uid in val_labels}
    candidates_eligible = {int(uid): set() for uid in val_labels}

    allowed_patterns = _legal_relation_patterns()
    total_product_paths = 0
    legal_product_paths = 0
    legal_hops = []

    train_sets = {}
    if selector_train_labels is not None:
        train_sets = {
            int(uid): set(int(x) for x in items)
            for uid, items in selector_train_labels.items()
        }

    for path in paths:
        if not path:
            continue
        if path[-1][1] != PRODUCT:
            continue

        uid = int(path[0][2])
        if uid not in candidates_raw:
            continue
        pid = int(path[-1][2])

        total_product_paths += 1
        candidates_raw[uid].add(pid)

        if pid not in train_sets.get(uid, set()):
            candidates_eligible[uid].add(pid)

        relation_pattern = tuple(step[0] for step in path)
        if relation_pattern in allowed_patterns:
            legal_product_paths += 1
            legal_hops.append(max(0, len(path) - 1))

    recalls = []
    hrs = []
    users_with_candidate = 0
    users_with_legal = set()
    raw_counts = []
    eligible_counts = []
    total_hits = 0
    total_relevant = 0

    # users_with_legal from all legal terminal paths
    if legal_product_paths > 0:
        for path in paths:
            if not path or path[-1][1] != PRODUCT:
                continue
            uid = int(path[0][2])
            if uid not in val_labels:
                continue
            if tuple(step[0] for step in path) in allowed_patterns:
                users_with_legal.add(uid)

    for uid, rel_items in val_labels.items():
        uid = int(uid)
        rel = set(int(x) for x in rel_items)
        cand = candidates_eligible.get(uid, set())
        raw = candidates_raw.get(uid, set())

        hits = len(cand.intersection(rel))
        total_hits += hits
        total_relevant += len(rel)
        recalls.append(hits / float(max(1, len(rel))))
        hrs.append(1.0 if hits > 0 else 0.0)
        raw_counts.append(len(raw))
        eligible_counts.append(len(cand))
        if len(cand) > 0:
            users_with_candidate += 1

    n_users = max(1, len(val_labels))
    metrics = {
        "users": int(len(val_labels)),
        "candidate_recall_mean_pct": 100.0 * float(np.mean(recalls)) if recalls else 0.0,
        "candidate_hit_ratio_pct": 100.0 * float(np.mean(hrs)) if hrs else 0.0,
        "micro_candidate_recall_pct": 100.0 * total_hits / float(max(1, total_relevant)),
        "users_with_candidate_pct": 100.0 * users_with_candidate / float(n_users),
        "users_with_legal_path_pct": 100.0 * len(users_with_legal) / float(n_users),
        "avg_unique_candidate_products_raw": float(np.mean(raw_counts)) if raw_counts else 0.0,
        "avg_unique_candidate_products_eligible": float(np.mean(eligible_counts)) if eligible_counts else 0.0,
        "legal_product_path_rate_pct": (
            100.0 * legal_product_paths / float(max(1, total_product_paths))
        ),
        "mean_legal_path_hops": float(np.mean(legal_hops)) if legal_hops else 0.0,
        "total_product_paths": int(total_product_paths),
        "legal_product_paths": int(legal_product_paths),
        "total_validation_hits": int(total_hits),
        "total_validation_relevant": int(total_relevant),
    }
    return metrics


def append_history_csv(csv_path, row):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    fieldnames = list(row.keys())
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def is_better_candidate_checkpoint(
    current,
    best,
    recall_min_delta_pp=0.05,
    hr_min_delta_pp=0.05,
    tie_window_pp=0.05,
    candidate_count_min_delta=1.0,
):
    if best is None:
        return True, "first_validation"

    cr = float(current["candidate_recall_mean_pct"])
    br = float(best["candidate_recall_mean_pct"])
    ch = float(current["candidate_hit_ratio_pct"])
    bh = float(best["candidate_hit_ratio_pct"])
    cc = float(current["avg_unique_candidate_products_eligible"])
    bc = float(best["avg_unique_candidate_products_eligible"])

    if cr > br + recall_min_delta_pp:
        return True, "candidate_recall_improved"

    if abs(cr - br) <= tie_window_pp and ch > bh + hr_min_delta_pp:
        return True, "recall_tie_hr_improved"

    if (
        abs(cr - br) <= tie_window_pp
        and abs(ch - bh) <= tie_window_pp
        and cc < bc - candidate_count_min_delta
    ):
        return True, "recall_hr_tie_fewer_candidates"

    return False, "no_validation_improvement"
