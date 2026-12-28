from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path

from utils import load_labels, load_kg
from m3_selector_utils import (
    audit_validation_purchase_edges_absent,
    deterministic_selector_split,
    remove_validation_purchase_edges,
    save_pickle,
    sha256_file,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Prepare M3 RL checkpoint-selection train/validation split."
    )
    p.add_argument("--dataset", type=str, default="beauty")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--val_user_ratio", type=float, default=0.20)
    p.add_argument("--val_item_ratio", type=float, default=0.20)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)

    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            "%s is not empty. Use a new directory or pass --overwrite intentionally."
            % out_dir
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    full_train = load_labels(args.dataset, "train")
    selector_train, selector_val, val_users = deterministic_selector_split(
        full_train,
        seed=args.seed,
        val_user_ratio=args.val_user_ratio,
        val_item_ratio=args.val_item_ratio,
    )

    train_path = out_dir / "selector_train_labels.pkl"
    val_path = out_dir / "selector_val_labels.pkl"
    save_pickle(selector_train, train_path)
    save_pickle(selector_val, val_path)


    kg = load_kg(args.dataset)
    edge_stats = remove_validation_purchase_edges(kg, selector_val)

    failures = audit_validation_purchase_edges_absent(kg, selector_val)
    if failures:
        raise AssertionError(
            "Held-out purchase edges remain in selector KG, examples=%r" % failures[:5]
        )

    kg_path = out_dir / "selector_kg.pkl"
    save_pickle(kg, kg_path)

    full_interactions = sum(len(v) for v in full_train.values())
    selector_train_interactions = sum(len(v) for v in selector_train.values())
    selector_val_interactions = sum(len(v) for v in selector_val.values())

    manifest = {
        "dataset": args.dataset,
        "seed": args.seed,
        "val_user_ratio": args.val_user_ratio,
        "val_item_ratio": args.val_item_ratio,
        "full_train_users": len(full_train),
        "validation_users": len(selector_val),
        "full_train_interactions": full_interactions,
        "selector_train_interactions": selector_train_interactions,
        "selector_val_interactions": selector_val_interactions,
        "selector_train_labels": str(train_path),
        "selector_val_labels": str(val_path),
        "selector_kg": str(kg_path),
        "edge_pruning": edge_stats,
        "direct_purchase_edge_audit_failures": len(failures),
        "representation_scope": (
            "Frozen existing KGE is unchanged. This is RL-stage validation. "
            "For fully end-to-end leakage-free validation, KGE must also be "
            "retrained on selector-train only."
        ),
    }

    manifest["sha256"] = {
        "selector_train_labels": sha256_file(train_path),
        "selector_val_labels": sha256_file(val_path),
        "selector_kg": sha256_file(kg_path),
    }

    with open(out_dir / "selector_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("=== M3 selector split prepared ===")
    print(json.dumps(manifest, indent=2))
    print("IMPORTANT: original train labels and original kg.pkl were not modified.")


if __name__ == "__main__":
    main()
