from __future__ import annotations

import argparse
import json
from pathlib import Path

from m3_selector_utils import (
    audit_validation_purchase_edges_absent,
    load_pickle,
    sha256_file,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--selector_dir", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    d = Path(args.selector_dir)

    train_p = d / "selector_train_labels.pkl"
    val_p = d / "selector_val_labels.pkl"
    kg_p = d / "selector_kg.pkl"
    manifest_p = d / "selector_manifest.json"

    for p in [train_p, val_p, kg_p, manifest_p]:
        if not p.exists():
            raise FileNotFoundError(p)

    train = load_pickle(train_p)
    val = load_pickle(val_p)
    kg = load_pickle(kg_p)

    overlap = []
    for uid, vals in val.items():
        ov = set(vals).intersection(train.get(uid, []))
        if ov:
            overlap.append((uid, list(ov)))
            if len(overlap) >= 10:
                break

    edge_failures = audit_validation_purchase_edges_absent(kg, val)

    with open(manifest_p, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    checksum_now = {
        "selector_train_labels": sha256_file(train_p),
        "selector_val_labels": sha256_file(val_p),
        "selector_kg": sha256_file(kg_p),
    }
    checksum_match = checksum_now == manifest.get("sha256", {})

    print("=== Selector artifact audit ===")
    print("validation users:", len(val))
    print("train/val interaction overlap examples:", overlap)
    print("heldout purchase-edge failures:", edge_failures[:10])
    print("manifest checksum match:", checksum_match)

    if overlap:
        raise AssertionError("selector train/validation labels overlap")
    if edge_failures:
        raise AssertionError("heldout purchase edges remain in selector KG")
    if not checksum_match:
        raise AssertionError("selector artifacts changed after manifest creation")

    print("PASS")


if __name__ == "__main__":
    main()
