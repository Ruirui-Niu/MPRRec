from __future__ import print_function

import argparse
import numpy as np

from utils import *

EXPECTED_ENTITIES = [USER, PRODUCT, WORD, BRAND, CATEGORY, RPRODUCT]
EXPECTED_RELATIONS = [
    PURCHASE,
    MENTION,
    DESCRIBED_AS,
    PRODUCED_BY,
    BELONG_TO,
    ALSO_BOUGHT,
    ALSO_VIEWED,
    BOUGHT_TOGETHER,
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=BEAUTY)
    parser.add_argument("--expected_dim", type=int, default=100)
    args = parser.parse_args()

    embeds = load_embed(args.dataset)

    missing = [
        key
        for key in EXPECTED_ENTITIES + EXPECTED_RELATIONS
        if key not in embeds
    ]
    if missing:
        raise KeyError("Missing embedding keys: {}".format(missing))

    print("Embedding schema check: OK")
    print("Dataset:", args.dataset)

    for entity in EXPECTED_ENTITIES:
        value = np.asarray(embeds[entity])
        finite = bool(np.isfinite(value).all())
        dim_ok = value.ndim == 2 and value.shape[1] == args.expected_dim
        print(
            "{:<18} shape={} finite={} dim_ok={}".format(
                entity, value.shape, finite, dim_ok
            )
        )
        if not finite or not dim_ok:
            raise ValueError("Invalid entity embedding: {}".format(entity))

    for relation in EXPECTED_RELATIONS:
        value = embeds[relation]
        if not isinstance(value, (tuple, list)) or len(value) < 1:
            raise TypeError(
                "Relation {} must keep baseline tuple/list schema".format(
                    relation
                )
            )
        rel = np.asarray(value[0])
        finite = bool(np.isfinite(rel).all())
        dim_ok = rel.shape[-1] == args.expected_dim
        print(
            "{:<18} rel_shape={} finite={} dim_ok={}".format(
                relation, rel.shape, finite, dim_ok
            )
        )
        if not finite or not dim_ok:
            raise ValueError("Invalid relation embedding: {}".format(relation))

    unexpected_aux = [
        key
        for key in embeds
        if isinstance(key, str)
        and (
            "projector" in key.lower()
            or "structcl" in key.lower()
            or "contrast" in key.lower()
        )
    ]
    if unexpected_aux:
        print(
            "WARNING: auxiliary StructCL keys found in transe_embed.pkl:",
            unexpected_aux,
        )
    else:
        print("No auxiliary StructCL/projector keys in transe_embed.pkl: OK")


if __name__ == "__main__":
    main()
