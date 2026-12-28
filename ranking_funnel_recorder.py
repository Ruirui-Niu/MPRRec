#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import gzip
import json
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence


def _py_scalar(x: Any) -> Any:
    if x is None:
        return None
    if hasattr(x, "item"):
        try:
            return x.item()
        except Exception:
            pass
    return x


def _to_int(x: Any) -> int:
    x = _py_scalar(x)
    return int(x)


def _to_float_or_none(x: Any) -> Optional[float]:
    if x is None:
        return None
    x = _py_scalar(x)
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return v


def _finite_score(v: Optional[float]) -> float:
    if v is None:
        return float("-inf")
    try:
        v = float(v)
    except Exception:
        return float("-inf")
    return v if math.isfinite(v) else float("-inf")


def _rank_average_ties(values: Sequence[float]) -> List[float]:
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        vi = values[order[i]]
        while j < n and values[order[j]] == vi:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for t in range(i, j):
            ranks[order[t]] = avg_rank
        i = j
    return ranks


def _pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    n = len(x)
    if n < 2 or len(y) != n:
        return None
    mx = sum(x) / n
    my = sum(y) / n
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    sx = sum(v * v for v in dx)
    sy = sum(v * v for v in dy)
    if sx <= 0.0 or sy <= 0.0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(sx * sy)


def _spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    if len(x) < 2 or len(x) != len(y):
        return None
    return _pearson(_rank_average_ties(x), _rank_average_ties(y))


class RankingFunnelWriter:

    def __init__(
        self,
        output_path: str,
        dataset: Optional[str] = None,
        epoch: Optional[int] = None,
        max_k: int = 50,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if max_k <= 0:
            raise ValueError("max_k must be positive")

        self.output_path = output_path
        self.dataset = dataset
        self.epoch = epoch
        self.max_k = int(max_k)
        self.metadata = dict(metadata or {})

        parent = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(parent, exist_ok=True)

        self._fh = gzip.open(output_path, "wt", encoding="utf-8")
        self._closed = False
        self._current_uid: Optional[int] = None
        self._truth: set[int] = set()
        self._products: Dict[int, Dict[str, Any]] = {}
        self._users_written = 0
        self._paths_seen = 0

        meta = {
            "__meta__": {
                "format": "ranking_funnel_jsonl_v1",
                "dataset": dataset,
                "epoch": epoch,
                "max_k": self.max_k,
                **self.metadata,
            }
        }
        self._fh.write(json.dumps(meta, ensure_ascii=False) + "\n")

    def begin_user(self, uid: Any, truth_labels: Iterable[Any]) -> None:
        if self._closed:
            raise RuntimeError("Writer is already closed.")
        uid = _to_int(uid)

        if self._current_uid is not None:
            raise RuntimeError(
                "begin_user() called before finish_user(). "
                f"Current uid={self._current_uid}, new uid={uid}."
            )

        self._current_uid = uid
        self._truth = {_to_int(x) for x in truth_labels}
        self._products = {}

    def add_path(
        self,
        uid: Any,
        pid: Any,
        mes_score: Any,
        pps_score: Any,
        *,
        path_probability: Any = None,
        reward: Any = None,
        entropy: Any = None,
        affinity: Any = None,
    ) -> None:
        if self._current_uid is None:
            raise RuntimeError("Call begin_user() before add_path().")

        uid = _to_int(uid)
        pid = _to_int(pid)
        if uid != self._current_uid:
            raise RuntimeError(
                f"Non-sequential user input: current uid={self._current_uid}, got uid={uid}. "
                "Use one writer user at a time."
            )

        mes = _to_float_or_none(mes_score)
        pps = _to_float_or_none(pps_score)
        prob = _to_float_or_none(path_probability)
        rew = _to_float_or_none(reward)
        ent = _to_float_or_none(entropy)
        aff = _to_float_or_none(affinity)

        rec = self._products.get(pid)
        if rec is None:
            rec = {
                "path_count": 0,
                "mes_best": None,
                "pps_on_mes_path": None,
                "pps_best": None,
                "path_probability_best": None,
                "reward_best": None,
                "entropy_best": None,
                "affinity_best": None,
            }
            self._products[pid] = rec

        rec["path_count"] += 1
        self._paths_seen += 1

        # MES stage: keep the path with the largest MES score.
        old_mes = _finite_score(rec["mes_best"])
        new_mes = _finite_score(mes)
        if new_mes > old_mes:
            rec["mes_best"] = mes
            # Sequential MES -> PPS:
            # PPS associated with the MES-selected path.
            rec["pps_on_mes_path"] = pps
            rec["path_probability_best"] = prob
            rec["reward_best"] = rew
            rec["entropy_best"] = ent
            rec["affinity_best"] = aff
        elif new_mes == old_mes and mes is not None:
            # Deterministic tie handling: if MES ties, retain the path with
            # larger PPS. This only affects exact score ties.
            if _finite_score(pps) > _finite_score(rec["pps_on_mes_path"]):
                rec["pps_on_mes_path"] = pps
                rec["path_probability_best"] = prob
                rec["reward_best"] = rew
                rec["entropy_best"] = ent
                rec["affinity_best"] = aff

        # Diagnostic legacy-like alternative: best PPS over *any* path.
        if _finite_score(pps) > _finite_score(rec["pps_best"]):
            rec["pps_best"] = pps

    def set_product_scores(
        self,
        uid: Any,
        pid: Any,
        *,
        mes_score: Any = None,
        pps_score: Any = None,
    ) -> None:
        if self._current_uid is None:
            raise RuntimeError("Call begin_user() before set_product_scores().")

        uid = _to_int(uid)
        pid = _to_int(pid)
        if uid != self._current_uid:
            raise RuntimeError("uid mismatch in set_product_scores().")

        rec = self._products.setdefault(
            pid,
            {
                "path_count": 0,
                "mes_best": None,
                "pps_on_mes_path": None,
                "pps_best": None,
                "path_probability_best": None,
                "reward_best": None,
                "entropy_best": None,
                "affinity_best": None,
            },
        )
        if mes_score is not None:
            rec["mes_best"] = _to_float_or_none(mes_score)
        if pps_score is not None:
            pps = _to_float_or_none(pps_score)
            rec["pps_on_mes_path"] = pps
            rec["pps_best"] = pps

    def set_mes_selected_path_scores(
        self,
        uid: Any,
        pid: Any,
        mes_score: Any,
        pps_score: Any,
    ) -> None:
        if self._current_uid is None:
            raise RuntimeError(
                "Call begin_user() before set_mes_selected_path_scores()."
            )

        uid = _to_int(uid)
        pid = _to_int(pid)
        if uid != self._current_uid:
            raise RuntimeError(
                "uid mismatch in set_mes_selected_path_scores()."
            )

        rec = self._products.setdefault(
            pid,
            {
                "path_count": 0,
                "mes_best": None,
                "pps_on_mes_path": None,
                "pps_best": None,
                "path_probability_best": None,
                "reward_best": None,
                "entropy_best": None,
                "affinity_best": None,
            },
        )

        rec["mes_best"] = _to_float_or_none(mes_score)
        rec["pps_on_mes_path"] = _to_float_or_none(pps_score)

    @staticmethod
    def _rank_products(products: Dict[int, Dict[str, Any]], field: str) -> List[int]:
        # Descending score, then ascending pid for deterministic tie-breaking.
        return sorted(
            products.keys(),
            key=lambda pid: (-_finite_score(products[pid].get(field)), int(pid)),
        )

    @staticmethod
    def _rank_map(ranked: Sequence[int]) -> Dict[int, int]:
        return {pid: idx + 1 for idx, pid in enumerate(ranked)}

    def finish_user(
        self,
        uid: Any,
        final_topk: Sequence[Any],
        actual_pps_ranked: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        if self._current_uid is None:
            raise RuntimeError("Call begin_user() before finish_user().")

        uid = _to_int(uid)
        if uid != self._current_uid:
            raise RuntimeError(
                f"uid mismatch: current uid={self._current_uid}, finish uid={uid}"
            )

        pids = set(self._products.keys())
        truth = set(self._truth)
        candidate_hits = truth & pids

        mes_ranked = self._rank_products(self._products, "mes_best")

        if actual_pps_ranked is not None:
            pps_mes_ranked = [
                _to_int(pid)
                for pid in actual_pps_ranked
                if _to_int(pid) in self._products
            ]
            seen = set(pps_mes_ranked)
            pps_mes_ranked.extend(
                pid for pid in self._rank_products(
                    self._products, "pps_on_mes_path"
                )
                if pid not in seen
            )
        else:
            pps_mes_ranked = self._rank_products(
                self._products, "pps_on_mes_path"
            )

        pps_best_ranked = self._rank_products(self._products, "pps_best")

        mes_rank_map = self._rank_map(mes_ranked)
        pps_mes_rank_map = self._rank_map(pps_mes_ranked)
        pps_best_rank_map = self._rank_map(pps_best_ranked)

        final = [_to_int(x) for x in final_topk]

        pos_path_counts = [
            self._products[pid]["path_count"]
            for pid in candidate_hits
        ]
        neg_path_counts = [
            rec["path_count"]
            for pid, rec in self._products.items()
            if pid not in truth
        ]

        path_counts = []
        mes_scores = []
        pps_mes_scores = []
        pps_best_scores = []
        for pid, rec in self._products.items():
            pc = float(rec["path_count"])
            path_counts.append(pc)
            mes_scores.append(_finite_score(rec["mes_best"]))
            pps_mes_scores.append(_finite_score(rec["pps_on_mes_path"]))
            pps_best_scores.append(_finite_score(rec["pps_best"]))

        def corr_if_finite(scores: Sequence[float]) -> Optional[float]:
            x, y = [], []
            for pc, s in zip(path_counts, scores):
                if math.isfinite(s):
                    x.append(pc)
                    y.append(s)
            return _spearman(x, y)

        def top_payload(ranked: Sequence[int], score_field: str) -> Dict[str, Any]:
            top = list(ranked[: self.max_k])
            return {
                "pids": top,
                "scores": [
                    self._products[pid].get(score_field)
                    for pid in top
                ],
            }

        record = {
            "uid": uid,
            "truth_count": len(truth),
            "candidate_count": len(pids),
            "candidate_positive_count": len(candidate_hits),
            "candidate_positive_pids": sorted(candidate_hits),
            "mes_top": top_payload(mes_ranked, "mes_best"),
            "pps_on_mes_top": top_payload(
                pps_mes_ranked, "pps_on_mes_path"
            ),
            "pps_best_top": top_payload(pps_best_ranked, "pps_best"),
            "final_top": final[: self.max_k],
            "positive_ranks": {
                "mes": {
                    str(pid): mes_rank_map[pid]
                    for pid in candidate_hits
                },
                "pps_on_mes": {
                    str(pid): pps_mes_rank_map[pid]
                    for pid in candidate_hits
                },
                "pps_best": {
                    str(pid): pps_best_rank_map[pid]
                    for pid in candidate_hits
                },
            },
            "path_multiplicity": {
                "positive_sum": int(sum(pos_path_counts)),
                "positive_count": len(pos_path_counts),
                "negative_sum": int(sum(neg_path_counts)),
                "negative_count": len(neg_path_counts),
                "positive_mean": (
                    float(sum(pos_path_counts) / len(pos_path_counts))
                    if pos_path_counts else None
                ),
                "negative_mean": (
                    float(sum(neg_path_counts) / len(neg_path_counts))
                    if neg_path_counts else None
                ),
            },
            "spearman_path_count_vs_score": {
                "mes": corr_if_finite(mes_scores),
                "pps_on_mes": corr_if_finite(pps_mes_scores),
                "pps_best": corr_if_finite(pps_best_scores),
            },
        }

        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._users_written += 1

        self._current_uid = None
        self._truth = set()
        self._products = {}
        return record

    def close(self) -> None:
        if self._closed:
            return
        if self._current_uid is not None:
            raise RuntimeError(
                f"Cannot close: uid={self._current_uid} was not finished."
            )
        self._fh.close()
        self._closed = True

    def __enter__(self) -> "RankingFunnelWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
        else:
            try:
                self._fh.close()
            finally:
                self._closed = True

    @property
    def users_written(self) -> int:
        return self._users_written

    @property
    def paths_seen(self) -> int:
        return self._paths_seen
