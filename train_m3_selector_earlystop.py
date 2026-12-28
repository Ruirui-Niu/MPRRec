from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import pickle
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from m3_selector_utils import (
    analyze_validation_candidate_paths,
    append_history_csv,
    capture_rng_state,
    is_better_candidate_checkpoint,
    load_pickle,
    restore_rng_sidecar,
    restore_rng_state,
    save_rng_sidecar,
)


class EarlyStopTraining(RuntimeError):
    pass


def parse_wrapper_args(argv):
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--selector_dir", type=str, required=True)
    p.add_argument("--base_module", type=str, default="train_RL_agent_m3")
    p.add_argument("--eval_module", type=str, default="test_RL_agent_m3_funnel")
    p.add_argument("--eval_start_epoch", type=int, default=5)
    p.add_argument("--eval_every", type=int, default=3)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--recall_min_delta_pp", type=float, default=0.05)
    p.add_argument("--hr_min_delta_pp", type=float, default=0.05)
    p.add_argument("--tie_window_pp", type=float, default=0.05)
    p.add_argument("--candidate_count_min_delta", type=float, default=1.0)
    p.add_argument("--val_topk", type=int, nargs=3, default=[10, 10, 12])
    p.add_argument("--keep_val_paths", type=int, default=0)
    p.add_argument("--resume_selector_state", type=int, default=1)
    known, remaining = p.parse_known_args(argv)
    return known, remaining


def patch_environment_load_kg(base_module, selector_kg_path):
    env_cls = base_module.BatchKGEnvironment
    env_mod = importlib.import_module(env_cls.__module__)

    if not hasattr(env_mod, "load_kg"):
        raise AttributeError(
            "Environment module %s has no load_kg global to patch" % env_cls.__module__
        )

    original_load_kg = env_mod.load_kg

    def selector_load_kg(dataset):
        with open(selector_kg_path, "rb") as f:
            return pickle.load(f)

    env_mod.load_kg = selector_load_kg
    return env_mod, original_load_kg


class ValidationController:
    def __init__(self, wrapper_args, base, evalmod, selector_train, selector_val):
        self.a = wrapper_args
        self.base = base
        self.evalmod = evalmod
        self.selector_train = selector_train
        self.selector_val = selector_val

        self.selector_dir = Path(wrapper_args.selector_dir)
        self.val_dir = self.selector_dir / "validation"
        self.val_dir.mkdir(parents=True, exist_ok=True)
        self.best_dir = self.selector_dir / "best"
        self.best_dir.mkdir(parents=True, exist_ok=True)

        self.history_csv = self.val_dir / "validation_history.csv"
        self.state_json = self.selector_dir / "early_stop_state.json"
        self.selected_epoch_txt = self.selector_dir / "selected_epoch.txt"

        self.base_args = None
        self.best_metrics = None
        self.best_epoch = None
        self.bad_evals = 0
        self.validation_evals = 0

        if wrapper_args.resume_selector_state and self.state_json.exists():
            self._restore_state()

    def _restore_state(self):
        with open(self.state_json, "r", encoding="utf-8") as f:
            s = json.load(f)
        self.best_metrics = s.get("best_metrics")
        self.best_epoch = s.get("best_epoch")
        self.bad_evals = int(s.get("bad_evals", 0))
        self.validation_evals = int(s.get("validation_evals", 0))
        print("[M3-selector] restored early-stop state:", s)

    def _save_state(self, stopped=False, stop_epoch=None):
        payload = {
            "best_epoch": self.best_epoch,
            "best_metrics": self.best_metrics,
            "bad_evals": self.bad_evals,
            "validation_evals": self.validation_evals,
            "stopped": bool(stopped),
            "stop_epoch": stop_epoch,
            "rule": {
                "primary": "validation candidate recall",
                "secondary": "validation candidate HR",
                "tertiary": "smaller eligible candidate pool when tied",
                "eval_start_epoch": self.a.eval_start_epoch,
                "eval_every": self.a.eval_every,
                "patience": self.a.patience,
                "recall_min_delta_pp": self.a.recall_min_delta_pp,
                "hr_min_delta_pp": self.a.hr_min_delta_pp,
                "tie_window_pp": self.a.tie_window_pp,
                "candidate_count_min_delta": self.a.candidate_count_min_delta,
            },
        }
        with open(self.state_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        if self.best_epoch is not None:
            self.selected_epoch_txt.write_text(str(self.best_epoch) + "\n", encoding="utf-8")

    def capture_base_args(self, args):
        self.base_args = args

    def should_evaluate(self, epoch):
        if epoch < self.a.eval_start_epoch:
            return False
        return ((epoch - self.a.eval_start_epoch) % self.a.eval_every) == 0

    def make_eval_args(self):
        if self.base_args is None:
            raise RuntimeError("Base training args have not been captured")

        e = copy.copy(self.base_args)
        e.topk = list(self.a.val_topk)
        e.run_path = True
        e.run_eval = False
        e.add_products = False
        e.MES_score_option = 1
        e.PAS_score_option = 1
        e.is_only_run_specific_epoch = 1
        e.is_resume_from_checkpoint = 0
        e.run_number = 1
        e.users = None
        e.run_funnel = False
        e.funnel_max_k = 50
        return e

    def evaluate_checkpoint(self, checkpoint_path, epoch):
        path_file = self.val_dir / ("policy_paths_val_epoch_%d.pkl" % epoch)
        eval_args = self.make_eval_args()

        state_before_val = capture_rng_state()
        try:
            self.evalmod.predict_paths(
                str(checkpoint_path),
                str(path_file),
                self.selector_val,
                eval_args,
            )
            metrics = analyze_validation_candidate_paths(
                str(path_file),
                self.selector_val,
                self.selector_train,
            )
        finally:
            restore_rng_state(state_before_val)

        metrics["epoch"] = int(epoch)
        return metrics, path_file

    def on_checkpoint_saved(self, checkpoint, checkpoint_path):
        epoch = int(checkpoint.get("epoch", -1))
        save_rng_sidecar(checkpoint_path)

        if not self.should_evaluate(epoch):
            return

        metrics, path_file = self.evaluate_checkpoint(checkpoint_path, epoch)
        self.validation_evals += 1

        improved, reason = is_better_candidate_checkpoint(
            metrics,
            self.best_metrics,
            recall_min_delta_pp=self.a.recall_min_delta_pp,
            hr_min_delta_pp=self.a.hr_min_delta_pp,
            tie_window_pp=self.a.tie_window_pp,
            candidate_count_min_delta=self.a.candidate_count_min_delta,
        )

        row = {
            "epoch": epoch,
            "candidate_recall_mean_pct": metrics["candidate_recall_mean_pct"],
            "candidate_hit_ratio_pct": metrics["candidate_hit_ratio_pct"],
            "avg_unique_candidate_products_eligible": metrics[
                "avg_unique_candidate_products_eligible"
            ],
            "avg_unique_candidate_products_raw": metrics[
                "avg_unique_candidate_products_raw"
            ],
            "users_with_candidate_pct": metrics["users_with_candidate_pct"],
            "users_with_legal_path_pct": metrics["users_with_legal_path_pct"],
            "legal_product_path_rate_pct": metrics["legal_product_path_rate_pct"],
            "mean_legal_path_hops": metrics["mean_legal_path_hops"],
            "total_product_paths": metrics["total_product_paths"],
            "improved": int(improved),
            "improvement_reason": reason,
            "bad_evals_before_update": self.bad_evals,
        }
        append_history_csv(self.history_csv, row)

        print(
            "[M3-selector] epoch=%d | val_candidate_recall=%.6f | "
            "val_candidate_HR=%.6f | eligible_candidates=%.3f | "
            "legal_path_rate=%.6f | improved=%s | reason=%s"
            % (
                epoch,
                metrics["candidate_recall_mean_pct"],
                metrics["candidate_hit_ratio_pct"],
                metrics["avg_unique_candidate_products_eligible"],
                metrics["legal_product_path_rate_pct"],
                improved,
                reason,
            )
        )

        if improved:
            self.best_metrics = metrics
            self.best_epoch = epoch
            self.bad_evals = 0

            best_ckpt = self.best_dir / "policy_model_best.ckpt"
            shutil.copy2(checkpoint_path, best_ckpt)
            rng_src = str(checkpoint_path) + ".rng.pkl"
            if os.path.exists(rng_src):
                shutil.copy2(rng_src, str(best_ckpt) + ".rng.pkl")

            with open(self.best_dir / "best_validation_metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2)
        else:
            self.bad_evals += 1

        if not self.a.keep_val_paths:
            try:
                os.remove(path_file)
            except FileNotFoundError:
                pass

        self._save_state(stopped=False, stop_epoch=None)

        if self.bad_evals >= self.a.patience:
            self._save_state(stopped=True, stop_epoch=epoch)
            raise EarlyStopTraining(
                "Validation early stopping at epoch %d; best epoch=%s"
                % (epoch, self.best_epoch)
            )

    def finalize_max_epochs(self):
        self._save_state(stopped=True, stop_epoch=None)


def main():
    wrapper_args, base_argv = parse_wrapper_args(sys.argv[1:])
    selector_dir = Path(wrapper_args.selector_dir)

    train_labels_path = selector_dir / "selector_train_labels.pkl"
    val_labels_path = selector_dir / "selector_val_labels.pkl"
    selector_kg_path = selector_dir / "selector_kg.pkl"
    manifest_path = selector_dir / "selector_manifest.json"

    for p in [train_labels_path, val_labels_path, selector_kg_path, manifest_path]:
        if not p.exists():
            raise FileNotFoundError(
                "%s missing. Run prepare_m3_selector_split.py first." % p
            )

    selector_train = load_pickle(train_labels_path)
    selector_val = load_pickle(val_labels_path)

    base = importlib.import_module(wrapper_args.base_module)
    evalmod = importlib.import_module(wrapper_args.eval_module)



    env_mod, original_env_load_kg = patch_environment_load_kg(base, selector_kg_path)


    original_base_load_labels = base.load_labels

    def selector_load_labels(dataset, mode="train"):
        if mode == "train":
            return selector_train
        return original_base_load_labels(dataset, mode)

    base.load_labels = selector_load_labels


    if hasattr(base, "ActorCritic"):
        evalmod.ActorCritic = base.ActorCritic

    controller = ValidationController(
        wrapper_args, base, evalmod, selector_train, selector_val
    )

    original_train = base.train

    def train_capture(args):
        controller.capture_base_args(args)
        return original_train(args)

    base.train = train_capture


    original_save_checkpoint = base.save_checkpoint

    def save_checkpoint_hook(checkpoint, checkpoint_path):

        checkpoint = dict(checkpoint)
        checkpoint["checkpoint_role"] = "m3_selector_only_not_final"
        checkpoint["selector_dir"] = str(selector_dir)

        original_save_checkpoint(checkpoint, checkpoint_path)
        controller.on_checkpoint_saved(checkpoint, checkpoint_path)

    base.save_checkpoint = save_checkpoint_hook

    original_load_checkpoint = base.load_checkpoint

    def load_checkpoint_hook(path):
        ckpt = original_load_checkpoint(path)
        restore_rng_sidecar(path)
        return ckpt

    base.load_checkpoint = load_checkpoint_hook

    sys.argv = [sys.argv[0]] + base_argv

    print("[M3-selector] Using base module:", wrapper_args.base_module)
    print("[M3-selector] Using eval module:", wrapper_args.eval_module)
    print("[M3-selector] Validation users:", len(selector_val))
    print("[M3-selector] TEST LABELS ARE NOT USED FOR CHECKPOINT SELECTION.")
    print(
        "[M3-selector] IMPORTANT: keep --epochs 100 (or your declared max budget). "
        "Early stopping interrupts training without changing the LR horizon."
    )

    try:
        base.main()
        controller.finalize_max_epochs()
    except EarlyStopTraining as e:
        print("[M3-selector]", str(e))
    finally:

        env_mod.load_kg = original_env_load_kg

    if controller.best_epoch is None:
        raise RuntimeError("No validation evaluation was completed.")

    print("=== M3 selector finished ===")
    print("selected_epoch =", controller.best_epoch)
    print("selected_epoch_file =", controller.selected_epoch_txt)
    print("best selector checkpoint =", controller.best_dir / "policy_model_best.ckpt")
    print(
        "DO NOT use the selector checkpoint for the final test. "
        "Retrain on the complete original train set to selected_epoch."
    )


if __name__ == "__main__":
    main()
