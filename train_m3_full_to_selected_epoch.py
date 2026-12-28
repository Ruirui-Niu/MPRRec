from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

from m3_selector_utils import save_rng_sidecar, restore_rng_sidecar


class ReachedSelectedEpoch(RuntimeError):
    pass


def parse_wrapper_args(argv):
    p = argparse.ArgumentParser(add_help=False)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--stop_epoch", type=int)
    g.add_argument("--stop_epoch_file", type=str)
    p.add_argument("--base_module", type=str, default="train_RL_agent_m3")
    p.add_argument("--require_max_epochs", type=int, default=100)
    p.add_argument("--allow_existing_checkpoints", type=int, default=0)
    known, remaining = p.parse_known_args(argv)
    return known, remaining


def resolve_stop_epoch(a):
    if a.stop_epoch is not None:
        return int(a.stop_epoch)
    text = Path(a.stop_epoch_file).read_text(encoding="utf-8").strip()
    return int(text)


def main():
    wrapper_args, base_argv = parse_wrapper_args(sys.argv[1:])
    stop_epoch = resolve_stop_epoch(wrapper_args)

    if stop_epoch <= 0:
        raise ValueError("stop_epoch must be positive")
    if stop_epoch > wrapper_args.require_max_epochs:
        raise ValueError("stop_epoch exceeds declared max epoch budget")

    base = importlib.import_module(wrapper_args.base_module)

    original_train = base.train
    captured = {}

    def train_capture(args):
        captured["args"] = args

        if int(args.epochs) != int(wrapper_args.require_max_epochs):
            raise ValueError(
                "For scheduler consistency, pass --epochs %d, not %d. "
                "The wrapper will stop physically at epoch %d."
                % (
                    wrapper_args.require_max_epochs,
                    int(args.epochs),
                    stop_epoch,
                )
            )

        ckpt_dir = Path(args.checkpoint_dir)
        existing = list(ckpt_dir.glob("policy_model_epoch_*.ckpt"))
        if (
            existing
            and int(args.is_resume_from_checkpoint) == 0
            and not wrapper_args.allow_existing_checkpoints
        ):
            raise RuntimeError(
                "Final M3 directory already contains checkpoints. "
                "Use a new --name or explicitly pass "
                "--allow_existing_checkpoints 1."
            )
        return original_train(args)

    base.train = train_capture

    original_save_checkpoint = base.save_checkpoint

    def save_checkpoint_hook(checkpoint, checkpoint_path):
        checkpoint = dict(checkpoint)
        checkpoint["checkpoint_role"] = "m3_final_full_train"
        checkpoint["selected_epoch_from_validation"] = int(stop_epoch)
        checkpoint["declared_max_epoch_budget"] = int(
            wrapper_args.require_max_epochs
        )
        original_save_checkpoint(checkpoint, checkpoint_path)
        save_rng_sidecar(checkpoint_path)

        epoch = int(checkpoint.get("epoch", -1))
        if epoch >= stop_epoch:
            raise ReachedSelectedEpoch(
                "Reached validation-selected epoch %d" % stop_epoch
            )

    base.save_checkpoint = save_checkpoint_hook

    original_load_checkpoint = base.load_checkpoint

    def load_checkpoint_hook(path):
        ckpt = original_load_checkpoint(path)
        restore_rng_sidecar(path)
        return ckpt

    base.load_checkpoint = load_checkpoint_hook

    sys.argv = [sys.argv[0]] + base_argv

    print("=== Formal M3 full-train retraining ===")
    print("selected_epoch =", stop_epoch)
    print(
        "The base trainer must receive --epochs %d so its LR scheduler keeps "
        "the same horizon as the selector run." % wrapper_args.require_max_epochs
    )
    print(
        "This wrapper uses ORIGINAL full train labels and ORIGINAL kg.pkl. "
        "No selector artifacts are loaded."
    )

    try:
        base.main()
    except ReachedSelectedEpoch as e:
        print("[M3-final]", str(e))

    if "args" not in captured:
        raise RuntimeError("Base train() was never entered")

    final_ckpt = (
        Path(captured["args"].checkpoint_dir)
        / ("policy_model_epoch_%d.ckpt" % stop_epoch)
    )
    if not final_ckpt.exists():
        raise FileNotFoundError(final_ckpt)

    print("FINAL M3 CHECKPOINT:", final_ckpt)
    print(
        "Now evaluate this checkpoint ONCE on the untouched test split with "
        "test_RL_agent_m3_funnel.py --run_path true."
    )


if __name__ == "__main__":
    main()
