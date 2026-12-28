from __future__ import absolute_import, division, print_function

import os
import argparse
from collections import namedtuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

from knowledge_graph import *
from kg_env_m3 import BatchKGEnvironment
from utils import *


logger = None

SavedAction = namedtuple(
    "SavedAction",
    ["log_prob", "short_value", "long_value", "valid_mask"],
)


class ActorCritic(nn.Module):

    def __init__(
        self,
        state_dim,
        act_dim,
        gamma=0.99,
        gamma_short=0.70,
        hidden_sizes=(512, 256),
        critic_mix=0.35,
        dropout=0.5,
        use_dual_critic=1,
    ):
        super(ActorCritic, self).__init__()
        self.state_dim = int(state_dim)
        self.act_dim = int(act_dim)
        self.gamma = float(gamma)
        self.gamma_short = float(gamma_short)
        self.critic_mix = float(np.clip(critic_mix, 0.0, 1.0))
        self.dropout = float(dropout)
        self.use_dual_critic = bool(int(use_dual_critic))

        self.l1 = nn.Linear(self.state_dim, hidden_sizes[0])
        self.l2 = nn.Linear(hidden_sizes[0], hidden_sizes[1])
        self.actor = nn.Linear(hidden_sizes[1], self.act_dim)

        self.critic_short = nn.Linear(hidden_sizes[1], 1)
        self.critic_long = nn.Linear(hidden_sizes[1], 1)

        self.saved_actions = []
        self.short_rewards = []
        self.long_rewards = []
        self.entropy = []

    @staticmethod
    def _safe_mask(act_mask):
        mask = act_mask.bool().clone()
        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            mask[empty_rows, 0] = True
        return mask

    def _encode(self, state):
        x = self.l1(state)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.l2(x)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward_dual(self, inputs, device=None, is_debug=0):
        state, act_mask = inputs
        if device is None:
            device = next(self.parameters()).device

        state = state.to(device)
        act_mask = act_mask.to(device)
        mask = self._safe_mask(act_mask)

        x = self._encode(state)
        actor_logits = self.actor(x)
        actor_logits = actor_logits.masked_fill(~mask, -1e9)
        act_probs = F.softmax(actor_logits, dim=-1)

        short_value = self.critic_short(x)
        long_value = self.critic_long(x)

        if is_debug:
            print("actor_logits:", actor_logits)
            print("act_probs:", act_probs)
            print("short_value:", short_value)
            print("long_value:", long_value)

        return act_probs, short_value, long_value

    def forward(self, inputs, device=None, is_debug=0):
        probs, short_value, long_value = self.forward_dual(
            inputs, device=device, is_debug=is_debug
        )
        if self.use_dual_critic:
            value = (
                self.critic_mix * short_value
                + (1.0 - self.critic_mix) * long_value
            )
        else:
            value = long_value
        return probs, value

    def select_action(
        self,
        batch_states,
        batch_action_mask,
        valid_mask=None,
        device="cpu",
        is_debug=0,
    ):
        state = torch.as_tensor(
            batch_states, dtype=torch.float32, device=device
        )
        act_mask = torch.as_tensor(
            batch_action_mask, dtype=torch.uint8, device=device
        )

        probs, short_value, long_value = self.forward_dual(
            (state, act_mask), device=device, is_debug=is_debug
        )
        distribution = Categorical(probs)
        actions = distribution.sample()

        mask = self._safe_mask(act_mask)
        valid_action = mask.gather(1, actions.view(-1, 1)).view(-1)
        actions[~valid_action] = 0

        if valid_mask is None:
            valid_mask = torch.ones(
                state.shape[0], dtype=torch.float32, device=device
            )
        else:
            valid_mask = torch.as_tensor(
                valid_mask, dtype=torch.float32, device=device
            )

        self.saved_actions.append(
            SavedAction(
                distribution.log_prob(actions),
                short_value,
                long_value,
                valid_mask,
            )
        )
        self.entropy.append(distribution.entropy())

        return actions.detach().cpu().numpy().tolist()

    @staticmethod
    def _discounted_returns(rewards, gamma):
        returns = rewards.clone()
        num_steps = returns.shape[1]
        for i in range(1, num_steps):
            idx = num_steps - i - 1
            returns[:, idx] += gamma * returns[:, idx + 1]
        return returns

    def clear_buffers(self):
        del self.saved_actions[:]
        del self.short_rewards[:]
        del self.long_rewards[:]
        del self.entropy[:]

    def update(
        self,
        optimizer,
        device,
        ent_weight,
        value_loss_coef=0.5,
        max_grad_norm=5.0,
    ):
        if len(self.short_rewards) == 0:
            self.clear_buffers()
            return 0.0, 0.0, 0.0, 0.0, 0.0

        short_rewards = torch.as_tensor(
            np.vstack(self.short_rewards).T,
            dtype=torch.float32,
            device=device,
        )
        long_rewards = torch.as_tensor(
            np.vstack(self.long_rewards).T,
            dtype=torch.float32,
            device=device,
        )

        short_returns = self._discounted_returns(
            short_rewards, self.gamma_short
        )
        long_returns = self._discounted_returns(
            long_rewards, self.gamma
        )
        combined_rewards = (
            self.critic_mix * short_rewards
            + (1.0 - self.critic_mix) * long_rewards
        )
        combined_returns = self._discounted_returns(
            combined_rewards, self.gamma
        )

        actor_sum = torch.tensor(0.0, device=device)
        short_critic_sum = torch.tensor(0.0, device=device)
        long_critic_sum = torch.tensor(0.0, device=device)
        entropy_sum = torch.tensor(0.0, device=device)
        denom = torch.tensor(0.0, device=device)

        for step, saved in enumerate(self.saved_actions):
            mask = saved.valid_mask
            short_value = saved.short_value.squeeze(1)
            long_value = saved.long_value.squeeze(1)

            if self.use_dual_critic:
                short_adv = short_returns[:, step] - short_value
                long_adv = long_returns[:, step] - long_value
                advantage = (
                    self.critic_mix * short_adv
                    + (1.0 - self.critic_mix) * long_adv
                )

                short_critic_sum = short_critic_sum + (
                    F.smooth_l1_loss(
                        short_value,
                        short_returns[:, step],
                        reduction="none",
                    )
                    * mask
                ).sum()

                long_critic_sum = long_critic_sum + (
                    F.smooth_l1_loss(
                        long_value,
                        long_returns[:, step],
                        reduction="none",
                    )
                    * mask
                ).sum()
            else:
                advantage = combined_returns[:, step] - long_value
                # Single-critic ablation: use the long critic head as the only
                # value function for the combined short/long reward.
                long_critic_sum = long_critic_sum + (
                    F.smooth_l1_loss(
                        long_value,
                        combined_returns[:, step],
                        reduction="none",
                    )
                    * mask
                ).sum()

            actor_sum = actor_sum + (
                -saved.log_prob * advantage.detach() * mask
            ).sum()

            entropy_sum = entropy_sum + (
                -self.entropy[step] * mask
            ).sum()
            denom = denom + mask.sum()

        denom = torch.clamp(denom, min=1.0)

        actor_loss = actor_sum / denom
        short_critic_loss = short_critic_sum / denom
        long_critic_loss = long_critic_sum / denom
        entropy_loss = entropy_sum / denom

        if self.use_dual_critic:
            critic_loss = (
                self.critic_mix * short_critic_loss
                + (1.0 - self.critic_mix) * long_critic_loss
            )
        else:
            critic_loss = long_critic_loss

        loss = (
            actor_loss
            + float(value_loss_coef) * critic_loss
            + float(ent_weight) * entropy_loss
        )

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.parameters(), float(max_grad_norm)
        )
        optimizer.step()

        out = (
            float(loss.item()),
            float(actor_loss.item()),
            float(short_critic_loss.item()),
            float(long_critic_loss.item()),
            float(entropy_loss.item()),
        )
        self.clear_buffers()
        return out


class ACDataLoader(object):
    def __init__(self, uids, batch_size):
        self.uids = np.asarray(uids)
        self.num_users = len(uids)
        self.batch_size = int(batch_size)
        self.reset()

    def reset(self):
        self._rand_perm = np.random.permutation(self.num_users)
        self._start_idx = 0
        self._has_next = True

    def has_next(self):
        return self._has_next

    def get_batch(self):
        if not self._has_next:
            return None
        end_idx = min(self._start_idx + self.batch_size, self.num_users)
        batch_idx = self._rand_perm[self._start_idx:end_idx]
        batch_uids = self.uids[batch_idx]
        self._has_next = end_idx < self.num_users
        self._start_idx = end_idx
        return batch_uids.tolist()


def _make_env(args):
    return BatchKGEnvironment(
        args.dataset,
        args.max_acts,
        max_path_len=args.max_path_len,
        state_history=args.state_history,
        dynamic_pruning=args.dynamic_pruning,
        strict_path_filter=args.strict_path_filter,
        prune_min_acts=args.prune_min_acts,
        prune_max_acts=args.prune_max_acts,
        prune_temperature=args.prune_temperature,
        prune_kge_weight=args.prune_kge_weight,
        prune_pattern_weight=args.prune_pattern_weight,
        preserve_relation_diversity=args.preserve_relation_diversity,
        guided_reserve_ratio=args.guided_reserve_ratio,
        guided_bonus=args.guided_bonus,
        prefix_bonus=args.prefix_bonus,
        target_bonus=args.target_bonus,
        terminal_affinity_weight=args.terminal_affinity_weight,
        short_reward_mix=args.critic_mix,
    )


def _make_model(env, args):
    return ActorCritic(
        env.state_dim,
        env.act_dim,
        gamma=args.gamma,
        gamma_short=args.gamma_short,
        hidden_sizes=args.hidden,
        critic_mix=args.critic_mix,
        dropout=args.network_dropout,
        use_dual_critic=args.use_dual_critic,
    ).to(args.device)


def train(args):
    env = _make_env(args)
    is_debug = args.debug

    uids = list(env.kg(USER).keys())
    if is_debug == 1:
        uids = uids[:2]

    train_labels = load_labels(args.dataset, "train")
    train_labels = {
        uid: list(train_labels[uid])
        for uid in uids
        if uid in train_labels
    }
    uids = list(train_labels.keys())


    targets_per_epoch = int(sum(len(labels) for labels in train_labels.values()))

    total_target_exposures = max(1,int(args.epochs) * targets_per_epoch)

    processed_targets = 0

    dataloader = ACDataLoader(uids, args.batch_size)


    model = _make_model(env, args)
    logger.info(
        "Parameters: {}".format([name for name, _ in model.named_parameters()])
    )
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    total_losses = []
    total_actor_losses = []
    total_short_vlosses = []
    total_long_vlosses = []
    total_entropy = []
    total_rewards = []
    total_short_rewards = []
    total_long_rewards = []



    step = 0
    start_epoch = 1

    latest_checkpoint_file = get_latest_file(args.checkpoint_dir, r"/*.ckpt")

    if (args.is_resume_from_checkpoint == 1 and latest_checkpoint_file is not None):
        print("latest_checkpoint_file:", latest_checkpoint_file)
        checkpoint = load_checkpoint(latest_checkpoint_file)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        step = int(checkpoint.get("step", 0))
        start_epoch = int(checkpoint["epoch"]) + 1

        processed_targets = int(checkpoint.get("processed_targets",(start_epoch - 1) * targets_per_epoch))
        logger.info("Resumed M3 checkpoint from {}".format(latest_checkpoint_file))


    for epoch in range(start_epoch, args.epochs + 1):
        dataloader.reset()
        model.train()

        while dataloader.has_next():
            batch_uids = dataloader.get_batch()

            batch_labels = {
                uid: list(train_labels[uid])
                for uid in batch_uids
                if uid in train_labels
            }
            if not batch_labels:
                continue

            max_label_len = max(len(v) for v in batch_labels.values())
            for uid in batch_labels:
                batch_labels[uid].extend(
                    [-9999] * (max_label_len - len(batch_labels[uid]))
                )

            for label_pos in range(max_label_len):
                target_map = {
                    uid: batch_labels[uid][label_pos]
                    for uid in batch_labels
                }
                valid_mask = np.asarray(
                    [
                        1.0 if target_map[uid] != -9999 else 0.0
                        for uid in target_map
                    ],
                    dtype=np.float32,
                )
                if valid_mask.sum() <= 0:
                    continue

                (
                    batch_state,
                    batch_path,
                    batch_action,
                    batch_reward,
                    batch_actions_actual_idx,
                    done,
                ) = env.reset(
                    target_map, is_train=1, is_debug=is_debug
                )

                done = False
                while not done:
                    batch_act_mask = env.batch_action_mask(
                        dropout=args.act_dropout
                    )

                    batch_act_idx = model.select_action(
                        batch_state,
                        batch_act_mask,
                        valid_mask=valid_mask,
                        device=args.device,
                        is_debug=is_debug,
                    )

                    (
                        batch_state,
                        batch_path,
                        batch_action,
                        batch_curr_reward,
                        batch_short_reward,
                        batch_long_reward,
                        batch_rewards,
                        batch_actions_actual_idx,
                        done,
                    ) = env.batch_step_dual(
                        batch_act_idx,
                        target_map,
                        is_train=1,
                        is_debug=is_debug,
                    )

                    model.short_rewards.append(batch_short_reward)
                    model.long_rewards.append(batch_long_reward)

 
                progress = min(float(processed_targets)/ float(total_target_exposures),1.0)
                lr = float(args.lr * max(1e-4,1.0 - progress))

                for pg in optimizer.param_groups:
                    pg["lr"] = lr   


                # Reward logs are masked to real user-target episodes.
                norm = max(valid_mask.sum(), 1.0)
                total_rewards.append(
                    float(np.sum(batch_curr_reward * valid_mask) / norm)
                )
                total_short_rewards.append(
                    float(np.sum(batch_short_reward * valid_mask) / norm)
                )
                total_long_rewards.append(
                    float(np.sum(batch_long_reward * valid_mask) / norm)
                )


                (loss,actor_loss,short_vloss,long_vloss,entropy_loss,) = model.update(optimizer,args.device,args.ent_weight,value_loss_coef=args.value_loss_coef,max_grad_norm=args.max_grad_norm,)

                total_losses.append(loss)
                total_actor_losses.append(actor_loss)
                total_short_vlosses.append(short_vloss)
                total_long_vlosses.append(long_vloss)
                total_entropy.append(entropy_loss)

                # Number of actual user-target episodes used in this update.
                processed_targets += int(valid_mask.sum())

                # Number of optimizer updates, retained for logging/checkpointing.
                step += 1


                if (
                    step > 0
                    and step % args.steps_per_checkpoint == 0
                ):
                    prune_stats = env.consume_pruning_statistics()
                    logger.info(
                        "epoch/step={}/{} | loss={:.5f} | "
                        "actor={:.5f} | short_v={:.5f} | "
                        "long_v={:.5f} | entropy={:.5f} | "
                        "reward={:.5f} | short_r={:.5f} | "
                        "long_r={:.5f} | lr={:.6g} | "
                        "lr_progress={:.4f} | "
                        "acts_before={:.2f} | acts_after={:.2f} | "
                        "budget={:.2f}".format(
                            epoch,
                            step,
                            np.mean(total_losses),
                            np.mean(total_actor_losses),
                            np.mean(total_short_vlosses),
                            np.mean(total_long_vlosses),
                            np.mean(total_entropy),
                            np.mean(total_rewards),
                            np.mean(total_short_rewards),
                            np.mean(total_long_rewards),
                            lr,
                            progress,
                            prune_stats["avg_before"],
                            prune_stats["avg_after"],
                            prune_stats["avg_budget"],  
                        )
                    )
                    total_losses = []
                    total_actor_losses = []
                    total_short_vlosses = []
                    total_long_vlosses = []
                    total_entropy = []
                    total_rewards = []
                    total_short_rewards = []
                    total_long_rewards = []


        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            # Number of optimizer updates.
            "step": step,
            # Scheduler state: number of real user-target episodes processed.
            "processed_targets": processed_targets,
            # Save these as diagnostics as well.
            "targets_per_epoch": targets_per_epoch,
            "total_target_exposures": total_target_exposures,
            "m3_config": {
                "dynamic_pruning": args.dynamic_pruning,
                "strict_path_filter": args.strict_path_filter,
                "prune_min_acts": args.prune_min_acts,
                "prune_max_acts": args.prune_max_acts,
                "critic_mix": args.critic_mix,
                "gamma_short": args.gamma_short,
                "value_loss_coef": args.value_loss_coef,
                "use_dual_critic": args.use_dual_critic,
                # Record scheduler implementation for reproducibility.
                "lr_scheduler": "linear_target_exposure",
            },
        }


        policy_file = "{}/policy_model_epoch_{}.ckpt".format(
            args.checkpoint_dir, epoch
        )
        logger.info("Save M3 model to " + policy_file)
        save_checkpoint(checkpoint, policy_file)


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default=BEAUTY,
        help="One of {beauty, cd, cell, cloth}.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="train_RL_agent_M3",
        help="Output directory name.",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_acts", type=int, default=250)
    parser.add_argument("--max_path_len", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gamma_short", type=float, default=0.70)
    parser.add_argument("--ent_weight", type=float, default=0.001)
    parser.add_argument(
        "--act_dropout",
        type=float,
        default=0.5,
        help="Action dropout; paper default is 0.5.",
    )
    parser.add_argument(
        "--network_dropout",
        type=float,
        default=0.5,
        help="MLP dropout.",
    )
    parser.add_argument("--state_history", type=int, default=1)
    parser.add_argument(
        "--hidden", type=int, nargs=2, default=[512, 256]
    )
    parser.add_argument("--max_grad_norm", type=float, default=5.0)

    # M3: explainability-constrained dynamic pruning
    parser.add_argument("--dynamic_pruning", type=int, default=1)
    parser.add_argument("--strict_path_filter", type=int, default=1)
    parser.add_argument("--prune_min_acts", type=int, default=48)
    parser.add_argument("--prune_max_acts", type=int, default=128)
    parser.add_argument("--prune_temperature", type=float, default=0.5)
    parser.add_argument("--prune_kge_weight", type=float, default=0.75)
    parser.add_argument("--prune_pattern_weight", type=float, default=0.25)
    parser.add_argument(
        "--preserve_relation_diversity", type=int, default=1
    )
    parser.add_argument("--guided_reserve_ratio", type=float, default=0.25)

    # M3: dual rewards / dual critics
    parser.add_argument("--guided_bonus", type=float, default=1.0)
    parser.add_argument("--prefix_bonus", type=float, default=0.20)
    parser.add_argument("--target_bonus", type=float, default=2.0)
    parser.add_argument(
        "--terminal_affinity_weight", type=float, default=1.0
    )
    parser.add_argument(
        "--critic_mix",
        type=float,
        default=0.35,
        help="Weight of short-horizon critic/reward.",
    )
    parser.add_argument(
        "--value_loss_coef", type=float, default=0.5
    )
    parser.add_argument(
        "--use_dual_critic",
        type=int,
        default=1,
        help="1=two critics, 0=single-critic component ablation.",
    )

    parser.add_argument(
        "--steps_per_checkpoint", type=int, default=5000
    )
    parser.add_argument(
        "--checkpoint_folder", type=str, default="checkpoint"
    )
    parser.add_argument("--log_folder", type=str, default="log")
    parser.add_argument(
        "--log_file_name", type=str, default="train_log.txt"
    )
    parser.add_argument(
        "--is_resume_from_checkpoint", type=int, default=0
    )
    parser.add_argument("--logging_mode", type=str, default="a")
    parser.add_argument("--debug", type=int, default=0)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    args.device = (
        torch.device("cuda:0")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    print("args.gpu:", args.gpu)
    print("torch.cuda.is_available():", torch.cuda.is_available())
    print("args.device:", args.device)

    args.dir = "{}/{}".format(TMP_DIR[args.dataset], args.name)
    os.makedirs(args.dir, exist_ok=True)

    args.checkpoint_dir = "{}/{}".format(
        args.dir, args.checkpoint_folder
    )
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    args.log_dir = "{}/{}".format(args.dir, args.log_folder)
    os.makedirs(args.log_dir, exist_ok=True)

    global logger
    logger = get_logger(
        args.log_dir + "/" + args.log_file_name,
        mode=args.logging_mode,
    )
    logger.info(args)

    set_random_seed(args.seed)
    train(args)


if __name__ == "__main__":
    main()
