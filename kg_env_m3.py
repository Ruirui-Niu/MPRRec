from __future__ import absolute_import, division, print_function

import math
import numpy as np

from knowledge_graph import *
from utils import *


class KGState(object):

    def __init__(self, embed_size, history_len=1):
        self.embed_size = embed_size
        self.history_len = history_len
        if history_len == 0:
            self.dim = 2 * embed_size
        elif history_len == 1:
            self.dim = 4 * embed_size
        elif history_len == 2:
            self.dim = 6 * embed_size
        else:
            raise ValueError("history_len must be one of {0, 1, 2}")

    def __call__(
        self,
        user_embed,
        node_embed,
        last_node_embed,
        last_relation_embed,
        older_node_embed,
        older_relation_embed,
    ):
        if self.history_len == 0:
            return np.concatenate([user_embed, node_embed])
        if self.history_len == 1:
            return np.concatenate(
                [user_embed, node_embed, last_node_embed, last_relation_embed]
            )
        return np.concatenate(
            [
                user_embed,
                node_embed,
                last_node_embed,
                last_relation_embed,
                older_node_embed,
                older_relation_embed,
            ]
        )


class BatchKGEnvironment(object):

    GUIDED_PATTERN_IDS = [1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]

    def __init__(
        self,
        dataset_str,
        max_acts,
        max_path_len=3,
        state_history=1,
        dynamic_pruning=1,
        strict_path_filter=1,
        prune_min_acts=48,
        prune_max_acts=128,
        prune_temperature=0.5,
        prune_kge_weight=0.75,
        prune_pattern_weight=0.25,
        preserve_relation_diversity=1,
        guided_reserve_ratio=0.25,
        guided_bonus=1.0,
        prefix_bonus=0.20,
        target_bonus=2.0,
        terminal_affinity_weight=1.0,
        short_reward_mix=0.35,
    ):
        self.dataset = dataset_str
        self.max_acts = int(max_acts)
        self.act_dim = self.max_acts + 1  # index 0 is reserved for self-loop
        self.max_num_nodes = int(max_path_len) + 1

        self.dynamic_pruning = bool(int(dynamic_pruning))
        self.strict_path_filter = bool(int(strict_path_filter))
        self.prune_min_acts = max(1, int(prune_min_acts))
        self.prune_max_acts = max(1, min(int(prune_max_acts), self.max_acts))
        if self.prune_min_acts > self.prune_max_acts:
            self.prune_min_acts = self.prune_max_acts

        self.prune_temperature = max(float(prune_temperature), 1e-6)
        self.prune_kge_weight = max(float(prune_kge_weight), 0.0)
        self.prune_pattern_weight = max(float(prune_pattern_weight), 0.0)
        denom = self.prune_kge_weight + self.prune_pattern_weight
        if denom <= 0:
            self.prune_kge_weight, self.prune_pattern_weight = 1.0, 0.0
        else:
            self.prune_kge_weight /= denom
            self.prune_pattern_weight /= denom

        self.preserve_relation_diversity = bool(int(preserve_relation_diversity))
        self.guided_reserve_ratio = float(np.clip(guided_reserve_ratio, 0.0, 1.0))

        self.guided_bonus = float(guided_bonus)
        self.prefix_bonus = float(prefix_bonus)
        self.target_bonus = float(target_bonus)
        self.terminal_affinity_weight = float(terminal_affinity_weight)
        self.short_reward_mix = float(np.clip(short_reward_mix, 0.0, 1.0))

        self.kg = load_kg(dataset_str)
        self.embeds = load_embed(dataset_str)
        self.embed_size = self.embeds[USER].shape[1]
        self.embeds[SELF_LOOP] = (np.zeros(self.embed_size, dtype=np.float32), 0.0)

        self.state_gen = KGState(self.embed_size, history_len=state_history)
        self.state_dim = self.state_gen.dim

        # Baseline-compatible user-product scaling used by _get_reward().
        u_p_scores = np.dot(
            self.embeds[USER] + self.embeds[PURCHASE][0],
            self.embeds[PRODUCT].T,
        )
        self.u_p_scales = np.max(u_p_scores, axis=1)

        self.patterns = []
        for pattern_id in range(1, 24):
            pattern = PATH_PATTERN[pattern_id]
            relations = tuple([SELF_LOOP] + [v[0] for v in pattern[1:]])
            self.patterns.append(relations)

        self._heuristic_cache = {}
        self._reset_pruning_statistics()

        self._batch_path = None
        self._batch_curr_actions = None
        self._batch_curr_state = None
        self._batch_curr_reward = None
        self._batch_curr_actions_actual = None
        self._batch_curr_actions_actual_idx = None
        self._batch_rewards = None
        self._batch_short_rewards = None
        self._batch_long_rewards = None
        self._batch_curr_further_processing = None
        self._batch_action_dict = {}
        self._done = False

    # ---------------------------------------------------------------------
    # Pattern utilities
    # ---------------------------------------------------------------------
    @staticmethod
    def _is_prefix(prefix, full):
        prefix = tuple(prefix)
        full = tuple(full)
        return len(prefix) <= len(full) and full[: len(prefix)] == prefix

    def _path_relations(self, path):
        return tuple(v[0] for v in path)

    def _is_valid_prefix(self, path, candidate_relation=None):
        relations = self._path_relations(path)
        if candidate_relation is not None:
            relations = relations + (candidate_relation,)
        return any(self._is_prefix(relations, pattern) for pattern in self.patterns)

    def _is_complete_pattern(self, path):
        return self._path_relations(path) in self.patterns

    def _has_pattern(self, path, is_debug=0):
        result = self._is_complete_pattern(path)
        if is_debug:
            print("pattern:", self._path_relations(path))
            print("is complete legal pattern:", result)
        return result

    def _batch_has_pattern(self, batch_path, is_debug=0):
        return [self._has_pattern(path, is_debug) for path in batch_path]

    def _pattern_support(self, path, relation):
        current = self._path_relations(path)
        before = [p for p in self.patterns if self._is_prefix(current, p)]
        if not before:
            return 0.0
        after = [p for p in before if self._is_prefix(current + (relation,), p)]
        return float(len(after)) / float(len(before))

    # ---------------------------------------------------------------------
    # Embedding/action scoring utilities
    # ---------------------------------------------------------------------
    def _relation_embedding(self, relation):
        value = self.embeds[relation]
        if isinstance(value, (tuple, list)):
            return value[0]
        return value

    @staticmethod
    def _cosine(a, b):
        a = np.asarray(a)
        b = np.asarray(b)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _user_action_prior(self, uid, relation, next_node_type, next_node_id):
        user_embed = self.embeds[USER][uid]

        if next_node_type == USER:
            query = user_embed
        elif next_node_type == PRODUCT:
            query = user_embed + self.embeds[PURCHASE][0]
        elif next_node_type == WORD:
            query = user_embed + self.embeds[MENTION][0]
        else:
            query = user_embed + self.embeds[PURCHASE][0]
            try:
                query = query + self._relation_embedding(relation)
            except Exception:
                pass

        target = self.embeds[next_node_type][next_node_id]
        return 0.5 * (self._cosine(query, target) + 1.0)

    def _local_relation_score(
        self,
        curr_node_type,
        curr_node_id,
        relation,
        next_node_type,
        next_node_id,
    ):
        curr = self.embeds[curr_node_type][curr_node_id]
        nxt = self.embeds[next_node_type][next_node_id]
        try:
            rel = self._relation_embedding(relation)
            query = curr + rel
        except Exception:
            query = curr
        return 0.5 * (self._cosine(query, nxt) + 1.0)

    def _score_candidate(self, path, relation, next_node_id):
        uid = path[0][2]
        _, curr_node_type, curr_node_id = path[-1]
        next_node_type = KG_RELATION[curr_node_type][relation]

        user_score = self._user_action_prior(
            uid, relation, next_node_type, next_node_id
        )
        local_score = self._local_relation_score(
            curr_node_type,
            curr_node_id,
            relation,
            next_node_type,
            next_node_id,
        )
        kge_score = 0.70 * user_score + 0.30 * local_score
        pattern_score = self._pattern_support(path, relation)

        return (
            self.prune_kge_weight * kge_score
            + self.prune_pattern_weight * pattern_score
        )

    def _dynamic_budget(self, scores, n_candidates):
        n_candidates = int(n_candidates)
        if n_candidates <= 0:
            return 0

        hard_cap = min(self.max_acts, self.prune_max_acts, n_candidates)
        if not self.dynamic_pruning:
            return min(self.max_acts, n_candidates)

        soft_min = min(self.prune_min_acts, hard_cap)
        if hard_cap <= soft_min or n_candidates == 1:
            return hard_cap

        x = np.asarray(scores, dtype=np.float64)
        x = (x - np.max(x)) / self.prune_temperature
        exp_x = np.exp(np.clip(x, -50.0, 50.0))
        probs = exp_x / max(exp_x.sum(), 1e-12)
        entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
        entropy_max = math.log(float(n_candidates))
        entropy_norm = 0.0 if entropy_max <= 1e-12 else entropy / entropy_max

        # High uncertainty => keep more actions.  Confident state => prune harder.
        budget = int(
            math.ceil(soft_min + entropy_norm * float(hard_cap - soft_min))
        )
        return max(1, min(budget, hard_cap))

    # ---------------------------------------------------------------------
    # Correct target-guided action identification
    # ---------------------------------------------------------------------
    def _heuristic_paths(self, uid, pid, pattern_id):
        key = (int(uid), int(pid), int(pattern_id))
        if key not in self._heuristic_cache:
            try:
                self._heuristic_cache[key] = self.kg.heuristic_search(
                    uid=uid, pid=pid, pattern_id=pattern_id
                )
            except Exception:
                self._heuristic_cache[key] = []
        return self._heuristic_cache[key]

    def _guided_actions_for_target(self, path, target_product):

        if target_product in (None, -9999):
            return set()

        uid = path[0][2]
        current_relations = self._path_relations(path)
        step_index = len(path)  # index in tuples returned by heuristic_search
        guided = set()

        for pattern_id in self.GUIDED_PATTERN_IDS:
            pattern = tuple(
                [SELF_LOOP] + [v[0] for v in PATH_PATTERN[pattern_id][1:]]
            )
            if not self._is_prefix(current_relations, pattern):
                continue

            paths = self._heuristic_paths(uid, target_product, pattern_id)
            if not paths:
                continue

            _, curr_node_type, curr_node_id = path[-1]
            relations_nodes = self.kg(curr_node_type, curr_node_id)

            for relation, next_ids in relations_nodes.items():
                if not self._is_prefix(current_relations + (relation,), pattern):
                    continue

                next_node_type = KG_RELATION[curr_node_type][relation]
                del next_node_type  # kept for readability / schema validation

                expected_ids = set()
                for hp in paths:
                    if step_index < len(hp):
                        expected_ids.add(hp[step_index])

                for nid in next_ids:
                    if nid in expected_ids:
                        guided.add((relation, nid))

        return guided

    # ---------------------------------------------------------------------
    # Explainability-constrained action generation and pruning
    # ---------------------------------------------------------------------
    def _reset_pruning_statistics(self):
        self._prune_stats = {
            "calls": 0,
            "before": 0,
            "after": 0,
            "budget_sum": 0,
            "protected_kept": 0,
        }

    def consume_pruning_statistics(self):
        stats = dict(self._prune_stats)
        calls = max(stats["calls"], 1)
        stats["avg_before"] = stats["before"] / float(calls)
        stats["avg_after"] = stats["after"] / float(calls)
        stats["avg_budget"] = stats["budget_sum"] / float(calls)
        self._reset_pruning_statistics()
        return stats

    def _select_pruned_actions(self, path, candidate_acts, protected_actions):
        if not candidate_acts:
            return []

        # deterministic de-duplication while keeping schema (relation, node_id)
        candidate_acts = list(dict.fromkeys(candidate_acts))
        protected_actions = set(protected_actions or [])

        scores = [self._score_candidate(path, r, nid) for r, nid in candidate_acts]
        score_map = {a: s for a, s in zip(candidate_acts, scores)}
        budget = self._dynamic_budget(scores, len(candidate_acts))

        ranked = sorted(candidate_acts, key=lambda a: score_map[a], reverse=True)
        selected = []

        # A) reserve target-guided actions.
        guided_ranked = [a for a in ranked if a in protected_actions]
        guided_quota = int(math.ceil(budget * self.guided_reserve_ratio))
        guided_quota = max(1, guided_quota) if guided_ranked else 0
        guided_quota = min(guided_quota, budget, len(guided_ranked))
        selected.extend(guided_ranked[:guided_quota])

        # B) guarantee at least one high-quality action per relation if possible.
        if self.preserve_relation_diversity and len(selected) < budget:
            seen_relations = {a[0] for a in selected}
            for action in ranked:
                if len(selected) >= budget:
                    break
                if action[0] not in seen_relations:
                    selected.append(action)
                    seen_relations.add(action[0])

        # C) fill remaining budget with highest combined KGE/pattern score.
        selected_set = set(selected)
        for action in ranked:
            if len(selected) >= budget:
                break
            if action not in selected_set:
                selected.append(action)
                selected_set.add(action)

        # If protected actions exceed reserved quota, a small bonus lets the best
        # remaining ones compete for the residual slots without forcing all of them.
        selected = sorted(
            selected,
            key=lambda a: (
                score_map[a] + (0.05 if a in protected_actions else 0.0),
                a[0],
                a[1],
            ),
            reverse=True,
        )

        self._prune_stats["calls"] += 1
        self._prune_stats["before"] += len(candidate_acts)
        self._prune_stats["after"] += len(selected)
        self._prune_stats["budget_sum"] += budget
        self._prune_stats["protected_kept"] += sum(
            1 for a in selected if a in protected_actions
        )

        return selected

    def _get_actions(
        self,
        path,
        done,
        target_product=0,
        is_train=0,
        is_debug=0,
        protected_actions=None,
    ):
        last_relation, curr_node_type, curr_node_id = path[-1]
        actions = [(SELF_LOOP, curr_node_id)]

        if done:
            return actions

        relations_nodes = self.kg(curr_node_type, curr_node_id)
        candidate_acts = []
        visited_nodes = {(v[1], v[2]) for v in path}

        for relation, next_node_ids in relations_nodes.items():
            next_node_type = KG_RELATION[curr_node_type][relation]

            local_visited = set(visited_nodes)
            if next_node_type == CATEGORY:
                local_visited.add((CATEGORY, 0))

            # Keep the baseline's exclusion of a one-hop direct target purchase:
            # explanations are intended to require a multi-hop reasoning path.
            if (
                last_relation == SELF_LOOP
                and is_train == 1
                and next_node_type == PRODUCT
                and target_product != -9999
            ):
                local_visited.add((PRODUCT, target_product))

            for nid in next_node_ids:
                if (next_node_type, nid) in local_visited:
                    continue

                if self.strict_path_filter and not self._is_valid_prefix(
                    path, relation
                ):
                    continue

                candidate_acts.append((relation, nid))

        if not candidate_acts:
            return actions

        protected_actions = set(protected_actions or [])
        selected = self._select_pruned_actions(
            path, candidate_acts, protected_actions
        )
        actions.extend(selected)

        if is_debug:
            print(
                "actions before={}, after={}, target={}".format(
                    len(candidate_acts), len(selected), target_product
                )
            )

        return actions

    def _batch_get_actions(
        self,
        batch_path,
        done,
        uids,
        batch_curr_further_processing=None,
        is_train=0,
        is_debug=0,
    ):
        # uids is a target-label dict during training, and is usually 0/list in test.
        target_map = uids if isinstance(uids, dict) else {}
        protected_map = {}

        if is_train:
            for path in batch_path:
                uid = path[0][2]
                target = target_map.get(uid, -9999)
                active = (
                    batch_curr_further_processing is None
                    or batch_curr_further_processing.get(uid, 1) == 1
                )
                if target != -9999 and active:
                    protected_map[uid] = self._guided_actions_for_target(
                        path, target
                    )
                else:
                    protected_map[uid] = set()
        else:
            protected_map = {path[0][2]: set() for path in batch_path}

        batch_actions = []
        for path in batch_path:
            uid = path[0][2]
            target = target_map.get(uid, 0)
            active = True
            if is_train:
                active = target != -9999
                if batch_curr_further_processing is not None:
                    active = active and (
                        batch_curr_further_processing.get(uid, 1) == 1
                    )

            path_done = done or (is_train and not active)
            batch_actions.append(
                self._get_actions(
                    path,
                    path_done,
                    target_product=target,
                    is_train=is_train,
                    is_debug=is_debug,
                    protected_actions=protected_map.get(uid, set()),
                )
            )

        self._batch_curr_actions_actual = protected_map
        return batch_actions

    def _batch_get_idx_curr_actions_actual(
        self, batch_curr_actions, batch_actions_actual, is_debug=0
    ):
        out = []
        for path, actions in zip(self._batch_path, batch_curr_actions):
            uid = path[0][2]
            actual = set(batch_actions_actual.get(uid, set()))
            idxs = [i for i, a in enumerate(actions) if a in actual]
            out.append(idxs)
        if is_debug:
            print("guided action indices:", out)
        return out

    # ---------------------------------------------------------------------
    # State construction
    # ---------------------------------------------------------------------
    def _get_state(self, path):
        user_embed = self.embeds[USER][path[0][-1]]
        zero_embed = np.zeros(self.embed_size)

        if len(path) == 1:
            return self.state_gen(
                user_embed,
                user_embed,
                zero_embed,
                zero_embed,
                zero_embed,
                zero_embed,
            )

        older_relation, last_node_type, last_node_id = path[-2]
        last_relation, curr_node_type, curr_node_id = path[-1]
        curr_node_embed = self.embeds[curr_node_type][curr_node_id]
        last_node_embed = self.embeds[last_node_type][last_node_id]
        last_relation_embed, _ = self.embeds[last_relation]

        if len(path) == 2:
            return self.state_gen(
                user_embed,
                curr_node_embed,
                last_node_embed,
                last_relation_embed,
                zero_embed,
                zero_embed,
            )

        _, older_node_type, older_node_id = path[-3]
        older_node_embed = self.embeds[older_node_type][older_node_id]
        older_relation_embed, _ = self.embeds[older_relation]
        return self.state_gen(
            user_embed,
            curr_node_embed,
            last_node_embed,
            last_relation_embed,
            older_node_embed,
            older_relation_embed,
        )

    def _batch_get_state(self, batch_path):
        return np.vstack([self._get_state(path) for path in batch_path])

    # ---------------------------------------------------------------------
    # Baseline-compatible reward used at recommendation/PPS time
    # ---------------------------------------------------------------------
    def _get_reward(
        self,
        path,
        act_idx=None,
        act_actual_idx=None,
        target_product=0,
        is_train=0,
        is_debug=0,
    ):

        target_score = 0.0

        if is_train == 0 and len(path) <= 2:
            return 0.0

        is_pattern = self._has_pattern(path, is_debug)

        if len(path) >= 3 and not is_pattern:
            target_score -= 200 * len(path)
            return target_score

        _, curr_node_type, curr_node_id = path[-1]

        if is_train == 1 and act_actual_idx is not None and act_idx in act_actual_idx:
            target_score += 100 * len(path)

        if len(path) >= 3 and curr_node_type == PRODUCT and is_pattern:
            uid = path[0][-1]
            u_vec = self.embeds[USER][uid] + self.embeds[PURCHASE][0]
            p_vec = self.embeds[PRODUCT][curr_node_id]
            scale = self.u_p_scales[uid]
            score = 0.0 if abs(scale) <= 1e-12 else np.dot(u_vec, p_vec) / scale
            score *= 10000.0 / len(path)
            target_score += max(float(score), 0.0)
            if is_train == 1 and curr_node_id == target_product:
                target_score += 99999.0

        elif len(path) == 3 and is_pattern:
            uid = path[0][-1]
            u_vec = self.embeds[USER][uid]
            p_vec = self.embeds[curr_node_type][curr_node_id]
            score = float(np.matmul(u_vec, p_vec))
            score *= 100.0 * len(path)
            target_score += max(score, 0.0)

        return float(target_score)

    def _batch_get_reward(
        self,
        batch_path,
        uids,
        batch_act_idx=None,
        batch_act_actual_idx=None,
        is_train=0,
        is_debug=0,
    ):
        target_map = uids if isinstance(uids, dict) else {}
        rewards = []
        for row, path in enumerate(batch_path):
            uid = path[0][2]
            target = target_map.get(uid, 0)
            act_idx = None if batch_act_idx is None else batch_act_idx[row]
            actual_idx = (
                None
                if batch_act_actual_idx is None
                else batch_act_actual_idx[row]
            )
            rewards.append(
                self._get_reward(
                    path,
                    act_idx,
                    actual_idx,
                    target,
                    is_train,
                    is_debug,
                )
            )
        return np.asarray(rewards, dtype=np.float32)

    # ---------------------------------------------------------------------
    # Dual-critic training reward
    # ---------------------------------------------------------------------
    def _terminal_affinity(self, uid, product_id):
        query = self.embeds[USER][uid] + self.embeds[PURCHASE][0]
        product = self.embeds[PRODUCT][product_id]
        return 0.5 * (self._cosine(query, product) + 1.0)

    def _get_dual_rewards(
        self,
        path,
        action_was_guided,
        target_product,
        is_terminal_step,
    ):
        valid_prefix = self._is_valid_prefix(path)
        complete = self._is_complete_pattern(path)
        _, curr_type, curr_id = path[-1]

        short_reward = 0.0
        if not valid_prefix:
            short_reward -= 1.0
        else:
            short_reward += self.prefix_bonus

        if action_was_guided:
            short_reward += self.guided_bonus

        if complete:
            short_reward += 0.25

        long_reward = 0.0
        if curr_type == PRODUCT and complete:
            uid = path[0][2]
            long_reward += (
                self.terminal_affinity_weight
                * self._terminal_affinity(uid, curr_id)
            )
            if target_product not in (None, -9999) and curr_id == target_product:
                long_reward += self.target_bonus
        elif is_terminal_step:
            # Mild penalty for consuming the full budget without a valid product.
            long_reward -= 0.25

        return float(short_reward), float(long_reward)

    # ---------------------------------------------------------------------
    # Episode control
    # ---------------------------------------------------------------------
    def batch_action_mask(self, dropout=0.0):

        masks = []
        for actions in self._batch_curr_actions:
            mask = np.zeros(self.act_dim, dtype=np.uint8)
            n = min(len(actions), self.act_dim)
            if n > 1:
                mask[1:n] = 1
                if dropout > 0:
                    valid = np.where(mask == 1)[0]
                    if len(valid) > 1:
                        keep = np.random.rand(len(valid)) >= float(dropout)
                        if not np.any(keep):
                            keep[np.random.randint(len(valid))] = True
                        mask[valid] = keep.astype(np.uint8)
            else:
                mask[0] = 1
            masks.append(mask)
        return np.vstack(masks)

    def reset(self, uids, is_train=0, is_debug=0):
        self._heuristic_cache = {}
        self._done = False
        self._batch_action_dict = {}

        if isinstance(uids, dict):
            uid_list = list(uids.keys())
            target_map = uids
        else:
            uid_list = list(uids)
            target_map = {}

        self._batch_path = [
            [(SELF_LOOP, USER, uid)] for uid in uid_list
        ]
        self._batch_curr_further_processing = {
            uid: (
                1
                if (not is_train or target_map.get(uid, -9999) != -9999)
                else 0
            )
            for uid in uid_list
        }

        self._batch_curr_actions = self._batch_get_actions(
            self._batch_path,
            done=False,
            uids=target_map if is_train else 0,
            batch_curr_further_processing=self._batch_curr_further_processing,
            is_train=is_train,
            is_debug=is_debug,
        )
        self._batch_curr_state = self._batch_get_state(self._batch_path)
        self._batch_curr_reward = np.zeros(len(uid_list), dtype=np.float32)

        self._batch_rewards = [[] for _ in uid_list]
        self._batch_short_rewards = [[] for _ in uid_list]
        self._batch_long_rewards = [[] for _ in uid_list]

        self._batch_curr_actions_actual_idx = (
            self._batch_get_idx_curr_actions_actual(
                self._batch_curr_actions,
                self._batch_curr_actions_actual,
                is_debug,
            )
            if is_train
            else [[] for _ in uid_list]
        )

        return (
            self._batch_curr_state,
            self._batch_path,
            self._batch_curr_actions,
            self._batch_curr_reward,
            self._batch_curr_actions_actual_idx,
            self._done,
        )

    def batch_step_dual(
        self,
        batch_act_idx,
        batch_uids_targetlabel,
        is_train=1,
        is_debug=0,
    ):
        if self._done:
            raise RuntimeError("Episode is already done; call reset() first.")

        next_paths = []
        short_rewards = []
        long_rewards = []
        combined_rewards = []

        terminal_after_this_step = (
            len(self._batch_path[0]) + 1 >= self.max_num_nodes
        )

        for row, path in enumerate(self._batch_path):
            uid = path[0][2]
            target = batch_uids_targetlabel.get(uid, -9999)
            active = target != -9999

            if not active:
                next_paths.append(path)
                short_rewards.append(0.0)
                long_rewards.append(0.0)
                combined_rewards.append(0.0)
                continue

            actions = self._batch_curr_actions[row]
            idx = int(batch_act_idx[row])
            if idx < 0 or idx >= len(actions):
                idx = 0

            relation, next_node_id = actions[idx]
            action_was_guided = idx in set(
                self._batch_curr_actions_actual_idx[row]
            )

            action_is_self_loop = relation == SELF_LOOP
            if action_is_self_loop:
                next_path = list(path)
                # No repeated positive terminal reward is granted for a
                # self-loop. It is only a safe fallback for a dead/completed
                # branch.
            else:
                curr_node_type = path[-1][1]
                next_node_type = KG_RELATION[curr_node_type][relation]
                next_path = list(path) + [
                    (relation, next_node_type, next_node_id)
                ]

            if action_is_self_loop:
                sr = 0.0
                if terminal_after_this_step and not self._is_complete_pattern(next_path):
                    lr = -0.25
                else:
                    lr = 0.0
            else:
                sr, lr = self._get_dual_rewards(
                    next_path,
                    action_was_guided=action_was_guided,
                    target_product=target,
                    is_terminal_step=terminal_after_this_step,
                )
            cr = self.short_reward_mix * sr + (1.0 - self.short_reward_mix) * lr

            next_paths.append(next_path)
            short_rewards.append(sr)
            long_rewards.append(lr)
            combined_rewards.append(cr)

            self._batch_short_rewards[row].append(sr)
            self._batch_long_rewards[row].append(lr)
            self._batch_rewards[row].append(cr)

        self._batch_path = next_paths
        self._batch_curr_state = self._batch_get_state(self._batch_path)
        self._batch_curr_reward = np.asarray(
            combined_rewards, dtype=np.float32
        )

        # Finish after the configured number of real decision steps.
        # A row that had only self-loop is harmlessly carried to terminal.
        current_max_nodes = max(len(p) for p in self._batch_path)
        # If some dead rows did not grow, use number of collected reward steps
        # rather than node count alone to prevent an infinite loop.
        decision_steps = max(
            (len(x) for x in self._batch_rewards), default=0
        )
        self._done = (
            current_max_nodes >= self.max_num_nodes
            or decision_steps >= self.max_num_nodes - 1
        )

        if not self._done:
            self._batch_curr_actions = self._batch_get_actions(
                self._batch_path,
                done=False,
                uids=batch_uids_targetlabel,
                batch_curr_further_processing=self._batch_curr_further_processing,
                is_train=is_train,
                is_debug=is_debug,
            )
            self._batch_curr_actions_actual_idx = (
                self._batch_get_idx_curr_actions_actual(
                    self._batch_curr_actions,
                    self._batch_curr_actions_actual,
                    is_debug,
                )
            )
        else:
            self._batch_curr_actions = [
                [(SELF_LOOP, p[-1][2])] for p in self._batch_path
            ]
            self._batch_curr_actions_actual_idx = [
                [] for _ in self._batch_path
            ]

        return (
            self._batch_curr_state,
            self._batch_path,
            self._batch_curr_actions,
            self._batch_curr_reward,
            np.asarray(short_rewards, dtype=np.float32),
            np.asarray(long_rewards, dtype=np.float32),
            self._batch_rewards,
            self._batch_curr_actions_actual_idx,
            self._done,
        )

    def batch_step(
        self,
        batch_act_idx,
        batch_uids_targetlabel,
        is_train=1,
        is_debug=0,
    ):

        (
            state,
            path,
            actions,
            curr_reward,
            _,
            _,
            batch_rewards,
            actual_idx,
            done,
        ) = self.batch_step_dual(
            batch_act_idx,
            batch_uids_targetlabel,
            is_train=is_train,
            is_debug=is_debug,
        )
        return (
            state,
            path,
            actions,
            curr_reward,
            batch_rewards,
            actual_idx,
            done,
        )
