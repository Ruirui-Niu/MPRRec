from __future__ import absolute_import, division, print_function

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict as edict

from utils import *


class KnowledgeEmbedding(nn.Module):
    """Baseline translation-style KGE used by XAIRec's embedding stage."""

    def __init__(self, dataset, args):
        super(KnowledgeEmbedding, self).__init__()
        self.embed_size = args.embed_size
        self.num_neg_samples = args.num_neg_samples
        self.device = args.device
        self.l2_lambda = args.l2_lambda

        self.entities = edict(
            user=edict(vocab_size=dataset.user.vocab_size),
            product=edict(vocab_size=dataset.product.vocab_size),
            word=edict(vocab_size=dataset.word.vocab_size),
            related_product=edict(vocab_size=dataset.related_product.vocab_size),
            brand=edict(vocab_size=dataset.brand.vocab_size),
            category=edict(vocab_size=dataset.category.vocab_size),
        )
        for e in self.entities:
            setattr(self, e, self._entity_embedding(self.entities[e].vocab_size))

        self.relations = edict(
            purchase=edict(
                et='product',
                et_distrib=self._make_distrib(dataset.review.product_uniform_distrib),
            ),
            mentions=edict(
                et='word',
                et_distrib=self._make_distrib(dataset.review.word_distrib),
            ),
            describe_as=edict(
                et='word',
                et_distrib=self._make_distrib(dataset.review.word_distrib),
            ),
            produced_by=edict(
                et='brand',
                et_distrib=self._make_distrib(dataset.produced_by.et_distrib),
            ),
            belongs_to=edict(
                et='category',
                et_distrib=self._make_distrib(dataset.belongs_to.et_distrib),
            ),
            also_bought=edict(
                et='related_product',
                et_distrib=self._make_distrib(dataset.also_bought.et_distrib),
            ),
            also_viewed=edict(
                et='related_product',
                et_distrib=self._make_distrib(dataset.also_viewed.et_distrib),
            ),
            bought_together=edict(
                et='related_product',
                et_distrib=self._make_distrib(dataset.bought_together.et_distrib),
            ),
        )
        for r in self.relations:
            setattr(self, r, self._relation_embedding())
            setattr(self, r + '_bias', self._relation_bias(len(self.relations[r].et_distrib)))

    def _entity_embedding(self, vocab_size):
        embed = nn.Embedding(vocab_size + 1, self.embed_size, padding_idx=vocab_size, sparse=False)
        initrange = 0.5 / self.embed_size
        with torch.no_grad():
            embed.weight.uniform_(-initrange, initrange)
            embed.weight[vocab_size].zero_()
        return embed

    def _relation_embedding(self):
        initrange = 0.5 / self.embed_size
        weight = torch.empty(1, self.embed_size).uniform_(-initrange, initrange)
        return nn.Parameter(weight)

    def _relation_bias(self, vocab_size):
        bias = nn.Embedding(vocab_size + 1, 1, padding_idx=vocab_size, sparse=False)
        with torch.no_grad():
            bias.weight.zero_()
        return bias

    def _make_distrib(self, distrib):
        distrib = np.power(np.asarray(distrib, dtype=np.float64), 0.75)
        total = distrib.sum()
        if total <= 0:
            distrib = np.ones_like(distrib, dtype=np.float64)
            total = distrib.sum()
        distrib = distrib / total
        return torch.as_tensor(distrib, dtype=torch.float32, device=self.device)

    def forward(self, batch_idxs):
        return self.compute_loss(batch_idxs)

    def compute_loss(self, batch_idxs):
        user_idxs = batch_idxs[:, 0]
        product_idxs = batch_idxs[:, 1]
        word_idxs = batch_idxs[:, 2]
        brand_idxs = batch_idxs[:, 3]
        category_idxs = batch_idxs[:, 4]
        rproduct1_idxs = batch_idxs[:, 5]
        rproduct2_idxs = batch_idxs[:, 6]
        rproduct3_idxs = batch_idxs[:, 7]

        regularizations = []

        up_loss, up_embeds = self.neg_loss('user', 'purchase', 'product', user_idxs, product_idxs)
        regularizations.extend(up_embeds)
        loss = up_loss

        uw_loss, uw_embeds = self.neg_loss('user', 'mentions', 'word', user_idxs, word_idxs)
        regularizations.extend(uw_embeds)
        loss = loss + uw_loss

        pw_loss, pw_embeds = self.neg_loss('product', 'describe_as', 'word', product_idxs, word_idxs)
        regularizations.extend(pw_embeds)
        loss = loss + pw_loss

        for relation_args in [
            ('product', 'produced_by', 'brand', product_idxs, brand_idxs),
            ('product', 'belongs_to', 'category', product_idxs, category_idxs),
            ('product', 'also_bought', 'related_product', product_idxs, rproduct1_idxs),
            ('product', 'also_viewed', 'related_product', product_idxs, rproduct2_idxs),
            ('product', 'bought_together', 'related_product', product_idxs, rproduct3_idxs),
        ]:
            rel_loss, rel_embeds = self.neg_loss(*relation_args)
            if rel_loss is not None:
                regularizations.extend(rel_embeds)
                loss = loss + rel_loss

        if self.l2_lambda > 0:
            l2_loss = torch.zeros((), device=batch_idxs.device)
            for term in regularizations:
                l2_loss = l2_loss + torch.norm(term)
            loss = loss + self.l2_lambda * l2_loss

        return loss

    def neg_loss(self, entity_head, relation, entity_tail,
                 entity_head_idxs, entity_tail_idxs):
        mask = entity_tail_idxs >= 0
        fixed_head_idxs = entity_head_idxs[mask]
        fixed_tail_idxs = entity_tail_idxs[mask]
        if fixed_head_idxs.size(0) <= 0:
            return None, []

        return kg_neg_loss(
            getattr(self, entity_head),
            getattr(self, entity_tail),
            fixed_head_idxs,
            fixed_tail_idxs,
            getattr(self, relation),
            getattr(self, relation + '_bias'),
            self.num_neg_samples,
            self.relations[relation].et_distrib,
        )


def kg_neg_loss(entity_head_embed, entity_tail_embed,
                entity_head_idxs, entity_tail_idxs,
                relation_vec, relation_bias_embed,
                num_samples, distrib):
    """Numerically stable form of the baseline negative-sampling objective."""
    entity_head_vec = entity_head_embed(entity_head_idxs)
    example_vec = entity_head_vec + relation_vec

    entity_tail_vec = entity_tail_embed(entity_tail_idxs)
    relation_bias = relation_bias_embed(entity_tail_idxs).squeeze(1)
    pos_logits = (entity_tail_vec * example_vec).sum(dim=1) + relation_bias
    pos_loss = F.softplus(-pos_logits)

    neg_sample_idx = torch.multinomial(distrib, num_samples, replacement=True)
    neg_vec = entity_tail_embed(neg_sample_idx)
    neg_logits = torch.mm(example_vec, neg_vec.transpose(1, 0).contiguous())
    neg_logits = neg_logits + relation_bias.unsqueeze(1)
    neg_loss = F.softplus(neg_logits).sum(dim=1)

    loss = (pos_loss + neg_loss).mean()
    return loss, [entity_head_vec, entity_tail_vec, neg_vec]


class ContrastiveKnowledgeEmbedding(KnowledgeEmbedding):

    def __init__(self, dataset, args):
        super(ContrastiveKnowledgeEmbedding, self).__init__(dataset, args)

        self.contrastive_weight = float(args.contrastive_weight)
        self.proj_dim = int(getattr(args, 'proj_dim', self.embed_size))
        self.contrastive_dropout = float(getattr(args, 'contrastive_dropout', 0.1))
        self.hard_negative_k = int(getattr(args, 'hard_negative_k', 16))
        self.min_tau = float(getattr(args, 'min_tau', 0.03))
        self.max_tau = float(getattr(args, 'max_tau', 0.20))
        self._contrastive_scale = 1.0

        tau = float(args.tau)
        if not (self.min_tau <= tau <= self.max_tau):
            raise ValueError('tau must be in [{}, {}], got {}'.format(
                self.min_tau, self.max_tau, tau
            ))
        self.log_tau = nn.Parameter(torch.tensor(np.log(tau), dtype=torch.float32))

        self.tail_projector = nn.Sequential(
            nn.Linear(self.embed_size, self.proj_dim),
            nn.LayerNorm(self.proj_dim),
            nn.ReLU(),
            nn.Linear(self.proj_dim, self.proj_dim),
        )

        self.relation_projectors = nn.ModuleDict({
            r: nn.Sequential(
                nn.Linear(self.embed_size, self.proj_dim, bias=False),
                nn.LayerNorm(self.proj_dim),
            )
            for r in self.relations
        })

        self._known_tails = self._build_known_tail_sets(dataset)

        self.last_loss_components = {
            'kge': float('nan'),
            'contrastive': float('nan'),
            'tau': tau,
        }

    def set_contrastive_scale(self, scale):
        self._contrastive_scale = float(max(0.0, min(1.0, scale)))

    def _temperature(self):
        return torch.exp(self.log_tau).clamp(self.min_tau, self.max_tau)

    def _encode_query(self, entity_head_embed, relation_name, head_idxs):
        head_vec = entity_head_embed(head_idxs)
        relation_vec = getattr(self, relation_name)
        query = head_vec + relation_vec
        query = F.dropout(query, p=self.contrastive_dropout, training=self.training)
        query = self.relation_projectors[relation_name](query)
        return F.normalize(query, dim=1)

    def _encode_tail(self, entity_tail_embed, tail_idxs):
        tail_vec = entity_tail_embed(tail_idxs)
        tail_vec = F.dropout(tail_vec, p=self.contrastive_dropout, training=self.training)
        tail_vec = self.tail_projector(tail_vec)
        return F.normalize(tail_vec, dim=1)

    @staticmethod
    def _empty_tail_sets(size):
        return [set() for _ in range(size)]

    def _build_known_tail_sets(self, dataset):
        known = {
            'purchase': self._empty_tail_sets(dataset.user.vocab_size),
            'mentions': self._empty_tail_sets(dataset.user.vocab_size),
            'describe_as': self._empty_tail_sets(dataset.product.vocab_size),
            'produced_by': self._empty_tail_sets(dataset.product.vocab_size),
            'belongs_to': self._empty_tail_sets(dataset.product.vocab_size),
            'also_bought': self._empty_tail_sets(dataset.product.vocab_size),
            'also_viewed': self._empty_tail_sets(dataset.product.vocab_size),
            'bought_together': self._empty_tail_sets(dataset.product.vocab_size),
        }

        for user_idx, product_idx, word_indices in dataset.review.data:
            known['purchase'][user_idx].add(product_idx)
            known['mentions'][user_idx].update(word_indices)
            known['describe_as'][product_idx].update(word_indices)

        for rel_name in [
            'produced_by', 'belongs_to', 'also_bought',
            'also_viewed', 'bought_together',
        ]:
            relation_data = getattr(dataset, rel_name).data
            for product_idx, tails in enumerate(relation_data):
                known[rel_name][product_idx].update(tails)
        return known

    def _positive_mask(self, relation_name, head_idxs, tail_idxs):

        heads = head_idxs.detach().cpu().tolist()
        tails = tail_idxs.detach().cpu().tolist()
        known_for_relation = self._known_tails[relation_name]

        mask = torch.zeros(
            (len(heads), len(tails)),
            dtype=torch.bool,
            device=head_idxs.device,
        )
        for i, head_id in enumerate(heads):
            valid_tails = known_for_relation[head_id]
            if valid_tails:
                row = [tail_id in valid_tails for tail_id in tails]
                mask[i] = torch.tensor(row, dtype=torch.bool, device=head_idxs.device)

        # Defensive guarantee: each sampled row is an observed positive pair.
        diag = torch.arange(len(heads), device=head_idxs.device)
        mask[diag, diag] = True
        return mask

    def _multi_positive_nce(self, logits, pos_mask):

        neg_mask = ~pos_mask
        pos_logits = logits.masked_fill(~pos_mask, float('-inf'))
        pos_lse = torch.logsumexp(pos_logits, dim=1)

        if self.hard_negative_k > 0:
            neg_logits = logits.masked_fill(~neg_mask, float('-inf'))
            k = min(self.hard_negative_k, logits.size(1))
            hard_neg_logits, _ = torch.topk(neg_logits, k=k, dim=1)
            neg_lse = torch.logsumexp(hard_neg_logits, dim=1)
            denom_lse = torch.logaddexp(pos_lse, neg_lse)
        else:
            denom_lse = torch.logsumexp(logits, dim=1)

        loss = -(pos_lse - denom_lse)
        return loss.mean()

    def compute_infonce_loss(self, entity_head_embed, entity_tail_embed,
                             entity_head_idxs, entity_tail_idxs, relation_name):
        batch_size = int(entity_head_idxs.size(0))
        if batch_size < 2:
            return torch.zeros((), device=self.device)

        query = self._encode_query(entity_head_embed, relation_name, entity_head_idxs)
        key = self._encode_tail(entity_tail_embed, entity_tail_idxs)
        logits = torch.matmul(query, key.transpose(0, 1)) / self._temperature()

        pos_mask = self._positive_mask(
            relation_name, entity_head_idxs, entity_tail_idxs
        )
        loss_q_to_k = self._multi_positive_nce(logits, pos_mask)
        loss_k_to_q = self._multi_positive_nce(logits.transpose(0, 1), pos_mask.transpose(0, 1))
        return 0.5 * (loss_q_to_k + loss_k_to_q)

    def _relation_contrastive_loss(self, head_embed, tail_embed,
                                   head_idxs, tail_idxs, relation_name):
        valid = tail_idxs >= 0
        if int(valid.sum().item()) < 2:
            return None, 0

        h = head_idxs[valid]
        t = tail_idxs[valid]
        loss = self.compute_infonce_loss(head_embed, tail_embed, h, t, relation_name)

        # Weight relation losses by the number of valid triples, so a sparse
        # relation with two samples cannot dominate a dense relation.
        return loss, int(valid.sum().item())

    def compute_contrastive_loss(self, batch_idxs):
        user_idxs = batch_idxs[:, 0]
        product_idxs = batch_idxs[:, 1]
        word_idxs = batch_idxs[:, 2]
        brand_idxs = batch_idxs[:, 3]
        category_idxs = batch_idxs[:, 4]
        rproduct1_idxs = batch_idxs[:, 5]
        rproduct2_idxs = batch_idxs[:, 6]
        rproduct3_idxs = batch_idxs[:, 7]

        relation_batches = [
            (self.user, self.product, user_idxs, product_idxs, 'purchase'),
            (self.user, self.word, user_idxs, word_idxs, 'mentions'),
            (self.product, self.word, product_idxs, word_idxs, 'describe_as'),
            (self.product, self.brand, product_idxs, brand_idxs, 'produced_by'),
            (self.product, self.category, product_idxs, category_idxs, 'belongs_to'),
            (self.product, self.related_product, product_idxs, rproduct1_idxs, 'also_bought'),
            (self.product, self.related_product, product_idxs, rproduct2_idxs, 'also_viewed'),
            (self.product, self.related_product, product_idxs, rproduct3_idxs, 'bought_together'),
        ]

        weighted_loss = torch.zeros((), device=self.device)
        total_weight = 0
        for head_embed, tail_embed, head_idxs, tail_idxs, rel_name in relation_batches:
            rel_loss, weight = self._relation_contrastive_loss(
                head_embed, tail_embed, head_idxs, tail_idxs, rel_name
            )
            if rel_loss is not None and torch.isfinite(rel_loss):
                weighted_loss = weighted_loss + rel_loss * weight
                total_weight += weight

        if total_weight == 0:
            return torch.zeros((), device=self.device)
        return weighted_loss / float(total_weight)

    def compute_loss(self, batch_idxs):
        kge_loss = super(ContrastiveKnowledgeEmbedding, self).compute_loss(batch_idxs)
        contrastive_loss = self.compute_contrastive_loss(batch_idxs)
        effective_weight = self.contrastive_weight * self._contrastive_scale
        total_loss = kge_loss + effective_weight * contrastive_loss

        self.last_loss_components = {
            'kge': float(kge_loss.detach().cpu()),
            'contrastive': float(contrastive_loss.detach().cpu()),
            'tau': float(self._temperature().detach().cpu()),
        }
        return total_loss
