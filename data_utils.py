from __future__ import absolute_import, division, print_function

import gzip
import random

import numpy as np
from easydict import EasyDict as edict


class AmazonDataset(object):
    """Load the six Amazon entity tables, product relations, and reviews."""

    def __init__(self, data_dir, set_name='train', word_sampling_rate=1e-4):
        self.data_dir = data_dir
        if not self.data_dir.endswith('/'):
            self.data_dir += '/'
        self.review_file = set_name + '.txt.gz'
        self.load_entities()
        self.load_product_relations()
        self.load_reviews()
        self.create_word_sampling_rate(word_sampling_rate)

    def _load_file(self, filename):
        with gzip.open(self.data_dir + filename, 'r') as f:
            return [line.decode('utf-8').strip() for line in f]

    def load_entities(self):
        """Load user, product, word, related_product, brand and category."""
        entity_files = edict(
            user='users.txt.gz',
            product='product.txt.gz',
            word='vocab.txt.gz',
            related_product='related_product.txt.gz',
            brand='brand.txt.gz',
            category='category.txt.gz',
        )
        for name in entity_files:
            vocab = self._load_file(entity_files[name])
            setattr(self, name, edict(vocab=vocab, vocab_size=len(vocab)))
            print('Load', name, 'of size', len(vocab))

    def load_product_relations(self):
        """Load product -> brand/category/related-product relations."""
        product_relations = edict(
            produced_by=('brand_p_b.txt.gz', self.brand),
            belongs_to=('category_p_c.txt.gz', self.category),
            also_bought=('also_bought_p_p.txt.gz', self.related_product),
            also_viewed=('also_viewed_p_p.txt.gz', self.related_product),
            bought_together=('bought_together_p_p.txt.gz', self.related_product),
        )

        for name in product_relations:
            relation = edict(
                data=[],
                et_vocab=product_relations[name][1].vocab,
                et_distrib=np.zeros(product_relations[name][1].vocab_size),
            )
            for line in self._load_file(product_relations[name][0]):
                knowledge = []
                for x in line.split(' '):
                    if len(x) > 0:
                        x = int(x)
                        knowledge.append(x)
                        relation.et_distrib[x] += 1
                relation.data.append(knowledge)
            setattr(self, name, relation)
            print('Load', name, 'of size', len(relation.data))

    def load_reviews(self):
        """Load (user, product, words) triples from the review file."""
        review_data = []
        product_distrib = np.zeros(self.product.vocab_size)
        word_distrib = np.zeros(self.word.vocab_size)
        word_count = 0

        for line in self._load_file(self.review_file):
            arr = line.split('\t')
            user_idx = int(arr[0])
            product_idx = int(arr[1])
            word_indices = [int(i) for i in arr[2].split(' ') if i != '']
            review_data.append((user_idx, product_idx, word_indices))
            product_distrib[product_idx] += 1
            for wi in word_indices:
                word_distrib[wi] += 1
            word_count += len(word_indices)

        self.review = edict(
            data=review_data,
            size=len(review_data),
            product_distrib=product_distrib,
            product_uniform_distrib=np.ones(self.product.vocab_size),
            word_distrib=word_distrib,
            word_count=word_count,
            review_distrib=np.ones(len(review_data)),
        )
        print('Load review of size', self.review.size, 'word count=', word_count)

    def create_word_sampling_rate(self, sampling_threshold):
        print('Create word sampling rate')
        self.word_sampling_rate = np.ones(self.word.vocab_size)
        if sampling_threshold <= 0:
            return

        threshold = sum(self.review.word_distrib) * sampling_threshold
        for i in range(self.word.vocab_size):
            if self.review.word_distrib[i] == 0:
                continue
            freq = float(self.review.word_distrib[i])
            self.word_sampling_rate[i] = min(
                (np.sqrt(freq / threshold) + 1.0) * threshold / freq,
                1.0,
            )


class AmazonDataLoader(object):


    def __init__(self, dataset, batch_size, mix_reviews=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.review_size = self.dataset.review.size
        self.product_relations = [
            'produced_by', 'belongs_to', 'also_bought',
            'also_viewed', 'bought_together',
        ]
        self.mix_reviews = bool(mix_reviews)
        self.finished_word_num = 0

        # Prefix offsets let us map a globally shuffled word occurrence back
        # to (review_idx, word_pos) without materializing millions of tuples.
        if self.mix_reviews:
            review_lengths = np.asarray(
                [len(x[2]) for x in self.dataset.review.data], dtype=np.int64
            )
            self._word_offsets = np.cumsum(review_lengths)
            self._total_word_events = int(self._word_offsets[-1]) if len(self._word_offsets) else 0

        self.reset()

    def reset(self):
        if self.mix_reviews:
            self._flat_word_seq = np.random.permutation(self._total_word_events)
            self._cur_flat_i = 0
            self._has_next = self._total_word_events > 0
        else:
            self.review_seq = np.random.permutation(self.review_size)
            self.cur_review_i = 0
            self.cur_word_i = 0
            self._has_next = self.review_size > 0

    def _sample_product_knowledge(self, product_idx):
        knowledge = {}
        for pr in self.product_relations:
            tails = getattr(self.dataset, pr).data[product_idx]
            knowledge[pr] = -1 if len(tails) == 0 else random.choice(tails)
        return knowledge

    def _make_row(self, user_idx, product_idx, word_idx):
        row = [user_idx, product_idx, word_idx]
        sampled_knowledge = self._sample_product_knowledge(product_idx)
        for pr in self.product_relations:
            row.append(sampled_knowledge[pr])
        return row

    def _flat_to_review_word(self, flat_idx):
        review_idx = int(np.searchsorted(self._word_offsets, flat_idx, side='right'))
        start = 0 if review_idx == 0 else int(self._word_offsets[review_idx - 1])
        word_pos = int(flat_idx - start)
        return review_idx, word_pos

    def _get_batch_mixed(self):
        batch = []
        while len(batch) < self.batch_size and self._cur_flat_i < self._total_word_events:
            flat_idx = int(self._flat_word_seq[self._cur_flat_i])
            self._cur_flat_i += 1
            self.finished_word_num += 1

            review_idx, word_pos = self._flat_to_review_word(flat_idx)
            user_idx, product_idx, text_list = self.dataset.review.data[review_idx]
            word_idx = text_list[word_pos]

            if random.random() < self.dataset.word_sampling_rate[word_idx]:
                batch.append(self._make_row(user_idx, product_idx, word_idx))

        self._has_next = self._cur_flat_i < self._total_word_events
        return np.asarray(batch, dtype=np.int64)

    def _get_batch_baseline(self):
        batch = []
        if self.review_size == 0:
            self._has_next = False
            return np.asarray(batch, dtype=np.int64)

        review_idx = self.review_seq[self.cur_review_i]
        user_idx, product_idx, text_list = self.dataset.review.data[review_idx]
        product_knowledge = {
            pr: getattr(self.dataset, pr).data[product_idx]
            for pr in self.product_relations
        }

        while len(batch) < self.batch_size:
            # Empty reviews are unusual but are handled defensively.
            if len(text_list) == 0:
                self.cur_review_i += 1
                if self.cur_review_i >= self.review_size:
                    self._has_next = False
                    break
                self.cur_word_i = 0
                review_idx = self.review_seq[self.cur_review_i]
                user_idx, product_idx, text_list = self.dataset.review.data[review_idx]
                product_knowledge = {
                    pr: getattr(self.dataset, pr).data[product_idx]
                    for pr in self.product_relations
                }
                continue

            word_idx = text_list[self.cur_word_i]
            if random.random() < self.dataset.word_sampling_rate[word_idx]:
                data = [user_idx, product_idx, word_idx]
                for pr in self.product_relations:
                    tails = product_knowledge[pr]
                    data.append(-1 if len(tails) == 0 else random.choice(tails))
                batch.append(data)

            self.cur_word_i += 1
            self.finished_word_num += 1
            if self.cur_word_i >= len(text_list):
                self.cur_review_i += 1
                if self.cur_review_i >= self.review_size:
                    self._has_next = False
                    break
                self.cur_word_i = 0
                review_idx = self.review_seq[self.cur_review_i]
                user_idx, product_idx, text_list = self.dataset.review.data[review_idx]
                product_knowledge = {
                    pr: getattr(self.dataset, pr).data[product_idx]
                    for pr in self.product_relations
                }

        return np.asarray(batch, dtype=np.int64)

    def get_batch(self):
        """Return [B, 8]: (u, p, w, brand, category, also_bought,
        also_viewed, bought_together).
        """
        if self.mix_reviews:
            return self._get_batch_mixed()
        return self._get_batch_baseline()

    def has_next(self):
        return self._has_next
