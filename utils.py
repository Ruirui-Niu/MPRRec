from __future__ import absolute_import, division, print_function

import glob
import logging
import logging.handlers
import os
import pickle
import random
import sys

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfTransformer


BEAUTY = 'beauty'
CELL = 'cell'
CLOTH = 'cloth'
CD = 'cd'

DATASET_DIR = {
    BEAUTY: './data/Amazon_Beauty',
    CELL: './data/Amazon_Cellphones',
    CLOTH: './data/Amazon_Clothing',
    CD: './data/Amazon_CDs',
}

TMP_DIR = {
    BEAUTY: './tmp/Amazon_Beauty',
    CELL: './tmp/Amazon_Cellphones',
    CLOTH: './tmp/Amazon_Clothing',
    CD: './tmp/Amazon_CDs',
}

LABELS = {
    BEAUTY: (TMP_DIR[BEAUTY] + '/train_label.pkl', TMP_DIR[BEAUTY] + '/test_label.pkl'),
    CLOTH: (TMP_DIR[CLOTH] + '/train_label.pkl', TMP_DIR[CLOTH] + '/test_label.pkl'),
    CELL: (TMP_DIR[CELL] + '/train_label.pkl', TMP_DIR[CELL] + '/test_label.pkl'),
    CD: (TMP_DIR[CD] + '/train_label.pkl', TMP_DIR[CD] + '/test_label.pkl'),
}

USER = 'user'
PRODUCT = 'product'
WORD = 'word'
RPRODUCT = 'related_product'
BRAND = 'brand'
CATEGORY = 'category'

PURCHASE = 'purchase'
MENTION = 'mentions'
DESCRIBED_AS = 'described_as'
PRODUCED_BY = 'produced_by'
BELONG_TO = 'belongs_to'
ALSO_BOUGHT = 'also_bought'
ALSO_VIEWED = 'also_viewed'
BOUGHT_TOGETHER = 'bought_together'
SELF_LOOP = 'self_loop'

KG_RELATION = {
    USER: {
        PURCHASE: PRODUCT,
        MENTION: WORD,
    },
    WORD: {
        MENTION: USER,
        DESCRIBED_AS: PRODUCT,
    },
    PRODUCT: {
        PURCHASE: USER,
        DESCRIBED_AS: WORD,
        PRODUCED_BY: BRAND,
        BELONG_TO: CATEGORY,
        ALSO_BOUGHT: RPRODUCT,
        ALSO_VIEWED: RPRODUCT,
        BOUGHT_TOGETHER: RPRODUCT,
    },
    BRAND: {
        PRODUCED_BY: PRODUCT,
    },
    CATEGORY: {
        BELONG_TO: PRODUCT,
    },
    RPRODUCT: {
        ALSO_BOUGHT: PRODUCT,
        ALSO_VIEWED: PRODUCT,
        BOUGHT_TOGETHER: PRODUCT,
    },
}

PATH_PATTERN = {
    1: ((None, USER), (MENTION, WORD), (DESCRIBED_AS, PRODUCT)),
    2: ((None, USER), (MENTION, WORD), (MENTION, USER)),
    3: ((None, USER), (PURCHASE, PRODUCT), (PURCHASE, USER)),
    4: ((None, USER), (PURCHASE, PRODUCT), (DESCRIBED_AS, WORD)),
    5: ((None, USER), (PURCHASE, PRODUCT), (PRODUCED_BY, BRAND)),
    6: ((None, USER), (PURCHASE, PRODUCT), (BELONG_TO, CATEGORY)),
    7: ((None, USER), (PURCHASE, PRODUCT), (ALSO_BOUGHT, RPRODUCT)),
    8: ((None, USER), (PURCHASE, PRODUCT), (ALSO_VIEWED, RPRODUCT)),
    9: ((None, USER), (PURCHASE, PRODUCT), (BOUGHT_TOGETHER, RPRODUCT)),
    10: ((None, USER), (MENTION, WORD), (MENTION, USER), (PURCHASE, PRODUCT)),
    11: ((None, USER), (PURCHASE, PRODUCT), (PURCHASE, USER), (PURCHASE, PRODUCT)),
    12: ((None, USER), (PURCHASE, PRODUCT), (DESCRIBED_AS, WORD), (DESCRIBED_AS, PRODUCT)),
    13: ((None, USER), (PURCHASE, PRODUCT), (PRODUCED_BY, BRAND), (PRODUCED_BY, PRODUCT)),
    14: ((None, USER), (PURCHASE, PRODUCT), (BELONG_TO, CATEGORY), (BELONG_TO, PRODUCT)),
    15: ((None, USER), (PURCHASE, PRODUCT), (ALSO_BOUGHT, RPRODUCT), (ALSO_BOUGHT, PRODUCT)),
    16: ((None, USER), (PURCHASE, PRODUCT), (ALSO_BOUGHT, RPRODUCT), (ALSO_VIEWED, PRODUCT)),
    17: ((None, USER), (PURCHASE, PRODUCT), (ALSO_BOUGHT, RPRODUCT), (BOUGHT_TOGETHER, PRODUCT)),
    18: ((None, USER), (PURCHASE, PRODUCT), (ALSO_VIEWED, RPRODUCT), (ALSO_BOUGHT, PRODUCT)),
    19: ((None, USER), (PURCHASE, PRODUCT), (ALSO_VIEWED, RPRODUCT), (ALSO_VIEWED, PRODUCT)),
    20: ((None, USER), (PURCHASE, PRODUCT), (ALSO_VIEWED, RPRODUCT), (BOUGHT_TOGETHER, PRODUCT)),
    21: ((None, USER), (PURCHASE, PRODUCT), (BOUGHT_TOGETHER, RPRODUCT), (ALSO_BOUGHT, PRODUCT)),
    22: ((None, USER), (PURCHASE, PRODUCT), (BOUGHT_TOGETHER, RPRODUCT), (ALSO_VIEWED, PRODUCT)),
    23: ((None, USER), (PURCHASE, PRODUCT), (BOUGHT_TOGETHER, RPRODUCT), (BOUGHT_TOGETHER, PRODUCT)),
}


def get_entities():
    return list(KG_RELATION.keys())


def get_relations(entity_head):
    return list(KG_RELATION[entity_head].keys())


def get_entity_tail(entity_head, relation):
    return KG_RELATION[entity_head][relation]


def compute_tfidf_fast(vocab, docs):
    data, indices, indptr = [], [], [0]
    for d in docs:
        term_count = {}
        for term_idx in d:
            term_count[term_idx] = term_count.get(term_idx, 0) + 1
        indices.extend(term_count.keys())
        data.extend(term_count.values())
        indptr.append(len(indices))
    tf = sp.csr_matrix((data, indices, indptr), dtype=int,
                       shape=(len(docs), len(vocab)))
    transformer = TfidfTransformer(smooth_idf=True)
    return transformer.fit_transform(tf)


def get_logger(logname, mode='w'):
    logger = logging.getLogger(logname)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    # Avoid duplicated console/file handlers when main() is invoked repeatedly.
    if logger.handlers:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    formatter = logging.Formatter('[%(levelname)s]  %(message)s')
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    fh = logging.handlers.RotatingFileHandler(logname, mode=mode)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_dataset(dataset, dataset_obj, mode='train'):
    if mode == 'train':
        dataset_file = TMP_DIR[dataset] + '/dataset.pkl'
    else:
        dataset_file = TMP_DIR[dataset] + '/dataset_{}.pkl'.format(mode)
    with open(dataset_file, 'wb') as f:
        pickle.dump(dataset_obj, f)


def load_dataset(dataset, mode='train'):
    if mode == 'train':
        dataset_file = TMP_DIR[dataset] + '/dataset.pkl'
    else:
        dataset_file = TMP_DIR[dataset] + '/dataset_{}.pkl'.format(mode)
    with open(dataset_file, 'rb') as f:
        return pickle.load(f)


def save_labels(dataset, labels, mode='train'):
    if mode == 'train':
        label_file = LABELS[dataset][0]
    elif mode == 'test':
        label_file = LABELS[dataset][1]
    else:
        raise ValueError('mode should be one of {train, test}.')
    with open(label_file, 'wb') as f:
        pickle.dump(labels, f)


def load_labels(dataset, mode='train'):
    if mode == 'train':
        label_file = LABELS[dataset][0]
    elif mode == 'test':
        label_file = LABELS[dataset][1]
    else:
        raise ValueError('mode should be one of {train, test}.')
    with open(label_file, 'rb') as f:
        return pickle.load(f)


def save_embed(dataset, embed):
    """Keep the exact legacy transe_embed.pkl schema for downstream RL code."""
    embed_file = '{}/transe_embed.pkl'.format(TMP_DIR[dataset])
    with open(embed_file, 'wb') as f:
        pickle.dump(embed, f)


def load_embed(dataset):
    embed_file = '{}/transe_embed.pkl'.format(TMP_DIR[dataset])
    print('Load embedding:', embed_file)
    with open(embed_file, 'rb') as f:
        return pickle.load(f)


def save_structcl_aux(dataset, aux):
    """Save projection heads/temperature separately so legacy RL loaders are safe."""
    aux_file = '{}/structcl_aux.pkl'.format(TMP_DIR[dataset])
    with open(aux_file, 'wb') as f:
        pickle.dump(aux, f)


def save_kg(dataset, kg):
    kg_file = TMP_DIR[dataset] + '/kg.pkl'
    with open(kg_file, 'wb') as f:
        pickle.dump(kg, f)


def load_kg(dataset):
    kg_file = TMP_DIR[dataset] + '/kg.pkl'
    with open(kg_file, 'rb') as f:
        return pickle.load(f)


def get_entity_details(dataset, entity_type, entity_id):
    if entity_type == 'user':
        return dataset.user.vocab[entity_id]
    if entity_type == 'product':
        return dataset.product.vocab[entity_id]
    if entity_type == 'word':
        return dataset.word.vocab[entity_id]
    if entity_type == 'related_product':
        return dataset.related_product.vocab[entity_id]
    if entity_type == 'brand':
        return dataset.brand.vocab[entity_id]
    if entity_type == 'category':
        return dataset.category.vocab[entity_id]
    return None


def load_checkpoint(checkpoint_fpath):
    """
    Load training checkpoint.

    First try PyTorch's safe weights-only loader.
    For checkpoints generated by this training script, optimizer states may
    contain NumPy scalar values (e.g. numpy.float64 learning rate), which are
    rejected by weights_only=True. Since these checkpoints are locally
    generated and trusted, fall back to the standard loader.
    """
    try:
        return torch.load(
            checkpoint_fpath,
            map_location=lambda storage, loc: storage,
            weights_only=True,
        )

    except TypeError:
        # Compatibility with older PyTorch versions.
        return torch.load(
            checkpoint_fpath,
            map_location=lambda storage, loc: storage,
        )

    except pickle.UnpicklingError:
        print(
            "[Checkpoint] weights_only=True cannot load this training "
            "checkpoint; retrying with weights_only=False."
        )

        return torch.load(
            checkpoint_fpath,
            map_location=lambda storage, loc: storage,
            weights_only=False,
        )



def save_checkpoint(checkpoint, checkpoint_fpath):
    torch.save(checkpoint, checkpoint_fpath)


def get_latest_file(folder_path, file_type):
    files = glob.glob(folder_path + file_type)
    return max(files, key=os.path.getctime) if files else None
