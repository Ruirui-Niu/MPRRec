from __future__ import absolute_import, division, print_function

import argparse
import os

import numpy as np
import torch
import torch.optim as optim

from data_utils import AmazonDataLoader
from transe_model import KnowledgeEmbedding, ContrastiveKnowledgeEmbedding
from utils import *


logger = None


def _build_optimizer(model, args):
    if not getattr(args, 'use_contrastive', 0):
        return optim.SGD(
            model.parameters(),
            lr=args.lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )

    cl_prefixes = ('tail_projector.', 'relation_projectors.', 'log_tau')
    base_params, cl_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(cl_prefixes):
            cl_params.append(param)
        else:
            base_params.append(param)

    return optim.SGD(
        [
            {'params': base_params, 'lr': args.lr, 'lr_scale': 1.0},
            {'params': cl_params, 'lr': args.lr * args.cl_lr_scale,
             'lr_scale': args.cl_lr_scale},
        ],
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )


def _set_scheduled_lr(optimizer, base_lr):
    base_lr = float(base_lr)

    for group in optimizer.param_groups:
        lr_scale = float(group.get('lr_scale', 1.0))
        group['lr'] = float(base_lr * lr_scale)



def train(args):
    dataset = load_dataset(args.dataset)
    dataloader = AmazonDataLoader(
        dataset,
        args.batch_size,
        mix_reviews=bool(args.use_contrastive),
    )
    words_to_train = args.epochs * dataset.review.word_count + 1

    if args.use_contrastive:
        model = ContrastiveKnowledgeEmbedding(dataset, args).to(args.device)
        logger.info('Using corrected relation-aware StructCL-KGE')
        logger.info('Contrastive batches globally mix review word occurrences')
    else:
        model = KnowledgeEmbedding(dataset, args).to(args.device)
        logger.info('Using baseline KnowledgeEmbedding')

    logger.info('Parameters: ' + str([name for name, _ in model.named_parameters()]))
    optimizer = _build_optimizer(model, args)

    steps = 0
    smooth_loss = 0.0
    start_epoch = 1

    latest_checkpoint_file = get_latest_file(args.checkpoint_dir, r'/*.ckpt')
    if args.is_resume_from_checkpoint == 1 and latest_checkpoint_file is not None:
        latest_checkpoint = load_checkpoint(latest_checkpoint_file)
        model.load_state_dict(latest_checkpoint['model_state_dict'])
        optimizer.load_state_dict(latest_checkpoint['optimizer_state_dict'])
        dataloader.finished_word_num = latest_checkpoint['finished_word_num']
        start_epoch = latest_checkpoint['epoch'] + 1
        logger.info('Resumed from {}'.format(latest_checkpoint_file))

    for epoch in range(start_epoch, args.epochs + 1):
        dataloader.reset()
        model.train()

        if args.use_contrastive:
            if args.contrastive_warmup_epochs > 0:
                scale = min(1.0, float(epoch) / float(args.contrastive_warmup_epochs))
            else:
                scale = 1.0
            model.set_contrastive_scale(scale)
            logger.info('Epoch %d contrastive scale = %.4f', epoch, scale)

        while dataloader.has_next():
            progress = float(dataloader.finished_word_num) / float(words_to_train)

            lr = float(
                args.lr * max(
                    1e-4,
                    1.0 - progress
                )
            )

            _set_scheduled_lr(optimizer, lr)

            batch_idxs = dataloader.get_batch()
            if batch_idxs.size == 0:
                continue
            batch_idxs = torch.from_numpy(batch_idxs).long().to(args.device)

            optimizer.zero_grad()
            train_loss = model(batch_idxs)
            if not torch.isfinite(train_loss):
                raise FloatingPointError(
                    'Non-finite training loss at epoch {}, step {}'.format(epoch, steps)
                )
            train_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            smooth_loss += train_loss.item() / args.steps_per_checkpoint
            steps += 1

            if steps % args.steps_per_checkpoint == 0:
                msg = (
                    'Epoch: {:02d} | Words: {:d}/{:d} | Lr: {:.6f} | '
                    'Smooth loss: {:.6f}'
                ).format(
                    epoch,
                    dataloader.finished_word_num,
                    words_to_train,
                    lr,
                    smooth_loss,
                )
                if args.use_contrastive:
                    c = model.last_loss_components
                    msg += ' | KGE: {:.5f} | CL: {:.5f} | tau: {:.4f}'.format(
                        c['kge'], c['contrastive'], c['tau']
                    )
                logger.info(msg)
                smooth_loss = 0.0

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'finished_word_num': dataloader.finished_word_num,
            'model_type': 'structcl' if args.use_contrastive else 'baseline',
        }
        save_checkpoint(
            checkpoint,
            '{}/transe_model_sd_epoch_{}.ckpt'.format(args.checkpoint_dir, epoch),
        )


def extract_embeddings(args):
    model_file = '{}/transe_model_sd_epoch_{}.ckpt'.format(
        args.checkpoint_dir, args.epochs
    )
    print('Load embeddings', model_file)
    model = load_checkpoint(model_file)
    state_dict = model['model_state_dict']

    embeds = {
        USER: state_dict['user.weight'].cpu().numpy()[:-1],
        PRODUCT: state_dict['product.weight'].cpu().numpy()[:-1],
        WORD: state_dict['word.weight'].cpu().numpy()[:-1],
        BRAND: state_dict['brand.weight'].cpu().numpy()[:-1],
        CATEGORY: state_dict['category.weight'].cpu().numpy()[:-1],
        RPRODUCT: state_dict['related_product.weight'].cpu().numpy()[:-1],
        PURCHASE: (
            state_dict['purchase'].cpu().numpy()[0],
            state_dict['purchase_bias.weight'].cpu().numpy(),
        ),
        MENTION: (
            state_dict['mentions'].cpu().numpy()[0],
            state_dict['mentions_bias.weight'].cpu().numpy(),
        ),
        DESCRIBED_AS: (
            state_dict['describe_as'].cpu().numpy()[0],
            state_dict['describe_as_bias.weight'].cpu().numpy(),
        ),
        PRODUCED_BY: (
            state_dict['produced_by'].cpu().numpy()[0],
            state_dict['produced_by_bias.weight'].cpu().numpy(),
        ),
        BELONG_TO: (
            state_dict['belongs_to'].cpu().numpy()[0],
            state_dict['belongs_to_bias.weight'].cpu().numpy(),
        ),
        ALSO_BOUGHT: (
            state_dict['also_bought'].cpu().numpy()[0],
            state_dict['also_bought_bias.weight'].cpu().numpy(),
        ),
        ALSO_VIEWED: (
            state_dict['also_viewed'].cpu().numpy()[0],
            state_dict['also_viewed_bias.weight'].cpu().numpy(),
        ),
        BOUGHT_TOGETHER: (
            state_dict['bought_together'].cpu().numpy()[0],
            state_dict['bought_together_bias.weight'].cpu().numpy(),
        ),
    }
    save_embed(args.dataset, embeds)

    if args.use_contrastive:
        aux = {
            'tail_projector': {
                k: v.cpu().numpy()
                for k, v in state_dict.items()
                if k.startswith('tail_projector.')
            },
            'relation_projectors': {
                k: v.cpu().numpy()
                for k, v in state_dict.items()
                if k.startswith('relation_projectors.')
            },
            'log_tau': state_dict['log_tau'].cpu().numpy(),
            'tau': float(np.exp(state_dict['log_tau'].cpu().item())),
        }
        save_structcl_aux(args.dataset, aux)
        print('Saved StructCL auxiliary parameters separately to structcl_aux.pkl')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=BEAUTY,
                        choices=[BEAUTY, CD, CELL, CLOTH])
    parser.add_argument('--name', type=str, default='train_transe_model')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)

    # Baseline optimizer settings.
    parser.add_argument('--lr', type=float, default=0.5)
    parser.add_argument('--momentum', type=float, default=0.0)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--l2_lambda', type=float, default=0.0)
    parser.add_argument('--max_grad_norm', type=float, default=5.0)
    parser.add_argument('--embed_size', type=int, default=100)
    parser.add_argument('--num_neg_samples', type=int, default=5)

    # StructCL-KGE settings.
    parser.add_argument('--use_contrastive', type=int, default=0,
                        choices=[0, 1])
    parser.add_argument('--tau', type=float, default=0.07)
    parser.add_argument('--min_tau', type=float, default=0.03)
    parser.add_argument('--max_tau', type=float, default=0.20)
    parser.add_argument('--contrastive_weight', type=float, default=0.20,
                        help='lambda in L = L_KGE + lambda * L_CL')
    parser.add_argument('--contrastive_warmup_epochs', type=int, default=3)
    parser.add_argument('--contrastive_dropout', type=float, default=0.10)
    parser.add_argument('--hard_negative_k', type=int, default=16,
                        help='top-k hardest valid in-batch negatives; <=0 uses all')
    parser.add_argument('--proj_dim', type=int, default=100)
    parser.add_argument('--cl_lr_scale', type=float, default=0.10,
                        help='projection-head LR / baseline embedding LR')

    parser.add_argument('--steps_per_checkpoint', type=int, default=100000)
    parser.add_argument('--checkpoint_folder', type=str, default='checkpoint')
    parser.add_argument('--log_folder', type=str, default='log')
    parser.add_argument('--log_file_name', type=str, default='train_log.txt')
    parser.add_argument('--is_resume_from_checkpoint', type=int, default=0,
                        choices=[0, 1])
    parser.add_argument('--logging_mode', type=str, default='a')
    args = parser.parse_args()

    # Must happen before the first CUDA availability query.
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    cuda_available = torch.cuda.is_available()
    args.device = torch.device('cuda:0' if cuda_available else 'cpu')
    print('args.gpu:', args.gpu)
    print('torch.cuda.is_available():', cuda_available)
    print('args.device:', args.device)

    args.dir = '{}/{}'.format(TMP_DIR[args.dataset], args.name)
    os.makedirs(args.dir, exist_ok=True)

    args.checkpoint_dir = '{}/{}'.format(args.dir, args.checkpoint_folder)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    args.log_dir = '{}/{}'.format(args.dir, args.log_folder)
    os.makedirs(args.log_dir, exist_ok=True)

    global logger
    logger = get_logger(
        args.log_dir + '/' + args.log_file_name,
        mode=args.logging_mode,
    )
    logger.info(args)

    set_random_seed(args.seed)
    train(args)
    extract_embeddings(args)


if __name__ == '__main__':
    main()
