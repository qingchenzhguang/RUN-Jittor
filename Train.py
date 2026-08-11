# -*- coding: utf-8 -*-
'''RUN (COD) - Jittor single GPU training script.

Mirrors RUN-main/Train.py with DDP / AMP scaler removed:
    - optimizer: Adam(lr=1e-4), cosine schedule T_max=20 eta_min=1e-5
    - per-param gradient clamp +-clip (0.5)
    - loss: structure_loss x4 + final + dice(edge) + MSE(reconstruct) + 2*ual
    - data: utils/data.py get_loader (same augmentations as the torch version)

Usage:
    python3 Train.py --train_root /path/to/TrainDataset --val_root /path/to/val
        --batchsize 2 --trainsize 384 --epoch 3000 --save_path ./snapshot/run/
'''
import os
os.environ.setdefault('use_cutt', '0')
import argparse
import pickle
import random
import logging
import time
import numpy as np
import jittor as jt
from tqdm import tqdm
jt.flags.use_cuda = 1
jt.flags.log_silent = 1

from lib.Network import Network, Network_pvt
from lib.jt_common import interpolate
from lib.opt import Adam as LeakFreeAdam
from utils.data import get_loader, test_dataset
from utils.loss import structure_loss, dice_loss, cal_ual, mse_loss, get_coef


def clip_gradient(optimizer, grad_clip):
    for pg in optimizer.param_groups:
        for p, g in zip(pg['params'], pg['grads']):
            if p.is_stop_grad():
                continue
            g.update(jt.clamp(g, -grad_clip, grad_clip))

def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=30):
    decay = decay_rate ** (epoch // decay_epoch)
    optimizer.lr = decay * init_lr
    return optimizer.lr


def load_weights(model, path):
    sd = jt.load(path)
    if isinstance(sd, dict):
        sd = {str(k)[7:] if str(k).startswith('module.') else str(k): v for k, v in sd.items()}
    model.load_state_dict(sd)
    print('load model from', path)


def save_checkpoint(path, model, optimizer, epoch, step_in_epoch, global_step, lr, sched_last,
                    best_mae=None, total_step=None):
    """Save a full resume checkpoint (model + Adam state + scheduler + RNG)."""
    # model in jittor-native format (same as model.save / w0 style); jt.load +
    # load_state_dict is the proven working restore path.  Optimizer/meta in a
    # sidecar .meta pickle.
    model.save(path)
    meta = {
        'resume': True,
        'opt_m': [np.array(m) for m in optimizer.m],
        'opt_v': [np.array(v) for v in optimizer.v],
        'opt_n': optimizer.n_step,
        'epoch': epoch,
        'step_in_epoch': step_in_epoch,
        'global_step': global_step,
        'total_step': total_step,
        'lr': lr,
        'sched_last': sched_last,
        'best_mae': best_mae,
        'rng': {'random': random.getstate(), 'numpy': np.random.get_state()},
    }
    with open(path + '.meta', 'wb') as f:
        pickle.dump(meta, f)
    print('[Resume] saved checkpoint -> %s (epoch %d, step %d/%s, global %d)'
          % (path, epoch, step_in_epoch, total_step, global_step))


def load_checkpoint(path):
    """Return resume info dict if ``path`` is a full checkpoint, else None."""
    try:
        with open(path + '.meta', 'rb') as f:
            ckpt = pickle.load(f)
    except Exception:
        return None
    if isinstance(ckpt, dict) and ckpt.get('resume'):
        ckpt['model_file'] = path
        return ckpt
    return None


def restore_model(model, ckpt):
    load_weights(model, ckpt['model_file'])


def train(train_loader, model, optimizer, epoch, opt, resume_step=0, start_global=0,
          save_interval=500, sched_last=0, best_mae=1.0):
    model.train()
    loss_all = 0.0
    epoch_step = 0
    total_step = len(train_loader) // opt.batchsize
    step = 0
    global_step = start_global
    pbar = tqdm(total=total_step, desc='Epoch %d/%d' % (epoch, opt.epoch),
                unit='step', dynamic_ncols=True, leave=True)
    t0 = time.time()
    try:
        for i, (images, gts, edges) in enumerate(train_loader, start=1):
            if i <= resume_step:
                # consume batches that were already trained before interruption
                continue
            if opt.max_steps and step >= opt.max_steps:
                break
            ual_coef = get_coef(iter_percentage=i / total_step, method='cos')
            preds = model(images)
            ual_loss = cal_ual(seg_logits=preds[4], seg_gts=gts) * ual_coef
            loss_init = structure_loss(preds[0], gts) * 0.0625 + structure_loss(preds[1], gts) * 0.125             + structure_loss(preds[2], gts) * 0.25 + structure_loss(preds[3], gts) * 0.5
            loss_final = structure_loss(preds[4], gts)
            loss_edge = dice_loss(preds[5], edges) * 0.125 + dice_loss(preds[6], edges) * 0.25             + dice_loss(preds[7], edges) * 0.5
            loss_reconstructed = mse_loss(preds[1] * images + preds[8], images) * 0.125             + mse_loss(preds[2] * images + preds[9], images) * 0.25             + mse_loss(preds[3] * images + preds[10], images) * 0.5             + mse_loss(preds[4] * images + preds[11], images)
            loss = loss_init + loss_final + loss_edge + 2 * ual_loss
            optimizer.zero_grad()
            optimizer.backward(loss)
            optimizer.step()
            step += 1
            epoch_step += 1
            global_step += 1
            loss_val = float(loss)
            loss_all += loss_val
            jt.gc()
            pbar.update(1)
            pbar.set_postfix(loss='%.4f' % loss_val, lr='%.1e' % optimizer.lr)
            pbar.set_description(
                'Epoch %d/%d Step %d/%d loss %.4f | %.2fs/step ETA %.0fs'
                % (epoch, opt.epoch, i, total_step, loss_val,
                   (time.time() - t0) / i,
                   (time.time() - t0) / i * (total_step - i)))
            if i % 100 == 0 or i == total_step or i == 1:
                print('Epoch [%03d/%03d], Step [%04d/%04d], Total_loss: %.4f'
                      % (epoch, opt.epoch, i, total_step, loss_val), flush=True)
                logging.info('Epoch [%03d/%03d], Step [%04d/%04d], Total_loss: %.4f'
                             % (epoch, opt.epoch, i, total_step, loss_val))
            if i % save_interval == 0:
                save_checkpoint(os.path.join(opt.save_path, 'checkpoint_last.pkl'), model, optimizer,
                                epoch, i, global_step, optimizer.lr, sched_last, best_mae, total_step)
    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        if not os.path.exists(opt.save_path):
            os.makedirs(opt.save_path)
        model.save(os.path.join(opt.save_path, 'Net_epoch_%d.pkl' % (epoch + 1)))
        save_checkpoint(os.path.join(opt.save_path, 'checkpoint_last.pkl'), model, optimizer,
                        epoch, step, global_step, optimizer.lr, sched_last, best_mae, total_step)
        print('Save checkpoints successfully!')
        raise
    pbar.close()
    if epoch_step > 0:
        loss_all /= epoch_step
        print('Epoch [%03d/%03d], Loss_AVG: %.4f' % (epoch, opt.epoch, loss_all))
        logging.info('Epoch [%03d/%03d], Loss_AVG: %.4f' % (epoch, opt.epoch, loss_all))
        save_checkpoint(os.path.join(opt.save_path, 'checkpoint_last.pkl'), model, optimizer,
                        epoch, total_step, global_step, optimizer.lr, sched_last, best_mae, total_step)
    return epoch_step


def val(val_dataset, model, epoch, opt):
    model.eval()
    mae_sum = 0.0
    count = 0
    for i in range(val_dataset.size):
        image, gt, _name = val_dataset[i]
        image = jt.array(image).unsqueeze(0)
        gt = np.asarray(gt, np.float32)
        gt = gt / (gt.max() + 1e-8)
        result = model(image)
        res = interpolate(result[4], size=gt.shape, mode='bilinear', align_corners=False)
        res = jt.sigmoid(res)
        res = res.data.squeeze()
        res = (res - res.min()) / (res.max() - res.min() + 1e-8)
        mae_sum += np.sum(np.abs(res - gt)) / (gt.shape[0] * gt.shape[1])
        count += 1
    mae = mae_sum / max(count, 1)
    print('Epoch: %d, MAE: %.6f' % (epoch, mae))
    logging.info('Epoch: %d, MAE: %.6f' % (epoch, mae))
    return mae


def main():
    parser = argparse.ArgumentParser(description='RUN Jittor training (single GPU)')
    parser.add_argument('--epoch', type=int, default=3000, help='epoch number')
    parser.add_argument('--backbone', type=str, default='resnet50', choices=['resnet50', 'pvt'])
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--batchsize', type=int, default=3, help='training batch size')
    parser.add_argument('--trainsize', type=int, default=384, help='training dataset size')
    parser.add_argument('--clip', type=float, default=0.5, help='gradient clipping margin')
    parser.add_argument('--decay_rate', type=float, default=0.1, help='decay rate of learning rate')
    parser.add_argument('--decay_epoch', type=int, default=80, help='every n epochs decay learning rate')
    parser.add_argument('--load', type=str, default=None, help='train from checkpoints (torch pth or jittor pkl)')
    parser.add_argument('--train_root', type=str, default='/dataset/COD/TrainDataset/',
                        help='the training rgb images root (contains Imgs or Image, GT, Edge)')
    parser.add_argument('--val_root', type=str, default=None, help='the validation images root')
    parser.add_argument('--save_path', type=str, default='./snapshot/run/', help='the path to save model and log')
    parser.add_argument('--max_steps', type=int, default=0, help='max steps per epoch (0 = all)')
    parser.add_argument('--val_interval', type=int, default=5, help='validate every n epochs')
    parser.add_argument('--save_interval', type=int, default=500, help='save resume checkpoint every n steps')
    opt = parser.parse_args()
    if not os.path.exists(opt.save_path):
        os.makedirs(opt.save_path)
    logging.basicConfig(filename=os.path.join(opt.save_path, 'log.log'),
                        format='[%(asctime)s-%(levelname)s:%(message)s]',
                        level=logging.INFO, filemode='a', datefmt='%Y-%m-%d %H:%M:%S')
    logging.info('Config: epoch: %d; lr: %f; batchsize: %d; trainsize: %d; clip: %f; '
                 'decay_rate: %f; save_path: %s'
                 % (opt.epoch, opt.lr, opt.batchsize, opt.trainsize, opt.clip,
                    opt.decay_rate, opt.save_path))
    model_cls = Network_pvt if opt.backbone == 'pvt' else Network
    model = model_cls(channels=192)
    resume_info = None
    if opt.load is not None:
        resume_info = load_checkpoint(opt.load)
        if resume_info is not None:
            restore_model(model, resume_info)
            print('[Resume] full checkpoint loaded from', opt.load)
        else:
            load_weights(model, opt.load)
    print('DEBUG param flags:', [p.flags for p in list(model.parameters())[:3]], flush=True)
    optimizer = LeakFreeAdam(model.parameters(), opt.lr, grad_clip=opt.clip)
    # last_epoch=0: 让 jittor 的余弦调度与 torch 完全同相位
    # （PyTorch 在 optimizer.step() 之前调用 scheduler.step() 会跳过第一个值，
    #  即 torch ep1 直接用 cos(1) 的 lr；jittor 默认 last_epoch=-1 时 ep1 用 base_lr，
    #  差一个 epoch 相位。这里对齐成 torch 的序列。）
    cosine_schedule = jt.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=20, eta_min=1e-5, last_epoch=0)
    best_mae = 1.0
    if resume_info is not None:
        optimizer.m = [jt.array(a) for a in resume_info['opt_m']]
        optimizer.v = [jt.array(a) for a in resume_info['opt_v']]
        optimizer.n_step = resume_info['opt_n']
        optimizer.lr = resume_info['lr']
        cosine_schedule.last_epoch = resume_info['sched_last']
        best_mae = resume_info.get('best_mae', 1.0)
        rng = resume_info.get('rng')
        if rng:
            random.setstate(rng['random'])
            np.random.set_state(rng['numpy'])
    train_root = opt.train_root
    img_dir = 'Imgs' if os.path.isdir(os.path.join(train_root, 'Imgs')) else 'Image'
    train_loader = get_loader(image_root=os.path.join(train_root, img_dir) + '/',
                              gt_root=os.path.join(train_root, 'GT') + '/',
                              edge_root=os.path.join(train_root, 'Edge') + '/',
                              batchsize=opt.batchsize, trainsize=opt.trainsize, num_workers=0)
    val_dataset = None
    if opt.val_root and os.path.isdir(opt.val_root):
        v_img_dir = 'Imgs' if os.path.isdir(os.path.join(opt.val_root, 'Imgs')) else 'Image'
        val_dataset = test_dataset(image_root=os.path.join(opt.val_root, v_img_dir) + '/',
                                   gt_root=os.path.join(opt.val_root, 'GT') + '/',
                                   testsize=opt.trainsize)
    start_epoch = 1
    resume_step = 0
    start_global = 0
    if resume_info is not None:
        start_global = resume_info.get('global_step', 0)
        if resume_info['step_in_epoch'] >= resume_info.get('total_step', 0):
            start_epoch = resume_info['epoch'] + 1
        else:
            start_epoch = resume_info['epoch']
            resume_step = resume_info['step_in_epoch']

    print('Start train...')
    try:
        for epoch in range(start_epoch, opt.epoch):
            if not (epoch == start_epoch and resume_step > 0):
                adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
                cosine_schedule.step()
            logging.info('current lr: %.7f' % optimizer.lr)
            done = train(train_loader, model, optimizer, epoch, opt,
                         resume_step=resume_step, start_global=start_global,
                         save_interval=opt.save_interval,
                         sched_last=cosine_schedule.last_epoch, best_mae=best_mae)
            start_global += done
            resume_step = 0
            if val_dataset is not None and (epoch % opt.val_interval == 0 or epoch > 10):
                mae = val(val_dataset, model, epoch, opt)
                if epoch == 1:
                    best_mae = mae
                elif mae < best_mae:
                    best_mae = mae
                    model.save(os.path.join(opt.save_path, 'Net_epoch_best.pkl'))
                    print('Save state_dict successfully! Best epoch: %d.' % epoch)
    except KeyboardInterrupt:
        print('Keyboard Interrupt: save model and exit.')
        model.save(os.path.join(opt.save_path, 'Net_epoch_%d.pkl' % (epoch + 1)))
        print('Save checkpoints successfully!')


if __name__ == '__main__':
    main()
