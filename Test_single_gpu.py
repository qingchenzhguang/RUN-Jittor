# -*- coding: utf-8 -*-
'''RUN (COD) - Jittor single GPU testing script.

Mirrors RUN-main/Test_single_gpu.py: loads a torch .pth (or jittor .pkl)
checkpoint, runs single-GPU inference, writes normalized saliency maps and
reports per-dataset MAE.

Usage:
    python3 Test_single_gpu.py --pth_path /path/to/Net_epoch_best.pth \
        --test_dataset_path /path/to/data --datasets COD10K CAMO CHAMELEON
'''
import os
os.environ.setdefault('use_cutt', '0')
import argparse
import numpy as np
import cv2
import jittor as jt
jt.flags.use_cuda = 1
jt.flags.log_silent = 1

from lib.Network import Network, Network_pvt
from lib.jt_common import interpolate
from utils.data import test_dataset


def strip_module_prefix(state_dict):
    return {str(k)[7:] if str(k).startswith('module.') else str(k): v
            for k, v in state_dict.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--testsize', type=int, default=384, help='testing size')
    parser.add_argument('--channels', type=int, default=192)
    parser.add_argument('--backbone', type=str, default='resnet50', choices=['resnet50', 'pvt'])
    parser.add_argument('--pth_path', type=str, required=True)
    parser.add_argument('--test_dataset_path', type=str, required=True)
    parser.add_argument('--datasets', type=str, nargs='+', default=['COD10K', 'CAMO', 'CHAMELEON'])
    parser.add_argument('--image_dirname', type=str, default='Image',
                        help='subfolder name holding input images, e.g. Image or Imgs')
    opt = parser.parse_args()

    model_cls = Network_pvt if opt.backbone == 'pvt' else Network
    model = model_cls(channels=opt.channels)
    state_dict = strip_module_prefix(jt.load(opt.pth_path))
    model.load_state_dict(state_dict)
    model.eval()

    for _data_name in opt.datasets:
        data_path = os.path.join(opt.test_dataset_path, _data_name)
        save_path = './res/{}/{}/'.format(os.path.splitext(os.path.basename(opt.pth_path))[0],
                                          _data_name)
        os.makedirs(save_path, exist_ok=True)

        image_root = '{}/{}/'.format(data_path, opt.image_dirname)
        gt_root = '{}/GT/'.format(data_path)
        test_loader = test_dataset(image_root, gt_root, opt.testsize)

        mae_sum = 0
        for i in range(test_loader.size):
            image, gt, name = test_loader[i]
            print('> {} - {}'.format(_data_name, name))

            gt = np.asarray(gt, np.float32)
            gt = gt / (gt.max() + 1e-8)
            image = jt.array(image).unsqueeze(0)

            result = model(image)

            res = interpolate(result[4], size=gt.shape, mode='bilinear', align_corners=False)
            res = jt.sigmoid(res)
            res = res.data.squeeze()
            res = (res - res.min()) / (res.max() - res.min() + 1e-8)
            cv2.imwrite(save_path + name, res * 255)
            mae_sum += np.sum(np.abs(res - gt)) * 1.0 / (gt.shape[0] * gt.shape[1])

        mae = mae_sum / test_loader.size
        print('{} MAE: {}'.format(_data_name, mae))


if __name__ == '__main__':
    main()
