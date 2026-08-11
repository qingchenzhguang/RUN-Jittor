# -*- coding: utf-8 -*-
"""Build PVT V2-B4 initial weights (w0) for RUN-Jittor.

用法（在 RUN-main（PyTorch 原版）环境下执行，用于把官方 PVT V2-B4 预训练权重
转成 RUN 的 PVT 初始权重）：

    python tools/build_w0_pvt.py \
        --pvt_ckpt /path/to/pvt_v2_b4.pth \
        --out_dir /path/to/out

输出：
    w0_pvt_torch.pth   （RUN Network_pvt 全量 state dict，torch 加载用 strict=False）
    w0_pvt.npz         （过滤死参数后的 numpy 权重，供 jittor 转换）

说明：
- 官方 PVT V2-B4 预训练权重下载：
  https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b4.pth
  （国内可用 ghfast.top 代理前缀加速）
- 过滤规则与 ResNet w0 一致：去掉 torch 中 forward 被注释掉的
  frequency_process 死参数，以及 num_batches_tracked 缓冲。
"""
import argparse
import os
import sys

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pvt_ckpt', required=True, help='official pvt_v2_b4.pth')
    parser.add_argument('--out_dir', default='.', help='output directory')
    parser.add_argument('--run_main', default='./RUN-main',
                        help='RUN-main (torch) repo path')
    args = parser.parse_args()
    sys.path.insert(0, args.run_main)

    os.makedirs(args.out_dir, exist_ok=True)
    from lib.Network import Network_pvt

    model = Network_pvt(channels=192)
    pvt_sd = torch.load(args.pvt_ckpt, map_location='cpu')
    missing, unexpected = model.encoder.load_state_dict(pvt_sd, strict=False)
    print('encoder missing:', len(missing), missing[:5])
    print('encoder unexpected:', len(unexpected), unexpected[:8])

    out = {}
    skip = 0
    for k, v in model.state_dict().items():
        if 'frequency_process' in k or 'num_batches_tracked' in k:
            skip += 1
            continue
        out[k] = v
    torch.save(out, os.path.join(args.out_dir, 'w0_pvt_torch.pth'))
    np.savez(os.path.join(args.out_dir, 'w0_pvt.npz'),
             **{k: v.cpu().numpy() for k, v in out.items()})
    print('saved w0_pvt_torch.pth + w0_pvt.npz, keys:', len(out), 'skipped', skip)


if __name__ == '__main__':
    main()
