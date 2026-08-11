# -*- coding: utf-8 -*-
"""Convert PVT w0 numpy weights to a Jittor pkl checkpoint.

用法（jittor 环境）：
    python tools/make_w0_pvt_jt.py --npz /path/to/w0_pvt.npz --out /path/to/w0_pvt_jt.pkl
"""
import argparse

import numpy as np
import jittor as jt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--npz', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    jt.flags.log_silent = 1
    w = np.load(args.npz)
    sd = {k: jt.array(v) for k, v in w.items()}
    jt.save(sd, args.out)
    print('jt pkl saved, keys:', len(sd))


if __name__ == '__main__':
    main()
