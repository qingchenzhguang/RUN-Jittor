# -*- coding: utf-8 -*-
'Jittor helpers mirroring torch functions used by RUN.'
import jittor as jt


def interpolate(x, size=None, scale_factor=None, mode='bilinear', align_corners=False):
    if size is None and scale_factor is not None:
        size = (int(x.shape[2] * scale_factor), int(x.shape[3] * scale_factor))
    return jt.nn.resize(x, size, mode=mode, align_corners=align_corners)


def adaptive_avg_pool2d_1x1(x):
    return jt.mean(x, dims=[2, 3], keepdims=True)


def adaptive_max_pool2d_1x1(x):
    return jt.max(x, dims=[2, 3], keepdims=True)


def trunc_normal_(var, mean=0.0, std=1.0, a=-2.0, b=2.0):
    jt.init.trunc_normal_(var, mean, std, a, b)
    return var


def kaiming_normal_(var):
    jt.init.kaiming_normal_(var)
    return var


def softmax_stable(x, dim=-1):
    # Explicit stable softmax: avoids the fused softmax code op, whose CUDA
    # kernel lacks sm_120 support in this Jittor build. Matches torch softmax.
    x_max = jt.max(x, dim=dim, keepdims=True)
    e = jt.exp(x - x_max)
    return e / jt.sum(e, dim=dim, keepdims=True)
