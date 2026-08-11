# -*- coding: utf-8 -*-
"""RUN-Jittor library package.

Global fix: the default jittor ``Conv2d`` materialises an im2col-style
intermediate during backward (~12 GB at 384x384/batch2) and can also crash the
jittor fusion compiler on some graphs. We replace every ``jt.nn.Conv2d`` used
by the port with a cuDNN-backed implementation (implicit GEMM, negligible
intermediate memory, no reindex/broadcast fusion pattern).
"""
import jittor as jt

from lib.cudnn_conv import CudnnConv2d
from lib.bn import BatchNorm2d

jt.nn.Conv2d = CudnnConv2d
jt.nn.BatchNorm2d = BatchNorm2d
