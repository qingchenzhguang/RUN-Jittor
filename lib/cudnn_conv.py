# -*- coding: utf-8 -*-
"""cuDNN-backed Conv2d for the RUN Jittor port.

The default jittor Conv2d builds the convolution as reindex + broadcast +
multiply + reduce. During backward the fused op materialises an im2col-style
intermediate of ~12 GB at 384x384 / batch 2, which (a) blows the 24 GB VRAM
limit and (b) triggers a jittor fusion-compiler bug (segfault / 
"member.size() <= var_num") on some graphs.

This module dispatches forward/backward to jittor's cuDNN bindings
(cudnn_conv / cudnn_conv_backward_x / cudnn_conv_backward_w), which use
implicit-GEMM convolution and avoid the huge intermediate entirely.
"""
import jittor as jt
from jittor import Function
from jittor import init


class _CudnnConvFn(Function):
    def execute(self, x, w, stride, padding, dilation, groups):
        self.save = (x, w, stride, padding, dilation, groups)
        # jit.load() restores parameters as CPU vars; the cuDNN custom op does
        # not accept CPU-flagged inputs, so force a device transfer here.
        x = x * 1.0
        w = w * 1.0
        return jt.cudnn.ops.cudnn_conv(
            x, w,
            stride[0], stride[1],
            padding[0], padding[1],
            dilation[0], dilation[1],
            groups,
        ).stop_fuse()

    def grad(self, dy):
        x, w, stride, padding, dilation, groups = self.save
        n, c, h, w_in = x.shape
        kh, kw = w.shape[2], w.shape[3]
        dx = jt.cudnn.ops.cudnn_conv_backward_x(
            w, dy, h, w_in,
            stride[0], stride[1],
            padding[0], padding[1],
            dilation[0], dilation[1],
            groups,
        ).stop_fuse()
        dw = jt.cudnn.ops.cudnn_conv_backward_w(
            x, dy, kh, kw,
            stride[0], stride[1],
            padding[0], padding[1],
            dilation[0], dilation[1],
            groups,
        ).stop_fuse()
        return dx, dw


class CudnnConv2d(jt.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.groups = groups
        self.weight = init.invariant_uniform(
            [out_channels, in_channels // groups, self.kernel_size[0], self.kernel_size[1]],
            dtype='float')
        if bias:
            fan = 1
            for s in self.weight.shape[1:]:
                fan *= s
            bound = 1.0 / (fan ** 0.5)
            self.bias = init.uniform([out_channels], dtype='float', low=-bound, high=bound)
        else:
            self.bias = None

    def execute(self, x):
        y = _CudnnConvFn.apply(
            x, self.weight, self.stride, self.padding, self.dilation, self.groups)
        if self.bias is not None:
            y = y + self.bias.broadcast(y.shape, [0, 2, 3])
        return y


# Convenient alias so the rest of the port can do ``from lib.cudnn_conv import Conv2d``
Conv2d = CudnnConv2d
