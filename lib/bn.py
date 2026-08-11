# -*- coding: utf-8 -*-
"""Torch-aligned BatchNorm2d for the RUN Jittor port.

Jittor's autodiff mis-computes the gradient of the pattern used by its stock
BatchNorm forward: ``x * w.broadcast(x) + b.broadcast(x)`` where ``w`` and
``b`` themselves depend on ``x`` through batch statistics.  The gradient of
such shared-variable broadcast expressions is wrong (often ~0 or several times
too large), which makes training diverge even though the forward pass is
correct.

This module re-implements BatchNorm2d as a custom ``Function`` with explicit,
analytic forward/backward formulas (the standard BN backward), bypassing the
broken autodiff path.  Running-stat updates follow torch: the running variance
uses the unbiased estimator (N/(N-1)).
"""
import jittor as jt
from jittor import Function, init


class _BatchNormFn(Function):
    def execute(self, x, weight, bias, mean, var, eps, training):
        self.x = x
        self.weight = weight
        self.mean = mean
        self.var = var
        self.eps = eps
        dims = [0] + list(range(2, x.ndim))
        xhat = (x - mean.broadcast(x, dims)) / jt.sqrt(var.broadcast(x, dims) + eps)
        y = xhat * weight.broadcast(x, dims) + bias.broadcast(x, dims)
        return y

    def grad(self, dy):
        x, weight, mean, var = self.x, self.weight, self.mean, self.var
        eps = self.eps
        dims = [0] + list(range(2, x.ndim))
        n = 1
        for d in dims:
            n *= x.shape[d]
        sigma = jt.sqrt(var + eps)
        xhat = (x - mean.broadcast(x, dims)) / sigma.broadcast(x, dims)
        dxhat = dy * weight.broadcast(x, dims)
        mean_dxhat = jt.mean(dxhat, dims=dims)
        mean_dxhat_xhat = jt.mean(dxhat * xhat, dims=dims)
        dx = (dxhat - mean_dxhat.broadcast(x, dims) - xhat * mean_dxhat_xhat.broadcast(x, dims)) \
            / sigma.broadcast(x, dims)
        dweight = (dy * xhat).sum(dims=dims)
        dbias = dy.sum(dims=dims)
        return dx, dweight, dbias, None, None, None, None


class BatchNorm2d(jt.nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True):
        super().__init__()
        self.num_features = num_features
        self.is_train = True
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.weight = init.constant((num_features,), "float32", 1.0) if affine else 1.0
        self.bias = init.constant((num_features,), "float32", 0.0) if affine else 0.0
        self.running_mean = init.constant((num_features,), "float32", 0.0).stop_grad()
        self.running_var = init.constant((num_features,), "float32", 1.0).stop_grad()

    def execute(self, x):
        dims = [0] + list(range(2, x.ndim))
        if self.is_train:
            xmean = jt.mean(x, dims=dims)
            # Numerically stable, torch-compatible batch variance.  The
            # E[x^2]-E[x]^2 form used by stock jittor suffers catastrophic
            # cancellation for feature maps with large means.
            xvar = jt.mean((x - xmean.broadcast(x, dims)) ** 2, dims=dims).maximum(0.0)
            n = 1
            for d in dims:
                n *= x.shape[d]
            # torch-compatible running statistics: unbiased variance estimate.
            self.running_mean.update(
                self.running_mean + (xmean.reshape((-1,)) - self.running_mean) * self.momentum)
            self.running_var.update(
                self.running_var + (xvar.reshape((-1,)) * (n / (n - 1)) - self.running_var) * self.momentum)
            return _BatchNormFn.apply(x, self.weight, self.bias, xmean, xvar, self.eps, True)
        else:
            return _BatchNormFn.apply(
                x, self.weight, self.bias, self.running_mean, self.running_var, self.eps, False)
