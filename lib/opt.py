# -*- coding: utf-8 -*-
"""Leak-free Adam for the RUN Jittor port.

The stock ``jt.optim.Adam`` updates parameters with ``p.update(new_value)``
where ``new_value`` still carries a gradient graph. Jittor then retains the
backward graph of every updated parameter, leaking roughly 0.4-0.9 GB per
training step (this port runs out of 24 GB VRAM within ~10-20 steps).

Calling ``.stop_grad()`` on the new value before ``assign`` breaks that
retention. This class mirrors the math of ``jt.optim.Adam`` but always
detaches the updated values.
"""
import jittor as jt


class Adam:
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 grad_clip=None):
        self.params = [p for p in params if not p.is_stop_grad()]
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.m = [jt.zeros(p.shape, p.dtype).stop_grad() for p in self.params]
        self.v = [jt.zeros(p.shape, p.dtype).stop_grad() for p in self.params]
        self.grads = [None] * len(self.params)
        self.n_step = 0
        self.param_groups = [{'params': self.params, 'lr': lr}]

    def zero_grad(self):
        self.grads = [None] * len(self.params)

    def backward(self, loss):
        self.grads = jt.grad(loss, self.params, retain_graph=False)

    def step(self):
        self.n_step += 1
        n = float(self.n_step)
        b0, b1 = self.betas
        for p, g, m, v in zip(self.params, self.grads, self.m, self.v):
            if g is None:
                continue
            g = g.stop_grad()
            if self.grad_clip is not None:
                g = jt.minimum(jt.maximum(g, -self.grad_clip), self.grad_clip).stop_fuse()
            if self.weight_decay:
                g = (p * self.weight_decay + g).stop_grad()
            m_new = (b0 * m + (1 - b0) * g).stop_grad().stop_fuse()
            v_new = (b1 * v + (1 - b1) * g * g).stop_grad().stop_fuse()
            m.data = m_new
            v.data = v_new
            step_size = self.lr * jt.sqrt(1 - b1 ** n) / (1 - b0 ** n)
            # Use m_new/v_new directly (the updated values) instead of reading
            # m/v after a lazy update: in large graphs jittor's scheduler may
            # evaluate the read before the update is applied, which would make
            # every step use stale Adam state.
            # CRITICAL: use `p.data = value` instead of `p.update(value)`.
            # jittor's `update` copies the *flags* of the assigned value onto
            # the parameter, so a detached (stop_grad) update value poisons the
            # parameter's stop_grad flag and training freezes from step 2
            # onward.  Direct data assignment keeps the flag intact while the
            # value stays detached (no backward-graph retention / memory leak).
            p.data = (p - m_new * step_size / (jt.sqrt(v_new) + self.eps)).stop_grad().stop_fuse()
