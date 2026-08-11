import jittor as jt


def repeat_group(x, H):
    b, g, n, l = x.shape
    x = jt.unsqueeze(x, 2)
    x = x.broadcast((b, g, H, n, l))
    return x.reshape(b, g * H, n, l)


def _scan_parallel(deltaA, deltaB_u):
    """Parallel selective scan (Hillis-Steele) for x_l = a_l x_{l-1} + b_l.

    Each element (a_i, b_i) is an affine map x -> a_i x + b_i; composing maps
    is associative: (a1,b1) o (a2,b2) = (a1*a2, a1*b2 + b1). A log2(L)-round
    Hillis-Steele scan computes all prefixes with only multiply/add (no
    division, no cumsum), keeping the graph O(L log L) tiny and avoiding both
    the jittor fusion-compiler crash of the O(L) unrolled loop and the NaN
    gradients of the prefix-product/division formulation.
    """
    a = deltaA
    b = deltaB_u
    L = a.shape[-1]
    offset = 1
    while offset < L:
        ones = jt.ones_like(a[..., :offset])
        zeros = jt.zeros_like(b[..., :offset])
        a_shift = jt.concat([ones, a[..., :-offset]], dim=-1)
        b_shift = jt.concat([zeros, b[..., :-offset]], dim=-1)
        # combine: (a_shift, b_shift) composed with (a, b) -> (a_shift*a, a_shift*b + b_shift)
        a_new = (a * a_shift).stop_fuse()
        b_new = (a * b_shift + b).stop_fuse()
        a = a_new
        b = b_new
        offset *= 2
    return b


def selective_scan_ref_jt(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    u = u.float32()
    delta = delta.float32()
    if delta_bias is not None:
        delta = delta + delta_bias.reshape(-1, 1)
    if delta_softplus:
        delta = jt.nn.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.ndim >= 3
    is_variable_C = C.ndim >= 3
    B = B.float32()
    C = C.float32()
    # deltaA: (b,d,n,l) = exp(delta (b,d,1,l) * A (1,d,n,1))
    deltaA = jt.exp(delta.unsqueeze(2) * A.unsqueeze(0).unsqueeze(-1)).stop_fuse()
    if not is_variable_B:
        deltaB_u = delta.unsqueeze(2) * B.unsqueeze(0).unsqueeze(-1) * u.unsqueeze(2)
    else:
        if B.ndim == 3:
            deltaB_u = delta.unsqueeze(2) * B.unsqueeze(1) * u.unsqueeze(2)
        else:
            B4 = repeat_group(B, dim // B.shape[1])
            deltaB_u = delta.unsqueeze(2) * B4 * u.unsqueeze(2)
    deltaB_u = deltaB_u.stop_fuse()
    x = _scan_parallel(deltaA, deltaB_u)
    if not is_variable_C:
        C_exp = C.unsqueeze(0).unsqueeze(-1)       # (1,d,n,1)
    elif C.ndim == 3:
        C_exp = C.unsqueeze(1)                     # (b,1,n,l)
    else:
        C_exp = repeat_group(C, dim // C.shape[1]) # (b,d,n,l)
    y = (x * C_exp).sum(-2)
    out = y if D is None else y + u * D.reshape(-1, 1)
    if z is not None:
        out = out * jt.nn.silu(z)
    return out
