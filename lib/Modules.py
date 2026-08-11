# -*- coding: utf-8 -*-
import math
import jittor as jt
from lib.GatedConv import GatedConv2dWithActivation
from lib.selective_scan import selective_scan_ref_jt
from lib.jt_common import interpolate, adaptive_avg_pool2d_1x1, adaptive_max_pool2d_1x1, softmax_stable


class AdaptiveAvgPool2d1x1(jt.nn.Module):
    def execute(self, x):
        return adaptive_avg_pool2d_1x1(x)


class AdaptiveMaxPool2d1x1(jt.nn.Module):
    def execute(self, x):
        return adaptive_max_pool2d_1x1(x)


class SpatialAttentionExtractor(jt.nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttentionExtractor, self).__init__()
        self.samconv = jt.nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = jt.nn.Sigmoid()

    def execute(self, x):
        avg_out = jt.mean(x, dim=1, keepdims=True)
        max_out = jt.max(x, dim=1, keepdims=True)
        x = jt.concat([avg_out, max_out], dim=1)
        x = self.samconv(x)
        return self.sigmoid(x)


class SS2D(jt.nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2.0, dt_rank='auto', dt_min=0.001, dt_max=0.1, dt_init='random', dt_scale=1.0, dt_init_floor=1e-4, dropout=0.0, conv_bias=True, bias=False, **kwargs):
        super(SS2D, self).__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == 'auto' else dt_rank

        self.in_proj = jt.nn.Linear(self.d_model, self.d_inner * 2, bias=bias)
        self.conv2d = jt.nn.Conv2d(in_channels=self.d_inner, out_channels=self.d_inner, groups=self.d_inner, bias=conv_bias, kernel_size=d_conv, padding=(d_conv - 1) // 2)
        self.act = jt.nn.SiLU()

        x_proj = [jt.nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False) for _ in range(4)]
        self.x_proj_weight = jt.nn.Parameter(jt.stack([t.weight for t in x_proj], dim=0))

        dt_projs = [self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor) for _ in range(4)]
        self.dt_projs_weight = jt.nn.Parameter(jt.stack([t.weight for t in dt_projs], dim=0))
        self.dt_projs_bias = jt.nn.Parameter(jt.stack([t.bias for t in dt_projs], dim=0))

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        self.out_norm = jt.nn.LayerNorm(self.d_inner)
        self.out_proj = jt.nn.Linear(self.d_inner, self.d_model, bias=bias)
        self.dropout = jt.nn.Dropout(dropout) if dropout > 0.0 else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init='random', dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4):
        dt_proj = jt.nn.Linear(dt_rank, d_inner, bias=True)
        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == 'constant':
            jt.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == 'random':
            jt.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = jt.exp(jt.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        dt = jt.clamp(dt, min_v=dt_init_floor)
        inv_dt = dt + jt.log(-(jt.exp(-dt) - 1.0))
        dt_proj.bias = jt.nn.Parameter(inv_dt)
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, merge=True):
        A_log = jt.log(jt.arange(1, d_state + 1).float32())
        A_log = A_log.unsqueeze(0).broadcast((d_inner, d_state))
        if copies > 1:
            A_log = A_log.unsqueeze(0).broadcast((copies, d_inner, d_state))
            if merge:
                A_log = A_log.reshape(copies * d_inner, d_state)
        return jt.nn.Parameter(A_log)

    @staticmethod
    def D_init(d_inner, copies=1, merge=True):
        D = jt.ones(d_inner)
        if copies > 1:
            D = D.unsqueeze(0).broadcast((copies, d_inner))
            if merge:
                D = D.reshape(copies * d_inner)
        return jt.nn.Parameter(D)

    def forward_core(self, x):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = jt.stack([x.view(B, -1, L), x.transpose(2, 3).view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = jt.concat([x_hwwh, jt.flip(x_hwwh, -1)], dim=1)
        x_dbl = jt.linalg.einsum('b k d l, k c d -> b k c l', xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = jt.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = jt.linalg.einsum('b k r l, k d r -> b k d l', dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float32().view(B, -1, L)
        dts = dts.float32().view(B, -1, L)
        Bs = Bs.float32().view(B, K, -1, L)
        Cs = Cs.float32().view(B, K, -1, L)
        Ds = self.Ds.float32().reshape(-1)
        As = -jt.exp(self.A_logs.float32()).reshape(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float32().reshape(-1)
        out_y = selective_scan_ref_jt(xs, dts, As, Bs, Cs, Ds, z=None, delta_bias=dt_projs_bias, delta_softplus=True).view(B, K, -1, L)
        inv_y = jt.flip(out_y[:, 2:4], -1).view(B, 2, -1, L)
        wh_y = out_y[:, 1].view(B, -1, W, H).transpose(2, 3).view(B, -1, L)
        invwh_y = inv_y[:, 1].view(B, -1, W, H).transpose(2, 3).view(B, -1, L)
        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y

    def execute(self, x, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = jt.chunk(xz, 2, dim=-1)
        x = x.permute(0, 3, 1, 2)
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        y = y1 + y2 + y3 + y4
        y = y.transpose(1, 2).view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * jt.nn.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out


class VSSBlock(jt.nn.Module):
    def __init__(self, hidden_dim=0, drop_path=0.0, attn_drop_rate=0.0, d_state=16, expand=2.0, is_light_sr=False, **kwargs):
        super(VSSBlock, self).__init__()
        self.ln_1 = jt.nn.LayerNorm(hidden_dim, eps=1e-6)
        self.self_attention = SS2D(d_model=hidden_dim, d_state=d_state, expand=expand, dropout=attn_drop_rate, **kwargs)
        self.drop_path = jt.nn.DropPath(drop_path)
        self.skip_scale = jt.nn.Parameter(jt.ones(hidden_dim))
        self.conv_blk = CAB(hidden_dim, is_light_sr)
        self.ln_2 = jt.nn.LayerNorm(hidden_dim)
        self.skip_scale2 = jt.nn.Parameter(jt.ones(hidden_dim))

    def execute(self, input, x_size):
        B, L, C = input.shape
        input = input.view(B, x_size[0], x_size[1], C)
        x = self.ln_1(input)
        x = input * self.skip_scale + self.drop_path(self.self_attention(x))
        x = x * self.skip_scale2 + self.conv_blk(self.ln_2(x).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = x.view(B, -1, C)
        return x


class ChannelAttention(jt.nn.Module):
    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = jt.nn.Sequential(
            AdaptiveAvgPool2d1x1(),
            jt.nn.Conv2d(num_feat, num_feat // squeeze_factor, kernel_size=1, padding=0),
            jt.nn.ReLU(),
            jt.nn.Conv2d(num_feat // squeeze_factor, num_feat, kernel_size=1, padding=0),
            jt.nn.Sigmoid())

    def execute(self, x):
        y = self.attention(x)
        return x * y


class CAB(jt.nn.Module):
    def __init__(self, num_feat, is_light_sr=False, compress_ratio=3, squeeze_factor=30):
        super(CAB, self).__init__()
        if is_light_sr:
            compress_ratio = 2
            self.cab = jt.nn.Sequential(
                jt.nn.Conv2d(num_feat, num_feat // compress_ratio, kernel_size=1, stride=1, padding=0),
                jt.nn.Conv2d(num_feat // compress_ratio, num_feat // compress_ratio, kernel_size=3, stride=1, padding=1, groups=num_feat // compress_ratio),
                jt.nn.GELU(),
                jt.nn.Conv2d(num_feat // compress_ratio, num_feat, kernel_size=1, stride=1, padding=0),
                jt.nn.Conv2d(num_feat, num_feat, kernel_size=3, stride=1, padding=2, groups=num_feat, dilation=2),
                ChannelAttention(num_feat, squeeze_factor))
        else:
            self.cab = jt.nn.Sequential(
                jt.nn.Conv2d(num_feat, num_feat // compress_ratio, kernel_size=3, stride=1, padding=1),
                jt.nn.GELU(),
                jt.nn.Conv2d(num_feat // compress_ratio, num_feat, kernel_size=3, stride=1, padding=1),
                ChannelAttention(num_feat, squeeze_factor))

    def execute(self, x):
        return self.cab(x)


class Selectivemamba(jt.nn.Module):
    def __init__(self):
        super(Selectivemamba, self).__init__()
        self.out_y = jt.nn.Sequential(jt.nn.Conv2d(192, 1, kernel_size=3, padding=1))

    def execute(self, f4, m_hat, pred_b, image):
        B_divided = pred_b / (image + 1e-6)
        B_divided = jt.mean(B_divided, dim=1, keepdims=True)
        B_divided = interpolate(B_divided, size=(f4.shape[2], f4.shape[3]), mode='bilinear', align_corners=False)
        m_hat = interpolate(m_hat, size=(f4.shape[2], f4.shape[3]), mode='bilinear', align_corners=False)
        m_hat_min = jt.min(m_hat)
        m_hat_max = jt.max(m_hat)
        m_hat = (m_hat - m_hat_min) / (m_hat_max - m_hat_min + 1e-8)
        B_divided_min = jt.min(B_divided)
        B_divided_max = jt.max(B_divided)
        B_divided = (B_divided - B_divided_min) / (B_divided_max - B_divided_min + 1e-8)
        B, C, H, W = f4.shape
        VSS1 = VSSBlock(hidden_dim=f4.shape[1], is_light_sr=False)
        f41 = VSS1(f4.view(B, -1, C), (H, W))
        f41 = f41.view(B, C, H, W)
        VSS2 = VSSBlock(hidden_dim=f4.shape[1], is_light_sr=True)
        f42 = VSS2(f4.view(B, -1, C), (H, W))
        f42 = f42.view(B, C, H, W)
        f4 = f41 * m_hat + f42 * B_divided
        pred_m4 = self.out_y(f4)
        return pred_m4


class ConvLayer(jt.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super(ConvLayer, self).__init__()
        reflection_padding = kernel_size // 2
        self.reflection_pad = jt.nn.ReflectionPad2d(reflection_padding)
        self.conv2d = jt.nn.Conv2d(in_channels, out_channels, kernel_size, stride, dilation=1)

    def execute(self, x):
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        return out


class BasicConv2d(jt.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, need_relu=True, bn=jt.nn.BatchNorm2d):
        super(BasicConv2d, self).__init__()
        self.conv = jt.nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, bias=False)
        self.bn = bn(out_channels)
        self.relu = jt.nn.ReLU()
        self.need_relu = need_relu

    def execute(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.need_relu:
            x = self.relu(x)
        return x


class BasicDeConv2d(jt.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, out_padding=0, need_relu=True, bn=jt.nn.BatchNorm2d):
        super(BasicDeConv2d, self).__init__()
        self.conv = jt.nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, output_padding=out_padding, bias=False)
        self.bn = bn(out_channels)
        self.relu = jt.nn.ReLU()
        self.need_relu = need_relu

    def execute(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.need_relu:
            x = self.relu(x)
        return x


class PAM(jt.nn.Module):
    def __init__(self, in_channels):
        super(PAM, self).__init__()
        self.query_conv = jt.nn.Conv2d(in_channels=in_channels, out_channels=in_channels // 4, kernel_size=1)
        self.key_conv = jt.nn.Conv2d(in_channels=in_channels, out_channels=in_channels // 4, kernel_size=1)
        self.value_conv = jt.nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=1)
        self.gamma = jt.nn.Parameter(jt.zeros(1))

    def execute(self, x):
        m_batchsize, C, height, width = x.shape
        proj_query = self.query_conv(x).view(m_batchsize, -1, width * height).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(m_batchsize, -1, width * height)
        energy = jt.bmm(proj_query, proj_key)
        attention = softmax_stable(energy)
        proj_value = self.value_conv(x).view(m_batchsize, -1, width * height)
        out = jt.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, height, width)
        out = self.gamma * out + x
        return out


class GPM(jt.nn.Module):
    def __init__(self, dilation_series=[6, 12, 18], padding_series=[6, 12, 18], depth=128, in_channels=512):
        super(GPM, self).__init__()
        self.branch_main = jt.nn.Sequential(
            AdaptiveAvgPool2d1x1(),
            BasicConv2d(in_channels, depth, kernel_size=1, stride=1))
        self.branch0 = BasicConv2d(in_channels, depth, kernel_size=1, stride=1)
        self.branch1 = BasicConv2d(in_channels, depth, kernel_size=3, stride=1, padding=padding_series[0], dilation=dilation_series[0])
        self.branch2 = BasicConv2d(in_channels, depth, kernel_size=3, stride=1, padding=padding_series[1], dilation=dilation_series[1])
        self.branch3 = BasicConv2d(in_channels, depth, kernel_size=3, stride=1, padding=padding_series[2], dilation=dilation_series[2])
        self.head = jt.nn.Sequential(
            BasicConv2d(depth * 5, 256, kernel_size=3, padding=1),
            PAM(256))
        self.out = jt.nn.Sequential(
            jt.nn.Conv2d(256, 64, 3, padding=1),
            jt.nn.BatchNorm2d(64),
            jt.nn.PReLU(),
            jt.nn.Dropout2d(p=0.1),
            jt.nn.Conv2d(64, 1, 1))
        for m in self.modules():
            if isinstance(m, jt.nn.Conv2d):
                jt.init.gauss_(m.weight, 0.0, 0.01)
            elif isinstance(m, jt.nn.BatchNorm2d):
                jt.init.constant_(m.weight, 1.0)
                jt.init.constant_(m.bias, 0.0)

    def execute(self, x):
        size = (x.shape[2], x.shape[3])
        branch_main = self.branch_main(x)
        branch_main = interpolate(branch_main, size=size, mode='bilinear', align_corners=True)
        branch0 = self.branch0(x)
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        out = jt.concat([branch_main, branch0, branch1, branch2, branch3], 1)
        out = self.head(out)
        out = self.out(out)
        return out


class ETM(jt.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ETM, self).__init__()
        self.relu = jt.nn.ReLU()
        self.branch0 = BasicConv2d(in_channels, out_channels, 1)
        self.branch1 = jt.nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, kernel_size=(1, 3), padding=(0, 1)),
            BasicConv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=3, dilation=3))
        self.branch2 = jt.nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, kernel_size=(1, 5), padding=(0, 2)),
            BasicConv2d(out_channels, out_channels, kernel_size=(5, 1), padding=(2, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=5, dilation=5))
        self.branch3 = jt.nn.Sequential(
            BasicConv2d(in_channels, out_channels, 1),
            BasicConv2d(out_channels, out_channels, kernel_size=(1, 7), padding=(0, 3)),
            BasicConv2d(out_channels, out_channels, kernel_size=(7, 1), padding=(3, 0)),
            BasicConv2d(out_channels, out_channels, 3, padding=7, dilation=7))
        self.conv_cat = BasicConv2d(4 * out_channels, out_channels, 3, padding=1)
        self.conv_res = BasicConv2d(in_channels, out_channels, 1)

    def execute(self, x):
        x0 = self.branch0(x)
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x_cat = self.conv_cat(jt.concat((x0, x1, x2, x3), 1))
        x = self.relu(x_cat + self.conv_res(x))
        return x


class DWT(jt.nn.Module):
    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False

    def execute(self, x):
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        ll = x1 + x2 + x3 + x4
        lh = -x1 + x2 - x3 + x4
        hl = -x1 - x2 + x3 + x4
        hh = x1 - x2 - x3 + x4
        return ll, lh, hl, hh


class SA(jt.nn.Module):
    def __init__(self, channels):
        super(SA, self).__init__()
        self.sa = jt.nn.Sequential(
            jt.nn.Conv2d(channels, channels // 4, 3, padding=1, bias=True),
            jt.nn.ReLU(),
            jt.nn.Conv2d(channels // 4, 1, 3, padding=1, bias=True),
            jt.nn.Sigmoid())

    def execute(self, x):
        out = self.sa(x)
        y = x * out
        return y


class CA(jt.nn.Module):
    def __init__(self, lf=True):
        super(CA, self).__init__()
        self.ap = AdaptiveAvgPool2d1x1() if lf else AdaptiveMaxPool2d1x1()
        self.conv = jt.nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = jt.nn.Sigmoid()

    def execute(self, x):
        y = self.ap(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class AM(jt.nn.Module):
    def __init__(self, channels, lf):
        super(AM, self).__init__()
        self.CA = CA(lf=lf)
        self.SA = SA(channels)

    def execute(self, x):
        x = self.CA(x)
        x = self.SA(x)
        return x


class RB(jt.nn.Module):
    def __init__(self, channels, lf):
        super(RB, self).__init__()
        # torch: nn.InstanceNorm2d defaults to affine=False; jittor defaults to
        # affine=True, so pass affine=False explicitly to keep identical params.
        bn_cls = (lambda c: jt.nn.InstanceNorm2d(c, affine=False)) if lf else jt.nn.BatchNorm2d
        self.RB = BasicConv2d(channels, channels, 3, padding=1, bn=bn_cls)

    def execute(self, x):
        y = self.RB(x)
        return y + x


class ARB(jt.nn.Module):
    def __init__(self, channels, lf):
        super(ARB, self).__init__()
        self.lf = lf
        self.AM = AM(channels, lf)
        self.RB = RB(channels, lf)
        self.mean_conv1 = ConvLayer(1, 16, 1, 1)
        self.mean_conv2 = ConvLayer(16, 16, 3, 1)
        self.mean_conv3 = ConvLayer(16, 1, 1, 1)
        self.std_conv1 = ConvLayer(1, 16, 1, 1)
        self.std_conv2 = ConvLayer(16, 16, 3, 1)
        self.std_conv3 = ConvLayer(16, 1, 1, 1)

    def PONO(self, x, epsilon=1e-5):
        mean = jt.mean(x, dim=1, keepdims=True)
        std = jt.sqrt(jt.var(x, dim=1, keepdims=True, unbiased=True) + epsilon)
        output = (x - mean) / std
        return output, mean, std

    def execute(self, x):
        if self.lf:
            x, mean, std = self.PONO(x)
            mean = self.mean_conv3(self.mean_conv2(self.mean_conv1(mean)))
            std = self.std_conv3(self.std_conv2(self.std_conv1(std)))
        y = self.RB(x)
        y = self.AM(y)
        if self.lf:
            return y * std + mean
        return y


class BoxFilter(jt.nn.Module):
    def __init__(self, r):
        super(BoxFilter, self).__init__()
        self.r = r

    @staticmethod
    def _clip_slice(s, e, size):
        if s is not None and s < 0:
            s += size
        if e is not None and e < 0:
            e += size
        s = 0 if s is None else max(0, min(s, size))
        e = size if e is None else max(0, min(e, size))
        return s, e

    def diff_x(self, input, r):
        H = input.shape[2]
        s1, e1 = self._clip_slice(r, 2 * r + 1, H)
        s2, e2 = self._clip_slice(2 * r + 1, None, H)
        s3, e3 = self._clip_slice(None, -2 * r - 1, H)
        s4, e4 = self._clip_slice(-1, None, H)
        s5, e5 = self._clip_slice(-2 * r - 1, -r - 1, H)
        left = input[:, :, s1:e1]
        middle = input[:, :, s2:e2] - input[:, :, s3:e3]
        right = input[:, :, s4:e4] - input[:, :, s5:e5]
        return jt.concat([left, middle, right], dim=2)

    def diff_y(self, input, r):
        H = input.shape[3]
        s1, e1 = self._clip_slice(r, 2 * r + 1, H)
        s2, e2 = self._clip_slice(2 * r + 1, None, H)
        s3, e3 = self._clip_slice(None, -2 * r - 1, H)
        s4, e4 = self._clip_slice(-1, None, H)
        s5, e5 = self._clip_slice(-2 * r - 1, -r - 1, H)
        left = input[:, :, :, s1:e1]
        middle = input[:, :, :, s2:e2] - input[:, :, :, s3:e3]
        right = input[:, :, :, s4:e4] - input[:, :, :, s5:e5]
        return jt.concat([left, middle, right], dim=3)

    def execute(self, x):
        return self.diff_y(self.diff_x(jt.cumsum(x, dim=2), self.r).cumsum(dim=3), self.r)


class GF(jt.nn.Module):
    def __init__(self, r, eps=1e-8):
        super(GF, self).__init__()
        self.r = r
        self.eps = eps
        self.boxfilter = BoxFilter(r)
        self.epss = 1e-12

    def execute(self, lr_x, lr_y, hr_x, l_a):
        n_lrx, c_lrx, h_lrx, w_lrx = lr_x.shape
        n_lry, c_lry, h_lry, w_lry = lr_y.shape
        n_hrx, c_hrx, h_hrx, w_hrx = hr_x.shape
        assert h_lrx > 2 * self.r + 1 and w_lrx > 2 * self.r + 1, (
            'GF requires h/w > 2*r+1, got %dx%d with r=%d' % (h_lrx, w_lrx, self.r))
        N = self.boxfilter(jt.ones((1, 1, h_lrx, w_lrx)))
        l_a = jt.abs(l_a) + self.epss
        t_all = jt.sum(l_a)
        l_t = l_a / t_all
        mean_a = self.boxfilter(l_a) / N
        mean_a2xy = self.boxfilter(l_a * l_a * lr_x * lr_y) / N
        mean_tax = self.boxfilter(l_t * l_a * lr_x) / N
        mean_ay = self.boxfilter(l_a * lr_y) / N
        mean_a2x2 = self.boxfilter(l_a * l_a * lr_x * lr_x) / N
        mean_ax = self.boxfilter(l_a * lr_x) / N
        temp = jt.abs(mean_a2x2 - N * mean_tax * mean_ax)
        A = (mean_a2xy - N * mean_tax * mean_ay) / (temp + self.eps)
        b = (mean_ay - A * mean_ax) / mean_a
        A = self.boxfilter(A) / N
        b = self.boxfilter(b) / N
        mean_A = interpolate(A, (h_hrx, w_hrx), mode='bilinear', align_corners=True)
        mean_b = interpolate(b, (h_hrx, w_hrx), mode='bilinear', align_corners=True)
        return mean_A * hr_x + mean_b


class AGF(jt.nn.Module):
    def __init__(self, channels, lf):
        super(AGF, self).__init__()
        self.ARB = ARB(channels, lf)
        self.GF = GF(r=2, eps=1e-2)

    def execute(self, high_level, low_level):
        N, C, H, W = high_level.shape
        high_level_small = interpolate(high_level, size=(int(H / 2), int(W / 2)), mode='bilinear', align_corners=True)
        y = self.ARB(low_level)
        y = self.GF(high_level_small, low_level, high_level, y)
        return y


class AGFG(jt.nn.Module):
    def __init__(self, channels, lf):
        super(AGFG, self).__init__()
        self.GF1 = AGF(channels, lf)
        self.GF2 = AGF(channels, lf)
        self.GF3 = AGF(channels, lf)

    def execute(self, f1, f2, f3, f4):
        y = self.GF1(f2, f1)
        y = self.GF2(f3, y)
        y = self.GF3(f4, y)
        return y


class GCM4(jt.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCM4, self).__init__()
        self.T1 = ETM(in_channels, out_channels)
        self.T2 = ETM(in_channels * 2, out_channels)
        self.T3 = ETM(in_channels * 4, out_channels)
        self.T4 = ETM(in_channels * 8, out_channels)

    def execute(self, f1, f2, f3, f4):
        f1 = self.T1(f1)
        f2 = self.T2(f2)
        f3 = self.T3(f3)
        f4 = self.T4(f4)
        return f1, f2, f3, f4


class GCM3(jt.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCM3, self).__init__()
        self.T1 = ETM(in_channels, out_channels)
        self.T2 = ETM(in_channels * 2, out_channels)
        self.T3 = ETM(in_channels * 4, out_channels)
        self.T4 = ETM(in_channels * 8, out_channels)
        self.DWT = DWT()
        self.AGFG_LL = AGFG(out_channels, True)
        self.AGFG_LH = AGFG(out_channels, False)
        self.AGFG_HL = AGFG(out_channels, False)
        self.AGFG_HH = AGFG(out_channels, False)

    def execute(self, f1, f2, f3, f4):
        f1 = self.T1(f1)
        f2 = self.T2(f2)
        f3 = self.T3(f3)
        f4 = self.T4(f4)
        wf1 = self.DWT(f1)
        wf2 = self.DWT(f2)
        wf3 = self.DWT(f3)
        wf4 = self.DWT(f4)
        LL = self.AGFG_LL(wf4[0], wf3[0], wf2[0], wf1[0])
        LH = self.AGFG_LH(wf4[1], wf3[1], wf2[1], wf1[1])
        HL = self.AGFG_HL(wf4[2], wf3[2], wf2[2], wf1[2])
        HH = self.AGFG_HH(wf4[3], wf3[3], wf2[3], wf1[3])
        return LL, LH, HL, HH, f1, f2, f3, f4


class GCM_pvt(jt.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(GCM_pvt, self).__init__()
        self.T1 = ETM(in_channels, out_channels)
        self.T2 = ETM(in_channels * 2, out_channels)
        self.T3 = ETM(320, out_channels)
        self.T4 = ETM(in_channels * 8, out_channels)
        self.DWT = DWT()
        self.AGFG_LL = AGFG(out_channels, True)
        self.AGFG_LH = AGFG(out_channels, False)
        self.AGFG_HL = AGFG(out_channels, False)
        self.AGFG_HH = AGFG(out_channels, False)

    def execute(self, f1, f2, f3, f4):
        f1 = self.T1(f1)
        f2 = self.T2(f2)
        f3 = self.T3(f3)
        f4 = self.T4(f4)
        wf1 = self.DWT(f1)
        wf2 = self.DWT(f2)
        wf3 = self.DWT(f3)
        wf4 = self.DWT(f4)
        LL = self.AGFG_LL(wf4[0], wf3[0], wf2[0], wf1[0])
        LH = self.AGFG_LH(wf4[1], wf3[1], wf2[1], wf1[1])
        HL = self.AGFG_HL(wf4[2], wf3[2], wf2[2], wf1[2])
        HH = self.AGFG_HH(wf4[3], wf3[3], wf2[3], wf1[3])
        return LL, LH, HL, HH, f1, f2, f3, f4


class TFD(jt.nn.Module):
    def __init__(self, in_channels):
        super(TFD, self).__init__()
        self.conv = jt.nn.Sequential(
            jt.nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            jt.nn.ReLU(),
            jt.nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1))
        self.gatedconv = GatedConv2dWithActivation(in_channels * 2, in_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True, batch_norm=True, activation=jt.nn.LeakyReLU(0.2))

    def execute(self, feature_map, perior_repeat):
        uj = perior_repeat
        uj_conv = self.conv(uj)
        uj_1 = uj_conv + uj
        uj_i_feature = jt.concat([uj_1, feature_map], 1)
        uj_2 = uj_1 + self.gatedconv(uj_i_feature) - 3 * uj_conv
        return uj_2


class getAlpha(jt.nn.Module):
    def __init__(self, in_channels):
        super(getAlpha, self).__init__()
        self.avg_pool = AdaptiveAvgPool2d1x1()
        self.max_pool = AdaptiveMaxPool2d1x1()
        self.fc1 = jt.nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False)
        self.relu1 = jt.nn.ReLU()
        self.fc2 = jt.nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)
        self.sigmoid = jt.nn.Sigmoid()

    def execute(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class ODE(jt.nn.Module):
    def __init__(self, in_channels):
        super(ODE, self).__init__()
        self.F1 = jt.nn.Sequential(
            jt.nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            jt.nn.ReLU(),
            jt.nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1))
        self.F2 = jt.nn.Sequential(
            jt.nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            jt.nn.ReLU(),
            jt.nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1))
        self.getalpha = getAlpha(in_channels)

    def execute(self, feature_map):
        f1 = self.F1(feature_map)
        f2 = self.F2(f1 + feature_map)
        alpha = self.getalpha(jt.concat([f1, f2], dim=1))
        out = feature_map + f1 * alpha + f2 * (1 - alpha)
        return out


def _edge_enhance(img):
    g = jt.abs(img[:, :, :-1, :] - img[:, :, 1:, :])
    g = jt.concat([g, img[:, :, -1:, :]], dim=2)
    g_col = jt.abs(g[:, :, :, :-1] - g[:, :, :, 1:])
    g = jt.concat([g_col, g[:, :, :, -1:]], dim=3)
    return jt.clamp(img - g, 0, 1)


class REU7(jt.nn.Module):
    def __init__(self, in_channels, mid_channels):
        super(REU7, self).__init__()
        self.conv = jt.nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)
        self.out_y = jt.nn.Sequential(
            BasicConv2d(in_channels * 2, mid_channels, kernel_size=3, padding=1),
            BasicConv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1),
            jt.nn.Conv2d(mid_channels // 2, 1, kernel_size=3, padding=1))
        self.TFD = TFD(in_channels)
        self.out_B = jt.nn.Sequential(
            BasicDeConv2d(in_channels, mid_channels // 2, kernel_size=3, stride=2, padding=1, out_padding=1),
            BasicConv2d(mid_channels // 2, mid_channels // 4, kernel_size=3, padding=1),
            jt.nn.Conv2d(mid_channels // 4, 1, kernel_size=3, padding=1))
        self.ode = ODE(in_channels)

    def execute(self, x, prior_cam):
        prior_cam = interpolate(prior_cam, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=True)
        yt = self.conv(jt.concat([x, prior_cam.expand(-1, x.shape[1], -1, -1)], dim=1))
        ode_out = self.ode(yt)
        bound = self.out_B(ode_out)
        bound = _edge_enhance(bound)
        return bound


class REU6(jt.nn.Module):
    def __init__(self, in_channels, mid_channels):
        super(REU6, self).__init__()
        self.conv = jt.nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)
        self.out_y = jt.nn.Sequential(
            BasicConv2d(in_channels * 2, mid_channels, kernel_size=3, padding=1),
            BasicConv2d(mid_channels, mid_channels // 2, kernel_size=3, padding=1),
            jt.nn.Conv2d(mid_channels // 2, 1, kernel_size=3, padding=1))
        self.TFD = TFD(in_channels)
        self.out_B = jt.nn.Sequential(
            BasicDeConv2d(in_channels, mid_channels // 2, kernel_size=3, stride=2, padding=1, out_padding=1),
            BasicConv2d(mid_channels // 2, mid_channels // 4, kernel_size=3, padding=1),
            jt.nn.Conv2d(mid_channels // 4, 1, kernel_size=3, padding=1))
        self.ode = ODE(in_channels)

    def execute(self, x, prior_cam):
        prior_cam = interpolate(prior_cam, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=True)
        yt = self.conv(jt.concat([x, prior_cam.expand(-1, x.shape[1], -1, -1)], dim=1))
        ode_out = self.ode(yt)
        bound = self.out_B(ode_out)
        bound = _edge_enhance(bound)
        r_prior_cam = -1 * jt.sigmoid(prior_cam) + 1
        y = r_prior_cam.expand(-1, x.shape[1], -1, -1) * x
        cat2 = jt.concat([y, ode_out], dim=1)
        y = self.out_y(cat2)
        y = y + prior_cam
        return y, bound


class REM11(jt.nn.Module):
    def __init__(self, in_channels, mid_channels):
        super(REM11, self).__init__()
        self.REU_f1 = REU6(in_channels, mid_channels)
        self.REU_f2 = REU6(in_channels, mid_channels)
        self.REU_f3 = REU6(in_channels, mid_channels)
        self.REU_f4 = REU6(in_channels, mid_channels)

    def execute(self, x, prior_0, pic):
        f1, f2, f3, f4 = x
        f4_out, bound_f4 = self.REU_f4(f4, prior_0)
        f4 = interpolate(f4_out, size=(pic.shape[2], pic.shape[3]), mode='bilinear', align_corners=True)
        bound_f4 = interpolate(bound_f4, size=(pic.shape[2], pic.shape[3]), mode='bilinear', align_corners=True)
        f3_out, bound_f3 = self.REU_f3(f3, f4_out)
        f3 = interpolate(f3_out, size=(pic.shape[2], pic.shape[3]), mode='bilinear', align_corners=True)
        bound_f3 = interpolate(bound_f3, size=(pic.shape[2], pic.shape[3]), mode='bilinear', align_corners=True)
        f2_out, bound_f2 = self.REU_f2(f2, f3_out)
        f2 = interpolate(f2_out, size=(pic.shape[2], pic.shape[3]), mode='bilinear', align_corners=True)
        bound_f2 = interpolate(bound_f2, size=(pic.shape[2], pic.shape[3]), mode='bilinear', align_corners=True)
        f1_out, bound_f1 = self.REU_f1(f1, f2_out)
        f1 = interpolate(f1_out, size=(pic.shape[2], pic.shape[3]), mode='bilinear', align_corners=True)
        bound_f1 = interpolate(bound_f1, size=(pic.shape[2], pic.shape[3]), mode='bilinear', align_corners=True)
        return f4, f3, f2, f1, bound_f4, bound_f3, bound_f2, bound_f1
