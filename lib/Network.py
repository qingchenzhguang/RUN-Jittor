# -*- coding: utf-8 -*-
import jittor as jt
from lib.Modules import Selectivemamba, GPM, REM11, BasicConv2d, SpatialAttentionExtractor, GCM_pvt, GCM3, REU7, VSSBlock
from lib.get_m_hat import SparsePipeline
from lib.pvtv2_encoder import pvt_v2_b4
from lib.resnet import resnet50_features
from lib.jt_common import interpolate, adaptive_avg_pool2d_1x1, adaptive_max_pool2d_1x1


class ChannelAttention(jt.nn.Module):
    def __init__(self, in_channels, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = AdaptiveAvgPool2d1x1()
        self.max_pool = AdaptiveMaxPool2d1x1()
        self.fc = jt.nn.Sequential(
            jt.nn.Conv2d(in_channels, in_channels // ratio, kernel_size=1, bias=False),
            jt.nn.ReLU(),
            jt.nn.Conv2d(in_channels // ratio, in_channels, kernel_size=1, bias=False))
        self.sigmoid = jt.nn.Sigmoid()

    def execute(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class AdaptiveAvgPool2d1x1(jt.nn.Module):
    def execute(self, x):
        return adaptive_avg_pool2d_1x1(x)


class AdaptiveMaxPool2d1x1(jt.nn.Module):
    def execute(self, x):
        return adaptive_max_pool2d_1x1(x)


class SpatialAttention(jt.nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv = jt.nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = jt.nn.Sigmoid()

    def execute(self, x):
        avg_out = jt.mean(x, dim=1, keepdims=True)
        max_out = jt.max(x, dim=1, keepdims=True)
        x = jt.concat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))


class ContextualFeatureAggregation(jt.nn.Module):
    def __init__(self, in_channels):
        super(ContextualFeatureAggregation, self).__init__()
        self.channel_attention = ChannelAttention(in_channels)
        self.spatial_attention = SpatialAttention()
        self.conv3 = jt.nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1)
        self.conv1 = jt.nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)
        self.upsample = jt.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv_final = jt.nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)

    def execute(self, fc_k_plus1, fa_k):
        fc_k_plus1_up = self.upsample(fc_k_plus1)
        combined_features = jt.concat([fc_k_plus1_up, fa_k], dim=1)
        combined_features = self.conv3(combined_features)
        ca_out = self.channel_attention(combined_features)
        combined_features = combined_features * ca_out
        sa_out = self.spatial_attention(combined_features)
        fc_k = combined_features * sa_out
        combined = jt.concat([fa_k, fc_k], dim=1)
        return self.conv_final(combined)


class IntraLayerFeatureAggregation(jt.nn.Module):
    def __init__(self, in_channels, out_channels):
        super(IntraLayerFeatureAggregation, self).__init__()
        self.conv1 = jt.nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.conv3 = jt.nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.conv5 = jt.nn.Conv2d(in_channels, in_channels, kernel_size=5, padding=2)
        self.conv3_2 = jt.nn.Conv2d(in_channels * 2, in_channels, kernel_size=3, padding=1)
        self.conv5_2 = jt.nn.Conv2d(in_channels * 2, in_channels, kernel_size=5, padding=2)
        self.crb = jt.nn.Sequential(
            jt.nn.Conv2d(out_channels * 3, out_channels, kernel_size=3, padding=1),
            jt.nn.ReLU(),
            jt.nn.BatchNorm2d(out_channels))

    def execute(self, x):
        x_compressed = self.conv1(x)
        f3 = self.conv3(x_compressed)
        f5 = self.conv5(x_compressed)
        f_combined = jt.concat([f3, f5], dim=1)
        f_combined_3x3 = self.conv3_2(f_combined)
        f_combined_5x5 = self.conv5_2(f_combined)
        f_35 = f_combined_3x3 * f_combined_5x5
        f_aggregated = self.crb(jt.concat([f3, f5, f_35], dim=1))
        output = x_compressed + f_aggregated
        return output


class UNetConvBlock(jt.nn.Module):
    def __init__(self, in_size, out_size, relu_slope=0.1):
        super(UNetConvBlock, self).__init__()
        self.identity = jt.nn.Conv2d(in_size, out_size, 1, 1, 0)
        self.conv_1 = jt.nn.Conv2d(in_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_1 = jt.nn.LeakyReLU(relu_slope)
        self.conv_2 = jt.nn.Conv2d(out_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_2 = jt.nn.LeakyReLU(relu_slope)

    def execute(self, x):
        out = self.conv_1(x)
        out = self.relu_1(out)
        out = self.relu_2(self.conv_2(out))
        out += self.identity(x)
        return out


class CALayer(jt.nn.Module):
    def __init__(self, channel, reduction):
        super(CALayer, self).__init__()
        self.avg_pool = AdaptiveAvgPool2d1x1()
        self.conv_du = jt.nn.Sequential(
            jt.nn.Conv2d(channel, channel // reduction, 1, padding=0, bias=True),
            jt.nn.ReLU(),
            jt.nn.Conv2d(channel // reduction, channel, 1, padding=0, bias=True),
            jt.nn.Sigmoid())
        self.process = jt.nn.Sequential(
            jt.nn.Conv2d(channel, channel, 3, stride=1, padding=1),
            jt.nn.ReLU(),
            jt.nn.Conv2d(channel, channel, 3, stride=1, padding=1))

    def execute(self, x):
        y = self.process(x)
        y = self.avg_pool(y)
        z = self.conv_du(y)
        return z * y + x


class UNetConvBlock_fre(jt.nn.Module):
    def __init__(self, in_size, out_size, relu_slope=0.1, use_HIN=True):
        super(UNetConvBlock_fre, self).__init__()
        self.identity = jt.nn.Conv2d(in_size, out_size, 1, 1, 0)
        self.conv_1 = jt.nn.Conv2d(in_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_1 = jt.nn.LeakyReLU(relu_slope)
        self.conv_2 = jt.nn.Conv2d(out_size, out_size, kernel_size=3, padding=1, bias=True)
        self.relu_2 = jt.nn.LeakyReLU(relu_slope)
        if use_HIN:
            self.norm = jt.nn.InstanceNorm2d(out_size // 2, affine=True)
        self.use_HIN = use_HIN

    def execute(self, x):
        out = self.conv_1(x)
        if self.use_HIN:
            out_1, out_2 = jt.chunk(out, 2, dim=1)
            out = jt.concat([self.norm(out_1), out_2], dim=1)
        out = self.relu_1(out)
        out = self.relu_2(self.conv_2(out))
        out += self.identity(x)
        return out


class InvBlock(jt.nn.Module):
    def __init__(self, channel_num, channel_split_num, clamp=0.8):
        super(InvBlock, self).__init__()
        self.split_len1 = channel_split_num
        self.split_len2 = channel_num - channel_split_num
        self.clamp = clamp
        self.F = UNetConvBlock_fre(self.split_len2, self.split_len1)
        self.G = UNetConvBlock_fre(self.split_len1, self.split_len2)
        self.H = UNetConvBlock_fre(self.split_len1, self.split_len2)

    def execute(self, x):
        x1 = x[:, 0:self.split_len1]
        x2 = x[:, self.split_len1:self.split_len1 + self.split_len2]
        y1 = x1 + self.F(x2)
        # NOTE: use a local variable, not self.s — assigning an intermediate
        # Var to self makes jittor register it as a module parameter on every
        # forward (model.parameters() changes shape/order, memory is retained).
        s = self.clamp * (jt.sigmoid(self.H(y1)) * 2 - 1)
        y2 = x2 * jt.exp(s) + self.G(y1)
        out = jt.concat((y1, y2), 1)
        return out


class SpaBlock(jt.nn.Module):
    def __init__(self, nc):
        super(SpaBlock, self).__init__()
        self.block = InvBlock(nc, nc // 2)

    def execute(self, x):
        return x + self.block(x)


class SpatialFuse(jt.nn.Module):
    def __init__(self, in_nc):
        super(SpatialFuse, self).__init__()
        self.spatial_process = SpaBlock(in_nc)
        self.frequency_spatial = jt.nn.Conv2d(in_nc, in_nc, 3, 1, 1)
        self.cat = jt.nn.Conv2d(2 * in_nc, in_nc, 3, 1, 1)

    def execute(self, x):
        xori = x
        x = self.spatial_process(x)
        x_freq_spatial = self.frequency_spatial(x)
        xcat = jt.concat([x, x_freq_spatial], 1)
        x_out = self.cat(xcat)
        return x_out + xori


class ChannelFuse(jt.nn.Module):
    def __init__(self, in_nc):
        super(ChannelFuse, self).__init__()
        self.spatial_process = SpaBlock(in_nc)
        self.frequency_spatial = jt.nn.Conv2d(in_nc, in_nc, 1, 1, 0)
        self.cat = jt.nn.Conv2d(2 * in_nc, in_nc, 1, 1, 0)

    def execute(self, x):
        xori = x
        x = self.spatial_process(x)
        x_freq_spatial = self.frequency_spatial(x)
        xcat = jt.concat([x, x_freq_spatial], 1)
        x_out = self.cat(xcat)
        return x_out + xori


class ProcessBlock(jt.nn.Module):
    def __init__(self, nc):
        super(ProcessBlock, self).__init__()
        self.spa = SpatialFuse(nc)
        self.cha = ChannelFuse(nc)

    def execute(self, x):
        x = self.spa(x)
        x = self.cha(x)
        return x


class ProcessNet(jt.nn.Module):
    def __init__(self, nc):
        super(ProcessNet, self).__init__()
        self.conv0 = jt.nn.Conv2d(nc, nc, 3, 1, 1)
        self.conv1 = ProcessBlock(nc)
        self.downsample1 = jt.nn.Conv2d(nc, nc * 2, stride=2, kernel_size=2, padding=0)
        self.conv2 = ProcessBlock(nc * 2)
        self.downsample2 = jt.nn.Conv2d(nc * 2, nc * 3, stride=2, kernel_size=2, padding=0)
        self.conv3 = ProcessBlock(nc * 3)
        self.up1 = jt.nn.ConvTranspose2d(nc * 5, nc * 2, 1, 1)
        self.conv4 = ProcessBlock(nc * 2)
        self.up2 = jt.nn.ConvTranspose2d(nc * 3, nc * 1, 1, 1)
        self.conv5 = ProcessBlock(nc)
        self.convout = jt.nn.Conv2d(nc, nc, 3, 1, 1)

    def execute(self, x):
        x = self.conv0(x)
        x01 = self.conv1(x)
        x1 = self.downsample1(x01)
        x12 = self.conv2(x1)
        x2 = self.downsample2(x12)
        x3 = self.conv3(x2)
        x34 = self.up1(jt.concat([interpolate(x3, size=(x12.shape[2], x12.shape[3]), mode='bilinear', align_corners=False), x12], 1))
        x4 = self.conv4(x34)
        x4 = self.up2(jt.concat([interpolate(x4, size=(x01.shape[2], x01.shape[3]), mode='bilinear', align_corners=False), x01], 1))
        x5 = self.conv5(x4)
        xout = self.convout(x5)
        return xout


class InteractNet(jt.nn.Module):
    def __init__(self, inchannel, nc, outchannel):
        super(InteractNet, self).__init__()
        self.extract = jt.nn.Conv2d(inchannel, nc, 1, 1, 0)
        self.process = ProcessNet(nc)
        self.recons = jt.nn.Conv2d(nc, outchannel, 1, 1, 0)

    def execute(self, x):
        x_f = self.extract(x)
        x_f = self.process(x_f) + x_f
        y = self.recons(x_f)
        return y


class ChannelAttentionEnhancement(jt.nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttentionEnhancement, self).__init__()
        self.avg_pool = AdaptiveAvgPool2d1x1()
        self.max_pool = AdaptiveMaxPool2d1x1()
        self.fc = jt.nn.Sequential(jt.nn.Conv2d(in_planes, in_planes // 16, 1, bias=False), jt.nn.ReLU(), jt.nn.Conv2d(in_planes // 16, in_planes, 1, bias=False))
        self.sigmoid = jt.nn.Sigmoid()

    def execute(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


def compute_B_k_hat(B_k_1, image, m_k, Lambda):
    ones_matrix = jt.ones_like(image)
    L = (1 + Lambda) * ones_matrix + 1e-6
    term2 = Lambda * B_k_1 + image - m_k * image
    B_k_hat = term2 / L
    return B_k_hat


class Network(jt.nn.Module):
    def __init__(self, channels=128):
        super(Network, self).__init__()
        self.shared_encoder = resnet50_features()
        self.GCM3 = GCM3(256, channels)
        self.GPM = GPM(in_channels=2048)
        self.REM11 = REM11(channels, channels)
        self.cam = ChannelAttentionEnhancement(channels)
        self.sam = SpatialAttentionExtractor()
        self.adjustIllu_model = InteractNet(inchannel=7, nc=8, outchannel=3)
        self.Lambda = jt.nn.Parameter(jt.array([0.01]))
        self.pipeline = SparsePipeline()
        self.IAF = IntraLayerFeatureAggregation(channels, channels)
        self.CAF = ContextualFeatureAggregation(channels)
        self.conv3_fea = jt.nn.Conv2d(channels * 2, channels, kernel_size=1, stride=1, padding=0)
        self.pipeline = SparsePipeline()
        self.conv_final = jt.nn.Conv2d(2, 1, kernel_size=3, padding=1)
        self.conv_b = jt.nn.Conv2d(7, 3, kernel_size=3, padding=1)
        self.conv_final2 = jt.nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def execute(self, x):
        image = x
        en_feats = self.shared_encoder(x)
        x0, x1, x2, x3, x4 = en_feats
        LL, LH, HL, HH, f1, f2, f3, f4 = self.GCM3(x1, x2, x3, x4)
        f1_a, f2_a, f3_a, f4_a = self.IAF(f1), self.IAF(f2), self.IAF(f3), self.IAF(f4)
        f3 = self.CAF(f4_a, f3_a)
        x = jt.concat([f3, f3_a], dim=1)
        f3 = self.conv3_fea(x)
        f2 = self.CAF(f3, f2_a)
        x = jt.concat([f2, f2_a], dim=1)
        f2 = self.conv3_fea(x)
        f1 = self.CAF(f2, f1_a)
        x = jt.concat([f1, f1_a], dim=1)
        f1 = self.conv3_fea(x)
        prior_cam = self.GPM(x4)
        pred_0 = interpolate(prior_cam, size=(image.shape[2], image.shape[3]), mode='bilinear', align_corners=False)
        pred_m5_hat = pred_0
        I = jt.ones_like(pred_0)
        pred_b0 = (I - pred_0) * image
        pred_m4_hat = self.pipeline(image, pred_b0, pred_0, pred_m5_hat, pred_0)
        selective_mamba = Selectivemamba()
        prior_cam4 = selective_mamba(f4, pred_m4_hat, pred_b0, image)
        pred_m4 = interpolate(prior_cam4, size=(image.shape[2], image.shape[3]), mode='bilinear', align_corners=False)
        f4, f3, f2, f1, bound_f4, bound_f3, bound_f2, bound_f1 = self.REM11([f1, f2, f3, f4], prior_cam, image)
        x = jt.concat([pred_m4 * 0.1, f4], dim=1)
        f4 = self.conv_final2(x)
        x = jt.concat([pred_m4_hat * 0.1, f4], dim=1)
        f4 = self.conv_final(x)
        pred_b4_hat = compute_B_k_hat(pred_b0, image, f4, Lambda=self.Lambda)
        x = jt.concat([f4, pred_b4_hat, image], dim=1)
        pred_b4 = self.adjustIllu_model(x)
        pred_b3_hat = compute_B_k_hat(pred_b4, image, f3, Lambda=self.Lambda)
        x = jt.concat([f3, pred_b3_hat, image], dim=1)
        pred_b3 = self.adjustIllu_model(x)
        pred_b2_hat = compute_B_k_hat(pred_b3, image, f2, Lambda=self.Lambda)
        x = jt.concat([f2, pred_b2_hat, image], dim=1)
        pred_b2 = self.adjustIllu_model(x)
        pred_b1_hat = compute_B_k_hat(pred_b2, image, f1, Lambda=self.Lambda)
        x = jt.concat([f1, pred_b1_hat, image], dim=1)
        pred_b1 = self.adjustIllu_model(x)
        return pred_0, f4, f3, f2, f1, bound_f3, bound_f2, bound_f1, pred_b0, pred_b4, pred_b3, pred_b2, pred_b1


class Network_pvt(jt.nn.Module):
    def __init__(self, channels=128):
        super(Network_pvt, self).__init__()
        self.GCM3 = GCM_pvt(64, channels)
        self.GPM = GPM(in_channels=512)
        self.REM11 = REM11(channels, channels)
        self.cam = ChannelAttentionEnhancement(channels)
        self.sam = SpatialAttentionExtractor()
        self.adjustIllu_model = InteractNet(inchannel=7, nc=8, outchannel=3)
        self.Lambda = jt.nn.Parameter(jt.array([0.01]))
        self.pipeline = SparsePipeline()
        self.IAF = IntraLayerFeatureAggregation(channels, channels)
        self.CAF = ContextualFeatureAggregation(channels)
        self.conv3_fea = jt.nn.Conv2d(channels * 2, channels, kernel_size=1, stride=1, padding=0)
        self.pipeline = SparsePipeline()
        self.encoder = pvt_v2_b4()
        self.conv_final = jt.nn.Conv2d(2, 1, kernel_size=3, padding=1)
        self.conv_b = jt.nn.Conv2d(7, 3, kernel_size=3, padding=1)
        self.conv_final2 = jt.nn.Conv2d(2, 1, kernel_size=3, padding=1)

    def execute(self, x):
        image = x
        features = self.encoder(x)
        x1 = features[0]
        x2 = features[1]
        x3 = features[2]
        x4 = features[3]
        LL, LH, HL, HH, f1, f2, f3, f4 = self.GCM3(x1, x2, x3, x4)
        f1_a, f2_a, f3_a, f4_a = self.IAF(f1), self.IAF(f2), self.IAF(f3), self.IAF(f4)
        f3 = self.CAF(f4_a, f3_a)
        x = jt.concat([f3, f3_a], dim=1)
        f3 = self.conv3_fea(x)
        f2 = self.CAF(f3, f2_a)
        x = jt.concat([f2, f2_a], dim=1)
        f2 = self.conv3_fea(x)
        f1 = self.CAF(f2, f1_a)
        x = jt.concat([f1, f1_a], dim=1)
        f1 = self.conv3_fea(x)
        prior_cam = self.GPM(x4)
        pred_0 = interpolate(prior_cam, size=(image.shape[2], image.shape[3]), mode='bilinear', align_corners=False)
        pred_m5_hat = pred_0
        I = jt.ones_like(pred_0)
        pred_b0 = (I - pred_0) * image
        pred_m4_hat = self.pipeline(image, pred_b0, pred_0, pred_m5_hat, pred_0)
        selective_mamba = Selectivemamba()
        prior_cam4 = selective_mamba(f4, pred_m4_hat, pred_b0, image)
        pred_m4 = interpolate(prior_cam4, size=(image.shape[2], image.shape[3]), mode='bilinear', align_corners=False)
        f4, f3, f2, f1, bound_f4, bound_f3, bound_f2, bound_f1 = self.REM11([f1, f2, f3, f4], prior_cam, image)
        x = jt.concat([pred_m4 * 0.1, f4], dim=1)
        f4 = self.conv_final2(x)
        x = jt.concat([pred_m4_hat * 0.1, f4], dim=1)
        f4 = self.conv_final(x)
        pred_b4_hat = compute_B_k_hat(pred_b0, image, f4, Lambda=self.Lambda)
        x = jt.concat([f4, pred_b4_hat, image], dim=1)
        pred_b4 = self.adjustIllu_model(x)
        pred_b3_hat = compute_B_k_hat(pred_b4, image, f3, Lambda=self.Lambda)
        x = jt.concat([f3, pred_b3_hat, image], dim=1)
        pred_b3 = self.adjustIllu_model(x)
        pred_b2_hat = compute_B_k_hat(pred_b3, image, f2, Lambda=self.Lambda)
        x = jt.concat([f2, pred_b2_hat, image], dim=1)
        pred_b2 = self.adjustIllu_model(x)
        pred_b1_hat = compute_B_k_hat(pred_b2, image, f1, Lambda=self.Lambda)
        x = jt.concat([f1, pred_b1_hat, image], dim=1)
        pred_b1 = self.adjustIllu_model(x)
        return pred_0, f4, f3, f2, f1, bound_f3, bound_f2, bound_f1, pred_b0, pred_b4, pred_b3, pred_b2, pred_b1
