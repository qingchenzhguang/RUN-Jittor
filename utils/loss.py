"""RUN 损失函数的 Jittor 实现（与原版 Train.py / util/utils.py 对齐）"""
import numpy as np
import jittor as jt


def get_coef(iter_percentage, method):
    """UAL 损失权重系数（与原版一致，纯 numpy）"""
    if method == "linear":
        milestones = (0.3, 0.7)
        coef_range = (0, 1)
        min_point, max_point = min(milestones), max(milestones)
        min_coef, max_coef = min(coef_range), max(coef_range)
        if iter_percentage < min_point:
            ual_coef = min_coef
        elif iter_percentage > max_point:
            ual_coef = max_coef
        else:
            ratio = (max_coef - min_coef) / (max_point - min_point + 1e-6)
            ual_coef = ratio * (iter_percentage - min_point)
    elif method == "cos":
        coef_range = (0, 1)
        min_coef, max_coef = min(coef_range), max(coef_range)
        normalized_coef = (1 - np.cos(iter_percentage * np.pi)) / 2
        ual_coef = normalized_coef * (max_coef - min_coef) + min_coef
    else:
        ual_coef = 1.0
    return ual_coef


def _bce_with_logits(pred, mask):
    """数值稳定的 BCE-with-logits：max(p,0) - p*m + log(1+exp(-|p|))"""
    return jt.maximum(pred, 0) - mask * pred + jt.log(1 + jt.exp(-jt.abs(pred)))


def structure_loss(pred, mask):
    """加权 BCE + 加权 IoU（PraNet 风格，与原版逐行对齐）"""
    weit = 1 + 5 * jt.abs(jt.nn.Pool(31, 1, 15, None, op='mean')(mask) - mask)
    wbce = _bce_with_logits(pred, mask)
    wbce = (weit * wbce).sum(dim=2).sum(dim=2) / (weit.sum(dim=2).sum(dim=2) + 1e-6)

    pred_s = jt.sigmoid(pred)
    inter = ((pred_s * mask) * weit).sum(dim=2).sum(dim=2)
    union = ((pred_s + mask) * weit).sum(dim=2).sum(dim=2)
    wiou = 1 - (inter + 1) / (union - inter + 1 + 1e-6)
    return (wbce + wiou).mean()


def dice_loss(predict, target):
    """边界图 Dice 损失（与原版逐行对齐）"""
    smooth = 1
    p = 2
    valid_mask = jt.ones_like(target)
    predict = predict.reshape(predict.shape[0], -1)
    target = target.reshape(target.shape[0], -1)
    valid_mask = valid_mask.reshape(valid_mask.shape[0], -1)
    num = (predict * target * valid_mask).sum(dim=1) * 2 + smooth
    den = ((predict.pow(p) + target.pow(p)) * valid_mask).sum(dim=1) + smooth
    loss = 1 - num / den
    return loss.mean()


def cal_ual(seg_logits, seg_gts):
    """不确定性感知损失（与原版 util/utils.py 对齐）"""
    assert seg_logits.shape == seg_gts.shape, (seg_logits.shape, seg_gts.shape)
    sigmoid_x = jt.sigmoid(seg_logits)
    loss_map = 1 - (2 * sigmoid_x - 1).abs().pow(2)
    return loss_map.mean()


def mse_loss(pred, target):
    """MSE（重建一致性损失，与原版 nn.MSELoss 对齐）"""
    return ((pred - target) ** 2).mean()


def total_loss(preds, images, gts, edges, ual_coef=1.0):
    """组合总损失（与原版 Train.py:73-83 对齐）
    preds: 13 个输出 [pred_0, f4, f3, f2, f1, bound_f3, bound_f2, bound_f1, pred_b0, pred_b4, pred_b3, pred_b2, pred_b1]"""
    loss_init = structure_loss(preds[0], gts) * 0.0625 + structure_loss(preds[1], gts) * 0.125 \
        + structure_loss(preds[2], gts) * 0.25 + structure_loss(preds[3], gts) * 0.5
    loss_final = structure_loss(preds[4], gts)

    loss_edge = dice_loss(preds[5], edges) * 0.125 + dice_loss(preds[6], edges) * 0.25 \
        + dice_loss(preds[7], edges) * 0.5

    loss_reconstructed = mse_loss(preds[1] * images + preds[8], images) * 0.125 \
        + mse_loss(preds[2] * images + preds[9], images) * 0.25 \
        + mse_loss(preds[3] * images + preds[10], images) * 0.5 \
        + mse_loss(preds[4] * images + preds[11], images)

    ual_loss = cal_ual(preds[4], gts) * ual_coef
    return loss_init + loss_final + loss_edge + 2 * ual_loss
