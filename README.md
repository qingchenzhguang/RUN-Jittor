# RUN-Jittor

[![Jittor](https://img.shields.io/badge/Jittor-1.3.11-blue)](https://github.com/Jittor/jittor)
![Python](https://img.shields.io/badge/Python-3.10-orange)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2501.18783-b31b1b)](https://arxiv.org/abs/2501.18783)

**RUN: Reversible Unfolding Network for Concealed Object Segmentation**（ICML 2025）的
**Jittor 完整移植版**，与官方 PyTorch 实现（`RUN-main`）逐任务对齐。

- 论文：https://arxiv.org/abs/2501.18783
- 官方 PyTorch 仓库：https://github.com/ChunmingHe/RUN
- 本仓库（Jittor 实现）：https://github.com/qingchenzhguang/RUN-Jittor

提供 ResNet50 与 PVT V2-B4 两个骨干的完整实现，含训练/测试/权重转换脚本、
与 PyTorch 的对齐日志与性能记录。

---

## 1. 环境配置

```bash
conda create -n jt python=3.10
conda activate jt
pip install jittor numpy opencv-python tqdm Pillow
```

本实验环境：Jittor 1.3.11.0，Python 3.10，单卡 RTX 3090 24GB，CUDA 12.2（jittor 自带运行时）。

> PyTorch 对照版（`RUN-main`）环境：python3.12 + torch 2.3.0 + mamba-ssm==2.2.4 +
> causal-conv1d==1.4.0。mamba-ssm 的 pip 直装会从 GitHub 拉 wheel，国内可用
> `https://ghfast.top/` 代理前缀下载 wheel 后安装；导入若报 `libcudart.so.11.0`，
> 加 `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH`。

## 2. 数据准备

与论文一致，训练集为官方 **COD10K-train（3,040）+ CAMO-train（1,000）= 4,040 张**，
测试集为 CHAMELEON（76）、CAMO-test（250）、COD10K-test（2,026）、NC4K（4,121，本地实验用 619 子集）。

目录结构（`--train_root` 指向含 Imgs/GT/Edge 的目录）：

```
TrainDataset/
├── Imgs/   # 4,040 张（COD10K-CAM-*.jpg + camourflage_*.jpg）
├── GT/     # 4,040 张
└── Edge/   # 4,040 张（由 GT 形态学生成）
TestDataset/
└── {CHAMELEON,CAMO,COD10K,NC4K}/{Image,GT}/
```

数据集官方来源：

- COD10K：https://github.com/DengPingFan/COD10K
- CAMO：https://sites.google.com/view/ltnghia/research/camo
- NC4K：https://github.com/JingZhang617/COD-Rank-Localize-and-Segment（仓库内附下载链接）
- CHAMELEON：随 [SINet](https://github.com/DengPingFan/SINet) / [MGL](https://github.com/shuowang-ai/MGL)
  等仓库提供的测试集打包下载

## 3. 初始权重（w0）

训练从“预训练骨干 + 随机解码器”开始，torch/jittor 必须用同一份权重：

- ResNet50：`w0_jt.pkl`（由 torch 版 state dict 过滤死参数后转换）；
- PVT V2-B4：见 `tools/README.md`（官方 `pvt_v2_b4.pth` → `w0_pvt_jt.pkl`）。

## 4. 训练

```bash
# ResNet50 版
python Train.py --backbone resnet50 --epoch 11 --lr 1e-4 --batchsize 2 --trainsize 384 \
    --train_root /path/to/TrainDataset --save_path ./snapshot/resnet50/ \
    --load /path/to/w0_jt.pkl

# PVT V2-B4 版
python Train.py --backbone pvt --epoch 11 --lr 1e-4 --batchsize 2 --trainsize 384 \
    --train_root /path/to/TrainDataset --save_path ./snapshot/pvt/ \
    --load /path/to/w0_pvt_jt.pkl
```

- `--epoch 11` = 完整训练 1–10 共 10 个 epoch（脚本 `range(start, epoch)`）；
- 损失：structure loss ×4 + 最终结构损失 + 边缘 Dice + 重建 MSE + 2×UAL（余弦权重）；
- 优化器：Adam(lr=1e-4, per-param clip 0.5)，余弦调度 `CosineAnnealingLR(T_max=20, eta_min=1e-5, last_epoch=0)`；
- **断点续训**：每 500 步自动存 `checkpoint_last.pkl` + `.meta`（模型/Adam/epoch/lr/调度器/RNG），
  中断后把 `--load` 指向 `checkpoint_last.pkl` 即可续跑；
- 实时进度：`tail -f <save_path>/train.log`（tqdm 进度条）或 `screen -r`。

> 学习率对齐说明：PyTorch 在 `optimizer.step()` 之前调用 `scheduler.step()` 会“跳过第一个值”，
> 因此 torch 第 1 个 epoch 的 lr 是 9.9446e-5 而非 1e-4。本仓库用 `last_epoch=0` 让 jittor
> 与 torch 的学习率序列逐位一致（已验证 10 epoch 完全相同）。

## 5. 测试 / 推理

```bash
python Test_single_gpu.py --backbone pvt \
    --pth_path /path/to/checkpoint_last.pkl \
    --test_dataset_path /path/to/TestDataset \
    --datasets CHAMELEON CAMO COD10K NC4K
```

输出：每个数据集一个目录的归一化灰度预测 PNG + 数据集 MAE。

## 6. 与 PyTorch 的对齐记录

训练日志（每 100 步一行）：

- `logs/torch_pvt_10ep/log.log` —— PyTorch PVT V2 10 epoch（完成）；
- `logs/jt_pvt_10ep_oldlr/log.log` —— Jittor PVT V2 10 epoch（旧 lr 相位，作对照）；
- `logs/jt_pvt_10ep_lrfix/log.log` —— Jittor PVT V2 10 epoch（lr 与 torch 同相位，**最终版**；2026-08-07 18:15 启动，2026-08-08 20:07 完成 10 epoch）。

逐 epoch Loss_AVG 对比（PVT V2，10 epoch；jittor 列 = **lrfix 最终版**，lr 与 torch 同相位；末列为 oldlr 对照）：

| Epoch | torch | jittor（lrfix） | 差距 | jittor（oldlr 对照） |
|---|---|---|---|---|
| 1 | 2.2032 | 2.2148 | +0.5% | 2.2134 |
| 2 | 1.9223 | 1.8511 | -3.7% | 1.8536 |
| 3 | 1.7819 | 1.7055 | -4.3% | 1.7243 |
| 4 | 1.6480 | 1.6021 | -2.8% | 1.6381 |
| 5 | 1.6362 | 1.5555 | -4.9% | 1.5905 |
| 6 | 1.5413 | 1.4860 | -3.6% | 1.4875 |
| 7 | 1.4968 | 1.4440 | -3.5% | 1.4462 |
| 8 | 1.4372 | 1.4280 | -0.6% | 1.4479 |
| 9 | 1.4115 | 1.3523 | -4.2% | 1.3602 |
| 10 | 1.3628 | 1.3006 | -4.6% | 1.3313 |

推理评估（论文同口径 M/Fβ/Eφ/Sα 全指标，含与论文 Table 1 对比）见 `results/inference_mae.md`（ResNet50 jt / PVT jt / PVT torch 三版本）。

## 7. 实现细节与关键修复

- `lib/__init__.py`：全局把 `jt.nn.Conv2d` 替换为 cuDNN 隐式 GEMM 实现（`CudnnConv2d`，
  避免 backward 时 im2col 大中间张量），`jt.nn.BatchNorm2d` 替换为中心化方差实现；
- `lib/opt.py`：自实现 LeakFreeAdam，参数更新用 `p.data = 新值` —— 关键修复：
  jittor `Var.update()` 会把新值的 `stop_grad` 标志复制到参数（第一步后模型冻结、
  梯度恒 0），且旧写法每步挂计算图造成显存泄漏（约 11MB/步）；
- `lib/bn.py`：BN 方差用中心化算法（避免 `E[x²]−E[x]²` 灾难性消去）；
- `lib/pvtv2_encoder.py`：PVT V2-B4 完整移植（与官方配置一致）；
- `Train.py`：`--backbone` 支持、断点续训、tqdm 进度条、lr 相位对齐；
- `Test_single_gpu.py`：显式 `jt.flags.use_cuda=1`（缺省会掉到 CPU 崩 cudnn_conv）。

## 8. 许可与致谢

- 本仓库为 [ChunmingHe/RUN](https://github.com/ChunmingHe/RUN)（ICML 2025，MIT License）的
  Jittor 移植版，遵循原仓库 MIT 许可，详见 `LICENSE`。

## 9. 引用（Citation）

如果您使用了本仓库，请考虑引用原论文：

```bibtex
@inproceedings{he2025run,
  title={RUN: Reversible Unfolding Network for Concealed Object Segmentation},
  author={He, Chunming and Zhang, Rihan and Xiao, Fengyang and Fang, Chengyu and Tang, Longxiang and Zhang, Yulun and Kong, Linghe and Fan, Deng-Ping and Li, Kai and Farsiu, Sina},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year={2025}
}
```
