# 初始权重（w0）准备

RUN 的训练从“预训练骨干 + 随机初始化解码器”的 w0 开始，PyTorch 版与 Jittor 版必须使用同一份权重以保证对齐可比。

## ResNet50 版

1. 在 RUN-main（torch）中构建 `Network(channels=192)`，骨干加载 torchvision ResNet50 预训练；
2. 导出 state dict，**过滤** `frequency_process`（torch forward 中为注释掉的死参数）与 `num_batches_tracked`；
3. 存为 npz，再用 jittor `jt.save` 转成 `w0_jt.pkl`。

历史实现参考旧仓库中的 `gen_w.py` 流程；本仓库训练默认使用已转换好的
`w0_jt.pkl`（ResNet）与 `w0_pvt_jt.pkl`（PVT）。

## PVT V2-B4 版

```bash
# 1. 下载官方 PVT V2-B4 预训练（约 250MB）
#    https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b4.pth

# 2. torch 环境（RUN-main）：构建 w0_pvt_torch.pth + w0_pvt.npz
python tools/build_w0_pvt.py --pvt_ckpt /path/to/pvt_v2_b4.pth --out_dir ./weights

# 3. jittor 环境：转成 jittor pkl
python tools/make_w0_pvt_jt.py --npz ./weights/w0_pvt.npz --out ./weights/w0_pvt_jt.pkl
```

验证：`Test_single_gpu.py --backbone pvt --pth_path ./weights/w0_pvt_jt.pkl` 能正常加载并前向。
