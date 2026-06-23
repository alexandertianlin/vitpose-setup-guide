# ViTPose 完整安装指南

> 适用于 Ubuntu 22.04 / 20.04 + NVIDIA GPU（CUDA 12.1）
> 最后更新：2026-06-23

本指南基于官方 [ViTAE-Transformer/ViTPose](https://github.com/ViTAE-Transformer/ViTPose) 仓库，已在 GPU2 服务器上验证通过。

---

## 目录

1. [环境要求](#1-环境要求)
2. [安装方法 A：标准安装（推荐）](#2-安装方法-a标准安装推荐)
3. [安装方法 B：纯 Conda 环境](#3-安装方法-b纯-conda-环境)
4. [下载预训练权重](#4-下载预训练权重)
5. [验证安装](#5-验证安装)
6. [常见问题](#6-常见问题)
7. [与 HAMER 集成](#7-与-hamer-集成)

---

## 1. 环境要求

| 组件 | 已验证版本 |
|------|-----------|
| Ubuntu | 22.04 / 20.04 |
| Python | 3.10 |
| CUDA | 12.1 |
| PyTorch | 2.1.0 |
| torchvision | 0.16.0 |
| mmcv | 2.1.0 |
| mmpose | 1.x |

### 检查 GPU 和 CUDA

```bash
nvidia-smi
# 确认 CUDA Version >= 12.1
python3 -c "import torch; print(torch.cuda.is_available())"
```

---

## 2. 安装方法 A：标准安装（推荐）

一键安装脚本：

```bash
#!/bin/bash
set -e

echo "[1/5] 创建虚拟环境..."
python3.10 -m venv vitpose_venv
source vitpose_venv/bin/activate
pip install --upgrade pip -q

echo "[2/5] 安装 PyTorch 2.1.0 CUDA 12.1..."
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121 -q

echo "[3/5] 安装 mmcv 2.1.0（预编译 wheel）..."
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html -q 2>&1 || {
    echo "预编译 wheel 失败，尝试 mim 安装..."
    pip install openmim -q
    mim install mmcv==2.1.0
}

echo "[4/5] 安装 mmpose + mmdet + 其他依赖..."
pip install mmpose mmdet "numpy<2" xtcocotools opencv-python onnx onnxruntime-gpu -q

echo "[5/5] 克隆 ViTPose 仓库..."
git clone https://github.com/ViTAE-Transformer/ViTPose.git ~/ViTPose || echo "仓库已存在，跳过克隆"

echo "=== 安装完成 ==="
python -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python -c "import mmcv; print('mmcv:', mmcv.__version__)"
python -c "import mmpose; print('mmpose:', mmpose.__version__)"
```

---

## 3. 安装方法 B：纯 Conda 环境

```bash
conda create -n vitpose python=3.10 -y
conda activate vitpose
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install mmpose mmdet "numpy<2" xtcocotools opencv-python onnx onnxruntime-gpu
git clone https://github.com/ViTAE-Transformer/ViTPose.git ~/ViTPose
```

> 关于 mmcv 版本选择：mmcv 必须和 torch/CUDA 版本严格匹配。
> 预编译 wheel 列表格式：https://download.openmmlab.com/mmcv/dist/{cuda_version}/{torch_version}/index.html
> 例如 CUDA 12.1 + torch 2.1.0 → cu121/torch2.1

---

## 4. 下载预训练权重

官方权重托管在 OneDrive，需要手动下载。

### 人体关键点（COCO 17 点，经典解码器）

| 模型 | 下载链接 |
|------|---------|
| ViTPose-S | https://1drv.ms/u/s!AimBgYV7JjTlgccifT1XlGRatxg3vw?e=9wz7BY |
| ViTPose-B | https://1drv.ms/u/s!AimBgYV7JjTlgSMjp1_NrV3VRSmK?e=Q1uZKs |
| ViTPose-L | https://1drv.ms/u/s!AimBgYV7JjTlgSd9k_kuktPtiP4F?e=K7DGYT |
| ViTPose-H | https://1drv.ms/u/s!AimBgYV7JjTlgShLMI-kkmvNfF_h?e=dEhGHe |

### 简单解码器

| 模型 | 下载链接 |
|------|---------|
| ViTPose-B | https://1drv.ms/u/s!AimBgYV7JjTlgSRPKrD5PmDRiv0R?e=jifvOe |
| ViTPose-L | https://1drv.ms/u/s!AimBgYV7JjTlgSVS6DP2LmKwZ3sm?e=MmCvDT |
| ViTPose-H | https://1drv.ms/u/s!AimBgYV7JjTlgSbHyN2mjh2n2LyG?e=y0FgMK |

### 多任务训练（更高精度）

| 模型 | 下载链接 |
|------|---------|
| ViTPose-B (COCO+AIC+MPII) | https://1drv.ms/u/s!AimBgYV7JjTlgcccwaTZ8xCFFM3Sjg?e=chmiK5 |
| ViTPose-L (COCO+AIC+MPII) | https://1drv.ms/u/s!AimBgYV7JjTlgccdOLQqSo6E87GfMw?e=TEurgW |
| ViTPose-H (COCO+AIC+MPII) | https://1drv.ms/u/s!AimBgYV7JjTlgccmHofkmfJDQDukVw?e=gRK224 |
| ViTPose++-S | https://1drv.ms/u/s!AimBgYV7JjTlgccrwORr61gT9E4n8g?e=kz9sz5 |

### 下载方法

```bash
mkdir -p ~/ViTPose/checkpoints
cd ~/ViTPose/checkpoints
# 在浏览器中打开 OneDrive 链接 → 下载 → scp 到服务器
# 或使用 curl（OneDrive 链接可能重定向）
curl -L -o vitpose-b.pth "https://1drv.ms/u/s!AimBgYV7JjTlgSMjp1_NrV3VRSmK?e=Q1uZKs"
```

---

## 5. 验证安装

```bash
source vitpose_venv/bin/activate

python -c "
import torch
import mmcv
import mmpose
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'MMCV: {mmcv.__version__}')
print(f'MMPose: {mmpose.__version__}')
"
```

---

## 6. 常见问题

### Q: No module named 'mmcv._ext'
```bash
pip uninstall mmcv -y
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
```

### Q: numpy.core.multiarray failed to import
```bash
pip install "numpy<2"
```

### Q: CUDA error / no kernel image
```bash
nvidia-smi
python -c "import torch; print(torch.version.cuda)"
```

---

## 7. 与 HAMER 集成

```bash
git clone https://github.com/geopavlakos/hamer.git ~/hamer
cd ~/hamer
pip install -r requirements.txt
# HAMER 会自动下载 ViTPose ONNX 权重
```

### ViTPose .pth → ONNX 转换

```bash
cd ~/ViTPose
python tools/deployment/pytorch2onnx.py     configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192.py     checkpoints/vitpose-b.pth     --output-file vitpose.onnx     --shape 256 192
```

---

## 8. 可用配置文件

| 任务 | 数据集 | 配置路径 |
|------|--------|---------|
| 人体 17 点 | COCO | configs/body/2d_kpt_sview_rgb_img/topdown_heatmap/coco/ViTPose_base_coco_256x192.py |
| 人手 21 点 | InterHand2D | configs/hand/2d_kpt_sview_rgb_img/topdown_heatmap/interhand2d/ViTPose_base_interhand2d_256x192.py |
| 全身 133 点 | COCO-WholeBody | configs/wholebody/2d_kpt_sview_rgb_img/topdown_heatmap/coco-wholebody/ViTPose_base_wholebody_256x192.py |

模型规格：S / B / L / H

---

## 参考链接

- ViTPose: https://github.com/ViTAE-Transformer/ViTPose
- MMCV 安装: https://mmcv.readthedocs.io/en/latest/get_started/installation.html
- HAMER: https://github.com/geopavlakos/hamer
