# Interior Tomography Benchmark

对比 OS-SART、OS-SART+TV、BM3D、FBPConvNet 四种 interior tomography 重建方法。

## 文件结构

```
benchmark/
├── config.py                  # 统一配置
├── prepare_data.py            # 旧: DICOM→npy+截断正弦图 (单患者)
├── step0_unzip_organize.sh    # 解压+整理 Mayo 数据集
├── step1_prepare_data.py      # DICOM→截断正弦图 .npz (多患者)
├── train_fbpconvnet.py        # FBPConvNet 训练
├── run_benchmark.py           # 运行 benchmark (OS-SART/TV/BM3D/FBPConvNet)
├── make_figures.py            # 生成对比图+指标
├── make_unified_comparison.py # 统一对比 (含 FORCE)
├── methods/
│   ├── fbpconvnet.py          # FBPConvNet 模型 (Jin et al. 2017)
│   ├── os_sart.py             # OS-SART 迭代重建
│   ├── os_sart_tv.py          # OS-SART + Chambolle-Pock TV
│   └── bm3d_denoise.py        # BM3D 后处理去噪
└── README.md
```

## 快速开始

### 1. 准备 interior tomography 数据 (Step1)

```bash
conda activate pfgm_uncond

# 解压 CT 图像（如需要，Mayo 数据集 E:\Mayo_Grand_Challenge_dataset\Patient_Data\Training_Image_Data）
mkdir -p /mnt/d/L096_ct
unzip -o "/mnt/e/Mayo_Grand_Challenge_dataset/Patient_Data/Training_Image_Data/1mm B30/FD_1mm.zip" \
    "full_1mm/L096/*" -d /mnt/d/L096_ct/

# 从 CT 图像生成截断正弦图 .npz
PYTHONPATH=/root/interior python benchmark/step1_prepare_data.py \
    --dicom_dir /mnt/d/L096_ct/full_1mm/L096 \
    --patients full_1mm \
    --slice_skip 10 \
    --output_dir /mnt/d/L096_processed/interior
```

### 2. 训练 FBPConvNet

```bash
conda activate pfgm_uncond

# 从预处理好的 npz 训练
PYTHONPATH=/root/interior python benchmark/train_fbpconvnet.py \
    --mode npz \
    --npz_dir /mnt/d/L096_processed/interior/full_1mm \
    --out_dir /mnt/d/L096_processed/fbpconvnet \
    --epochs 151

# 小规模快速测试
PYTHONPATH=/root/interior python benchmark/train_fbpconvnet.py \
    --mode npz \
    --npz_dir /mnt/d/L096_processed/interior/full_1mm \
    --out_dir /mnt/d/L096_processed/fbpconvnet \
    --max_slices 50 --epochs 20

# 恢复训练
PYTHONPATH=/root/interior python benchmark/train_fbpconvnet.py \
    --mode npz \
    --npz_dir /mnt/d/L096_processed/interior/full_1mm \
    --out_dir /mnt/d/L096_processed/fbpconvnet \
    --resume
```

### 3. 运行 Benchmark

```bash
PYTHONPATH=. python benchmark/run_benchmark.py \
    --npz_dir /mnt/d/L096_processed/interior \
    --model /mnt/d/L096_processed/checkpoints/best_model.pth \
    --out_dir /mnt/d/L096_processed/results
```

## FBPConvNet 架构

基于 Jin et al., IEEE TIP 2017。

```
输入 (截断 FBP, HU)
  │
  ├── Encoder ──────────────────────────┐
  │   enc1: Conv×3 (1→64)              │
  │   enc2: MaxPool + Conv×2 (64→128)  │  skip
  │   enc3: MaxPool + Conv×2 (128→256) │  connections
  │   enc4: MaxPool + Conv×2 (256→512) │  (concat)
  │                                     │
  ├── Bottleneck ───────────────────────┤
  │   MaxPool + Conv×2 (512→1024)      │
  │   ConvTranspose (1024→512)         │
  │                                     │
  ├── Decoder ──────────────────────────┘
  │   dec4: Concat + Conv×2 + ConvT (1024→256)
  │   dec3: Concat + Conv×2 + ConvT (512→128)
  │   dec2: Concat + Conv×2 + ConvT (256→64)
  │   dec1: Concat + Conv×2 + Conv1×1 (128→1)
  │
  └── 输出 = 输入 + dec1  (残差学习)
```

训练参数（严格匹配论文）：
- SGD, momentum=0.99, weight_decay=1e-8
- LR: 1e-2 → 1e-3 (logspace over 20 epochs, then constant)
- Batch size: 1
- Gradient clipping: 0.01
- Weight init: N(0, 0.01)
- Data augmentation: random H/V flips
- Loss: MSE

## 参考

- Jin et al., "Deep Convolutional Neural Network for Inverse Problems in Imaging", IEEE TIP 2017
- https://github.com/jonzhaocn/fbpconvnet_pytorch
- Han & Ye, "Accurate Reconstruction of CT from Truncated Projection Data Using CNNs", IEEE TMI 2018
