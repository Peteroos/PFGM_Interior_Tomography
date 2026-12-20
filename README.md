<p align="center">
  <a href="https://arxiv.org/abs/2607.14320">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
      <img src="assets/banner-light.png" width="560" alt="FORCE-Interior. An abdominal CT slice in which only a central disk, the region of interest, is reconstructed at full contrast; the rest of the body is a faint outline.">
    </picture>
  </a>
</p>
<p align="center"><strong>Measurement-Consistent Adaptation of a Poisson-Flow Generative Prior for Interior CT</strong></p>

<p align="center">
  <a href="https://peteroos.github.io/" target="_blank" rel="noopener noreferrer">Kang&nbsp;Chen</a><sup>1</sup>&nbsp;
  Wenjun&nbsp;Xia<sup>2,†</sup>&nbsp;
  Jianxu&nbsp;Wang<sup>2</sup>&nbsp;
  Mahmud&nbsp;Wasif&nbsp;Nafee<sup>2</sup>&nbsp;
  <a href="https://wang-axis.github.io/" target="_blank" rel="noopener noreferrer">Ge&nbsp;Wang</a><sup>2,†</sup><br>
  <sup>1</sup>Department of Electrical, Computer, and Systems Engineering, Rensselaer Polytechnic Institute<br>
  <sup>2</sup>Department of Biomedical Engineering, Rensselaer Polytechnic Institute<br>
  <sub>† Co-corresponding authors</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.14320"><img alt="arXiv 2607.14320" src="https://img.shields.io/badge/arXiv-2607.14320-b31b1b?logo=arxiv&logoColor=white"></a>
  <a href="https://arxiv.org/pdf/2607.14320"><img alt="Paper PDF" src="https://img.shields.io/badge/Paper-PDF-1f2328"></a>
  <a href="#weights"><img alt="Prior weights available on request" src="https://img.shields.io/badge/Prior%20weights-on%20request-1f883d"></a>
  <a href="#installation"><img alt="PyTorch 2.5.1" src="https://img.shields.io/badge/PyTorch-2.5.1-ee4c2c?logo=pytorch&logoColor=white"></a>
</p>

<p align="center">
  <a href="#results"><img src="assets/gallery/real-ld-ecc-r096.png" width="96" alt="Real low-dose scan, eccentric ROI, radius 96 px"></a>
  <a href="#results"><img src="assets/gallery/real-ld-ecc-r128.png" width="96" alt="Real low-dose scan, eccentric ROI, radius 128 px"></a>
  <a href="#results"><img src="assets/gallery/real-ld-ecc-r160.png" width="96" alt="Real low-dose scan, eccentric ROI, radius 160 px"></a>
  <a href="#results"><img src="assets/gallery/real-ld-r128-a.png" width="96" alt="Real low-dose scan, centred ROI, radius 128 px, first slice"></a>
  <a href="#results"><img src="assets/gallery/real-ld-r128-b.png" width="96" alt="Real low-dose scan, centred ROI, radius 128 px, second slice"></a>
  <a href="#results"><img src="assets/gallery/real-ld-r128-c.png" width="96" alt="Real low-dose scan, centred ROI, radius 128 px, third slice"></a>
  <a href="#overview"><img src="assets/gallery/synthetic-r128-a.png" width="96" alt="Simulated interior scan, radius 128 px, first slice"></a>
  <a href="#overview"><img src="assets/gallery/synthetic-r128-c.png" width="96" alt="Simulated interior scan, radius 128 px, second slice"></a><br>
  <sub>FORCE-Interior reconstructions of the ROI alone: real low-dose scans with eccentric and centred ROIs, then simulated scans.</sub>
</p>

<p align="center">
  <strong>Contents</strong><br>
  <a href="#overview">Overview</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#citation">Citation</a> ·
  <a href="#code">Code</a><br>
  <a href="#installation"><strong>Installation</strong></a> ·
  <a href="#weights">Weights</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#data">Data</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#hyperparameters">Hyperparameters</a> ·
  <a href="#geometry">Geometry</a>
</p>

---

## 🔥 News

**December 19, 2026** · 🚀 **Code release.** The data pipeline and the [inference script](#inference) with the paper's [hyperparameters](#hyperparameters) are public. The [PFGM++ prior](#weights) is available from the authors on request.

**August 19, 2026** · 📄 The revised paper ([arXiv v2](https://arxiv.org/abs/2607.14320v2)) is online.

**July 15, 2026** · 📄 We posted the [paper on arXiv](https://arxiv.org/abs/2607.14320).

## Overview

An interior scan measures only the X-rays that pass through a region of interest (ROI). Those rays also cross tissue outside the ROI, so the measurements alone do not determine the image. If the reconstruction updates only the ROI, the attenuation of the surrounding tissue is pushed into it, and the ROI comes out bright and washed out, with cupping. **FORCE-Interior** first reconstructs the full image grid. A frozen PFGM++ CT prior then refines the image, and every sampling step re-imposes the measured rays. Nothing is retrained for interior CT.

| Reference, ROI in green | ROI-restricted warm start | FORCE-Interior, full-FOV warm start |
|:---:|:---:|:---:|
| ![Full reference slice with the 128 px ROI drawn as a green circle](assets/overview-reference.webp) | ![Reconstruction from an ROI-restricted warm start: bright rim and washed-out soft tissue](assets/overview-roi-restricted.webp) | ![FORCE-Interior reconstruction from a full-FOV warm start](assets/overview-full-fov.webp) |

Simulated interior scan with Poisson noise, ROI radius 128 px, window [-160, 240] HU. Both reconstructions use the same prior and sampler; only the warm start differs. On 20 slices, the full-FOV warm start raises ROI PSNR from 20.51 to **32.92** dB.

## Method

![FORCE-Interior pipeline: the truncated sinogram gives a full-FOV OS-SART warm start, which is perturbed and refined by a frozen PFGM++ prior with data-consistency conditioning at each of 50 sampling steps](assets/method.png)

1. **Warm-start on the full grid.** OS-SART reconstructs all 512 × 512 pixels from the truncated sinogram (TIGRE, 30 iterations, 16 ordered subsets). The measured attenuation is spread over the body instead of being forced into the ROI.
2. **Start sampling mid-way.** The warm start receives the PFGM++ perturbation at `t_start = 0.6`. The EDM probability-flow ODE then runs backward with 50 Heun steps.
3. **Re-impose the measured rays at every step.** Three OS-SART iterations against the ROI-truncated sinogram (16 ordered subsets), followed by a Chambolle TV proximal step (λ = 0.003), give the estimate used by the Heun predictor.

The prior was trained once, unconditionally, on full-dose CT images. It stays frozen, and it is never trained on interior measurements.

## Results

On real scanner projections at normal dose, FORCE-Interior has the best PSNR, SSIM and LPIPS at all three ROI radii. The perceptual gain is largest under the most severe truncation: at r = 96 px, LPIPS drops from 0.239 (SART-TV, the best baseline) to **0.189**.

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Real scanner, normal dose</th>
      <th colspan="3">PSNR ↑</th>
      <th colspan="3">LPIPS ↓</th>
    </tr>
    <tr>
      <th>r = 96</th><th>r = 128</th><th>r = 160</th>
      <th>r = 96</th><th>r = 128</th><th>r = 160</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>OS-SART</td><td align="right">22.84</td><td align="right">28.74</td><td align="right">34.60</td><td align="right">0.278</td><td align="right">0.247</td><td align="right">0.181</td></tr>
    <tr><td>SART-TV</td><td align="right">22.93</td><td align="right">28.79</td><td align="right">34.90</td><td align="right">0.239</td><td align="right">0.212</td><td align="right">0.140</td></tr>
    <tr><td>ROI-CT-CNN</td><td align="right">–</td><td align="right">28.12</td><td align="right">–</td><td align="right">–</td><td align="right">0.358</td><td align="right">–</td></tr>
    <tr><td>DDS</td><td align="right">28.24</td><td align="right">30.69</td><td align="right">34.46</td><td align="right">0.301</td><td align="right">0.273</td><td align="right">0.225</td></tr>
    <tr><td><strong>FORCE-Interior</strong></td><td align="right"><strong>28.89</strong></td><td align="right"><strong>31.84</strong></td><td align="right"><strong>35.58</strong></td><td align="right"><strong>0.189</strong></td><td align="right"><strong>0.172</strong></td><td align="right"><strong>0.127</strong></td></tr>
  </tbody>
</table>

Means over 50 slices from five patients of the TCIA LDCT-and-Projection-data collection. Metrics are computed inside the ROI in the [0, 2000] HU window, against the vendor full-dose reconstruction. ROI-CT-CNN exists only at the radius it was trained for. [Table I of the paper](https://arxiv.org/pdf/2607.14320) adds SSIM, the low-dose setting, standard deviations and paired tests. On the simulated Mayo benchmark, which has a true ground truth, FORCE-Interior is best at r = 96 and 128 px, and DDS is best at r = 160 px.

<p align="center">
  <img src="assets/results-eccentric.webp" width="860" alt="Eccentric-ROI reconstructions on low-dose real scanner data for ROI radii 96, 128 and 160 px: NDCT, NDCT inside the ROI, OS-SART, SART-TV, DDS and FORCE-Interior, with zoomed insets"><br>
  <sub>Low-dose real scanner data with eccentric ROIs. Rows from top: r = 96, 128, 160 px. Window [-160, 240] HU.</sub>
</p>

## Code

This repository contains the data pipeline (DICOM conversion, interior-scan simulation, the dataloader of the prior) and the inference script with the hyperparameters reported in the paper. Training, baselines, metric computation and statistics are not part of this release.

| Script | What it does |
|---|---|
| [`convert_dicom_to_npy.py`](convert_dicom_to_npy.py) | Mayo DICOM (`.IMA` / `.dcm`) to HU `.npy`, one folder per patient |
| [`prepare_interior_data.py`](prepare_interior_data.py) | HU slices to an ROI-truncated sinogram and a full-FOV OS-SART warm start |
| [`test_interior_force.py`](test_interior_force.py) | FORCE-Interior inference |
| [`test_interior.sh`](test_interior.sh) | Both steps, end to end |
| [`dataset/mayo.py`](dataset/mayo.py) | `MayoDataset`, the dataloader the PFGM++ prior was trained with |
| [`config.py`](config.py) | Geometry, checkpoint path and the paper's hyperparameters, in one place |

<details>
<summary>Repository layout</summary>

```
PFGM_Interior_Tomography/
├── config.py                 # geometry, checkpoint path, paper hyperparameters (single source)
├── convert_dicom_to_npy.py   # Mayo DICOM (.IMA/.dcm) -> HU .npy, one folder per patient
├── prepare_interior_data.py  # HU slices -> truncated sinogram + full-FOV OS-SART warm start
├── dataset/
│   ├── mayo.py               # MayoDataset: the dataloader the PFGM++ prior was trained with
│   └── augment.py            # geometric augmentation used by MayoDataset
├── test_interior_force.py    # FORCE-Interior inference
├── test_interior.sh          # end to end: prepare_interior_data.py -> test_interior_force.py
├── environment.yml
├── assets/                   # images of this README
├── diffusion/                # EDM / PFGM++ sampler (EDMSampler.sample2 = FORCE-Interior sampling)
├── model/                    # U-Net of the prior
└── utils/
    ├── interior_ct.py        # ASTRA truncated parallel-beam forward / back projection
    ├── imio.py               # PNG rendering (HU window [-160, 250])
    └── pfgm_util.py, script_util.py, dist_util.py, logger.py
```

Created locally and not tracked by git: `checkpoints/`, `data/`, `examples/`, `results/`.

</details>

## Installation

A CUDA GPU with 8 GB of free memory is enough. One 512 × 512 slice takes about 30–45 s.

```bash
conda env create -f environment.yml
conda activate force-interior
```

TIGRE computes the full-FOV OS-SART warm start and has no prebuilt wheel. Build it in the environment:

```bash
git clone https://github.com/CERN/TIGRE.git
cd TIGRE/Python && pip install .
```

The `libcudart.so` symlink in the conda environment often points to a version that does not exist, and `import tigre` then fails to find `libcudart.so.12`. Fix the link once:

```bash
cd $CONDA_PREFIX/lib
ls libcudart.so*                       # actual version, e.g. libcudart.so.12.1.105
ln -sf libcudart.so.12.1.105 libcudart.so.12
```

Export the library path before every run, then check the installation:

```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
python -c "import torch, astra, tigre; print(torch.cuda.is_available())"
```

## Weights

The repository contains code only. The prior is larger than GitHub's file-size limit and is available from the authors on request. Place it at the path set in [`config.py`](config.py), or pass another location with `--weight`.

| File | Size | Content |
|---|---|---|
| `checkpoints/model_028.pth` | 2.3 GB | PFGM++ prior trained on Mayo full-dose CT (8 patients, 1,923 slices). Sampling uses the EMA weights stored in the file. |

## Quick start

The paper's held-out test patients are **L333** and **L506** of the 2016 NIH-AAPM-Mayo Low-Dose CT Grand Challenge. The data are covered by the AAPM/Mayo data use agreement and are not distributed here. Request access, then convert the DICOM files as in [Data](#data) so that you have, for example,

```
examples/ground_truth/L333/L333_FD_3_1.CT.0001.0046.*.npy
examples/ground_truth/L333/L333_FD_3_1.CT.0001.0065.*.npy
examples/ground_truth/L333/L333_FD_3_1.CT.0001.0080.*.npy
```

Slices 46, 65 and 80 of L333 are the ones in the paper's qualitative figures. Simulate the interior scan (ROI radius 128 px, I0 = 1e6) and reconstruct every slice:

```bash
bash test_interior.sh examples/ground_truth data/example_r128_1e6 results/force_interior
```

```
data/example_r128_1e6/                         simulated interior data (+ ground-truth PNGs)
results/force_interior/<patient>_<slice>.png   reconstruction, HU [-160, 250], cropped to the ROI
results/force_interior/<patient>_<slice>.npz   float32 HU: recon / ndct / x_init / roi
```

The full form is `bash test_interior.sh <gt_dir> [data_dir] [result_dir] [radius] [I0]`. `PATIENTS=L333,L506` restricts the patient folders, and `NUM_SLICES=N` runs only the first N slices.

## Data

### DICOM to HU arrays

```bash
python convert_dicom_to_npy.py --input_dir <Mayo DICOM root> --output_dir data/mayo_npy
```

This writes `data/mayo_npy/<patient>/<slice>.npy` (float32, 512 × 512, HU).

### Simulate the interior scan

```bash
# paper setting: ROI radius 128 px, I0 = 1e6 photons per detector bin
python prepare_interior_data.py --src data/mayo_npy --dst data/interior_r128_1e6 --patients L333,L506

# other ROI radii used in the paper
python prepare_interior_data.py --src data/mayo_npy --dst data/interior_r096_1e6 --radius 96  --patients L333,L506
python prepare_interior_data.py --src data/mayo_npy --dst data/interior_r160_1e6 --radius 160 --patients L333,L506

# noiseless
python prepare_interior_data.py --src data/mayo_npy --dst data/interior_r128 --I0 0
```

Each slice becomes one `.npz`:

| Key | Content |
|---|---|
| `ndct` | Ground truth, HU |
| `sino_trunc` | ROI-truncated sinogram `(720, 2R)`, used by the per-step data consistency |
| `roi_mask` | ROI disk (radius R) |
| `x_init_hu` | **Full-FOV** OS-SART reconstruction (TIGRE, 30 iterations, 16 ordered subsets) in HU: the warm start |
| `x_init_pix` | The same image in the prior's [-1, 1] domain |

The acquisition is recorded in `geometry.json` next to the patient folders, and `test_interior_force.py` reads it from there, so a different ROI radius needs no code change. With `I0 > 0`, the warm-start sinogram (TIGRE) and the data-consistency sinogram (ASTRA) receive independent Poisson draws.

### Dataloader of the prior

`dataset/mayo.py` (`MayoDataset`) is the loader the PFGM++ prior was trained with. It reads `.npy`, `.npz` (key `ndct`) or DICOM (`.IMA` / `.dcm`) files recursively under a root folder and maps **HU [-1024, 3071] linearly to [-1, 1]** (clamped). Inference uses the same mapping (`PRIOR_HU_MIN` / `PRIOR_HU_MAX` in `config.py`). A different mapping does not match the checkpoint.

```python
from dataset.mayo import MayoDataset, augment_defaults
train_set = MayoDataset("data/mayo_npy", split="train", **augment_defaults())  # returns (image, {})
test_set  = MayoDataset("data/mayo_npy", split="test")                         # returns (image, file name)
```

`python -m dataset.mayo <folder>` prints the shape and value range of the first slices.

## Inference

```bash
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
python test_interior_force.py --data_dir data/interior_r128_1e6 --result_dir results/force_interior
```

For each slice, `results/force_interior/` receives

- **`<patient>_<slice>.png`**: the reconstruction, HU [-160, 250], cropped to the ROI disk, with no axes or borders;
- `<patient>_<slice>.npz`: float32 HU arrays `recon`, `ndct`, `x_init` (warm start) and `roi`.

`--save_png False` writes only the `.npz`. `--view full` renders the whole 512 × 512 field of view. `--num_slices N` runs the first N slices. `--seed` sets the noise of the warm-start perturbation (default 0).

## Hyperparameters

The defaults in [`config.py`](config.py) are the paper's configuration.

| Setting | Value | Flag |
|---|---|---|
| ODE solver and steps | Heun, 50 steps (99 network evaluations) | `--solver`, `--steps` |
| Start point on the EDM schedule | `t_start = 0.6` | `--t_start` |
| Data consistency per step | 3 OS-SART iterations, 16 ordered subsets, relaxation ω = 1 | `--condition_iter`, `--condition_group` |
| TV proximal step | Chambolle, λ = 0.003, 5 inner iterations | `--lambda_tv`, `--tv_iter`; `--tv_denoise None` disables it |
| PFGM++ augmented dimension | D = 2048 | `--D` |
| Prior architecture | U-Net, channel multipliers 1, 2, 4, 8, 16, three residual blocks per resolution | `--channel_mult`, `--num_res_blocks` |
| HU ↔ prior domain | [-1024, 3071] HU ↔ [-1, 1] | `config.py` |
| Warm start | Full-FOV OS-SART, TIGRE, 30 iterations, block size 45 (16 subsets) | `config.py` |

In the paper, a smaller `t_start` kept more of the OS-SART image and a larger one gave the prior more weight. Quality improved from 0.2 to 0.6 and dropped sharply at 0.8. λ = 0.003 was used for every ROI radius and dose.

## Geometry

| Item | Value |
|---|---|
| Image | 512 × 512 |
| Projections | Parallel beam, 720 views uniformly over [0, π) |
| Full-FOV detector | 736 bins, unit spacing |
| Measured | Central `2R` bins (R = ROI radius; default 128, so 256 bins; paper: R = 96, 128, 160) |
| Water attenuation | 0.0192 mm⁻¹ |
| Dose | I0 = 1e6 photons per detector bin (main setting) |

Change any of these in [`config.py`](config.py).

## Dependencies and data

FORCE-Interior adapts a prior built with [PFGM++](https://github.com/Newbeeer/pfgmpp) and follows the sampler of the FORCE CT foundation model (Xia, Niu and Wang, *IEEE Transactions on Medical Imaging*, 2026). Projections use the [ASTRA Toolbox](https://github.com/astra-toolbox/astra-toolbox) and [TIGRE](https://github.com/CERN/TIGRE). The prior was trained on the 2016 NIH-AAPM-Mayo Low-Dose CT Grand Challenge data, and the real-scanner results use the TCIA LDCT-and-Projection-data collection. Both datasets remain subject to their own terms. The images in this README are taken from the paper's figures.

## Citation

```bibtex
@article{chen2026forceinterior,
  title   = {{FORCE-Interior}: Measurement-Consistent Adaptation of a Poisson-Flow
             Generative Prior for Interior {CT}},
  author  = {Kang Chen and Wenjun Xia and Jianxu Wang and Mahmud Wasif Nafee and Ge Wang},
  journal = {arXiv preprint arXiv:2607.14320},
  year    = {2026},
  url     = {https://arxiv.org/abs/2607.14320}
}
```

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/chart?repos=Peteroos/PFGM_Interior_Tomography&type=date&legend=top-left)](https://www.star-history.com/?repos=Peteroos%2FPFGM_Interior_Tomography&type=date&legend=top-left)
