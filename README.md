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
  <a href="https://huggingface.co/Peteroos/FORCE-Interior"><img alt="Hugging Face weights" src="https://img.shields.io/badge/Hugging%20Face-Weights-ffce45?logo=huggingface"></a>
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
  <a href="#overview">Overview</a> ·
  <a href="#method">Method</a> ·
  <a href="#results">Results</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#weights">Weights</a> ·
  <a href="#data">Data</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#citation">Citation</a>
</p>

---

## 🔥 News

**December 19, 2026** · 🚀 Code and the [PFGM++ prior](#weights) are released.

**August 19, 2026** · 📄 [arXiv v2](https://arxiv.org/abs/2607.14320v2) is online.

**July 15, 2026** · 📄 The [paper](https://arxiv.org/abs/2607.14320) is on arXiv.

## Overview

An interior scan measures only the rays through a region of interest (ROI). These rays also cross tissue outside the ROI, so the data do not determine the image, and a reconstruction that updates only the ROI absorbs the outside attenuation into it. **FORCE-Interior** reconstructs the full grid first and then refines it with a frozen PFGM++ CT prior, re-imposing the measured rays at every sampling step. Nothing is retrained for interior CT.

| Reference, ROI in green | ROI-restricted warm start | FORCE-Interior, full-FOV warm start |
|:---:|:---:|:---:|
| ![Full reference slice with the 128 px ROI drawn as a green circle](assets/overview-reference.webp) | ![Reconstruction from an ROI-restricted warm start: bright rim and washed-out soft tissue](assets/overview-roi-restricted.webp) | ![FORCE-Interior reconstruction from a full-FOV warm start](assets/overview-full-fov.webp) |

Simulated scan, r = 128 px; only the warm start differs. Over 20 slices, ROI PSNR rises from 20.51 to **32.92** dB.

## Method

![FORCE-Interior pipeline: the truncated sinogram gives a full-FOV OS-SART warm start, which is perturbed and refined by a frozen PFGM++ prior with data-consistency conditioning at each of 50 sampling steps](assets/method.png)

1. **Full-grid warm start.** OS-SART (30 iterations, 16 subsets) reconstructs all 512 × 512 pixels from the truncated sinogram.
2. **Mid-way start.** The warm start is perturbed to `t_start = 0.6`, and the probability-flow ODE runs backward for 50 Heun steps.
3. **Data consistency at every step.** Three OS-SART iterations against the truncated sinogram and a TV proximal step (λ = 0.003) give the estimate used by the Heun predictor.

## Results

On real scanner data at normal dose, FORCE-Interior has the best PSNR, SSIM and LPIPS at all three ROI radii.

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

50 slices from five patients (TCIA LDCT-and-Projection-data), scored inside the ROI against the vendor full-dose reconstruction. ROI-CT-CNN was trained only for r = 128. SSIM, low dose and paired tests are in Table I of the [paper](https://arxiv.org/pdf/2607.14320). On simulated data, DDS is best at r = 160.

<p align="center">
  <img src="assets/results-eccentric.webp" width="860" alt="Eccentric-ROI reconstructions on low-dose real scanner data for ROI radii 96, 128 and 160 px: NDCT, NDCT inside the ROI, OS-SART, SART-TV, DDS and FORCE-Interior, with zoomed insets"><br>
  <sub>Low-dose real scanner data, eccentric ROIs, r = 96 / 128 / 160 px from top.</sub>
</p>

## Code

This repository holds the data pipeline, the dataloader of the prior and the inference script. Training and baselines are not included.

### Installation

A CUDA GPU with 8 GB is enough; one slice takes 30–45 s. TIGRE has no prebuilt wheel and is built from source.

```bash
conda env create -f environment.yml && conda activate force-interior
git clone https://github.com/CERN/TIGRE.git
(cd TIGRE/Python && pip install .)
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH   # before every run
```

<details>
<summary><code>import tigre</code> cannot find <code>libcudart.so.12</code></summary>

The symlink in the environment points to a missing version. Relink it once:

```bash
cd $CONDA_PREFIX/lib && ls libcudart.so*          # e.g. libcudart.so.12.1.105
ln -sf libcudart.so.12.1.105 libcudart.so.12
```

</details>

### Weights

The [PFGM++ prior](https://huggingface.co/Peteroos/FORCE-Interior) (2.3 GB, CC BY-NC 4.0) was trained on full-dose CT of 8 Mayo patients, excluding the test patients L333 and L506. This command places it where `config.py` expects it:

```bash
pip install -U huggingface_hub
hf download Peteroos/FORCE-Interior checkpoints/model_028.pth --local-dir .
```

### Data

The test patients L333 and L506 come from the 2016 NIH-AAPM-Mayo Low-Dose CT Grand Challenge, which requires a data use agreement. Convert the DICOM files to HU arrays, then simulate the interior scan (truncated sinogram and full-FOV warm start, one `.npz` per slice):

```bash
python convert_dicom_to_npy.py --input_dir <Mayo DICOM root> --output_dir data/mayo_npy
python prepare_interior_data.py --src data/mayo_npy --dst data/interior_r128_1e6 --patients L333,L506
```

The defaults are r = 128 px and I0 = 1e6; `--radius 96` / `160` gives the other radii in the paper, and `--I0 0` gives noiseless data. The scan geometry (720 parallel-beam views, 736 detector bins) is set in [`config.py`](config.py).

[`dataset/mayo.py`](dataset/mayo.py) is the dataloader the prior was trained with. It maps HU [-1024, 3071] to [-1, 1], the same mapping inference uses.

```python
from dataset.mayo import MayoDataset, augment_defaults
train_set = MayoDataset("data/mayo_npy", split="train", **augment_defaults())
```

### Inference

```bash
python test_interior_force.py --data_dir data/interior_r128_1e6 --result_dir results/force_interior
```

Each slice gives a PNG of the ROI (HU [-160, 250]) and an `.npz` with float32 HU arrays `recon`, `ndct`, `x_init` and `roi`. `bash test_interior.sh data/mayo_npy` runs simulation and inference in one go.

The defaults in [`config.py`](config.py) are the paper's settings listed under [Method](#method); override them with `--steps`, `--t_start`, `--condition_iter`, `--condition_group` or `--lambda_tv`. In the paper, quality improved as `t_start` rose from 0.2 to 0.6 and dropped sharply at 0.8.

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

FORCE-Interior builds on [PFGM++](https://github.com/Newbeeer/pfgmpp), the FORCE CT foundation model (Xia, Niu and Wang, *IEEE TMI*, 2026), the [ASTRA Toolbox](https://github.com/astra-toolbox/astra-toolbox) and [TIGRE](https://github.com/CERN/TIGRE).

## ⭐ Star History

[![Star History Chart](https://api.star-history.com/chart?repos=Peteroos/PFGM_Interior_Tomography&type=date&legend=top-left)](https://www.star-history.com/?repos=Peteroos%2FPFGM_Interior_Tomography&type=date&legend=top-left)
