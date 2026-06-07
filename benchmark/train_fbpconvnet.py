#!/usr/bin/env python3
"""
FBPConvNet Training on Mayo CT Data

Trains FBPConvNet (Jin et al. 2017) to map truncated-FBP → ground-truth NDCT
for interior tomography.

Supports two data modes:
  --mode dicom    Read DICOM directly, simulate sinograms on-the-fly (default)
  --mode npz      Read pre-processed .npz files (from step1_prepare_data.py)

Usage:
    # Train on D:\L096 (default):
    PYTHONPATH=/root/interior python benchmark/train_fbpconvnet.py

    # Quick test (fewer slices):
    PYTHONPATH=/root/interior python benchmark/train_fbpconvnet.py --max_slices 500 --epochs 50

    # Resume:
    PYTHONPATH=/root/interior python benchmark/train_fbpconvnet.py --resume

    # Use pre-processed npz:
    PYTHONPATH=/root/interior python benchmark/train_fbpconvnet.py --mode npz \
        --npz_dir /mnt/d/L096_processed/interior
"""
import argparse, glob, os, sys, time, math
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.interior_ct import InteriorRadon2D, make_roi_mask
from diffusion.edm import pix2atten
from benchmark.methods.fbpconvnet import FBPConvNet

# =====================================================================
# Config
# =====================================================================
DICOM_DIR       = "/mnt/d/L096/DICOM-CT-PD_FD"
NPZ_DIR         = ""   # set by --mode npz
OUT_DIR         = "/mnt/d/L096_processed"

IMAGE_SIZE      = 512
NUM_VIEWS       = 720
DET_COUNT       = 736
ROI_RADIUS_PX   = 128
DET_COUNT_ROI   = 256
ASTRA_PROJ_TYPE = "cuda"

BATCH_SIZE      = 1     # FBPConvNet paper uses batch_size=1
EPOCHS          = 151
LR_START        = 1e-2
LR_END          = 1e-3
LR_STEPS        = 20    # logspace over first N epochs, then constant
MOMENTUM        = 0.99
GRAD_MAX        = 0.01
TRAIN_RATIO     = 0.9   # 90% train, 10% val
SLICE_SKIP      = 1
MAX_SLICES      = 0

# =====================================================================
# Helpers
# =====================================================================
try: import pydicom
except ImportError: print("[FATAL] pydicom required"); sys.exit(1)

def read_dicom(path):
    try:
        ds = pydicom.dcmread(path, force=True)
        hu = ds.pixel_array.astype(np.float32) * float(getattr(ds,"RescaleSlope",1)) + float(getattr(ds,"RescaleIntercept",0))
        return hu if hu.shape == (IMAGE_SIZE, IMAGE_SIZE) else None
    except: return None

def hu_to_mu(hu):
    return (hu - 1024.0) / 1000.0 * 0.0192 + 0.0192

def mu_to_hu(mu):
    return ((mu - 0.0192) / 0.0192 * 1000.0 + 1024.0).astype(np.float32)

def hu_to_pix(hu):
    return np.clip(hu / 2000.0 * 2.0 - 1.0, -1.0, 1.0)

# =====================================================================
# Dataset (DICOM mode)
# =====================================================================
class MayoFBPCDataset(Dataset):
    """DICOM → truncated sinogram → truncated FBP → (input, target) pair."""
    def __init__(self, dcm_paths, op, device):
        self.paths = dcm_paths; self.op = op; self.device = device

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        hu = read_dicom(self.paths[idx])
        if hu is None: hu = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

        # Target: NDCT in HU
        ndct_t = torch.from_numpy(hu).unsqueeze(0).float()

        # Input: truncated FBP in HU
        x_pix = hu_to_pix(hu)
        x_pix_t = torch.from_numpy(x_pix)[None, None].to(self.device)
        mu_t = pix2atten(x_pix_t)
        with torch.no_grad():
            sino = self.op.forward(mu_t)
            fbp_mu = self.op.fbp(sino)
        fbp_hu = mu_to_hu(fbp_mu.cpu().numpy()[0, 0])
        fbp_t = torch.from_numpy(fbp_hu).unsqueeze(0).float()

        return fbp_t, ndct_t

# =====================================================================
# Dataset (NPZ mode)
# =====================================================================
class MayoNPZDataset(Dataset):
    """Pre-processed .npz → truncated FBP → (input, target)."""
    def __init__(self, npz_paths, op, device):
        self.paths = npz_paths; self.op = op; self.device = device

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        d = np.load(self.paths[idx])
        ndct = d["ndct"].astype(np.float32)
        sino = d["sino_trunc"].astype(np.float32)

        ndct_t = torch.from_numpy(ndct).unsqueeze(0)
        sino_t = torch.from_numpy(sino)[None, None].to(self.device)
        with torch.no_grad():
            fbp_mu = self.op.fbp(sino_t)
        fbp_hu = mu_to_hu(fbp_mu.cpu().numpy()[0, 0])
        fbp_t = torch.from_numpy(fbp_hu).unsqueeze(0)

        return fbp_t, ndct_t

# =====================================================================
# Data augmentation (matching paper: random H/V flips)
# =====================================================================
def augment(noisy, orig):
    B = noisy.shape[0]
    for i in range(B):
        if torch.rand(1).item() > 0.5:
            noisy[i] = noisy[i].flip(2); orig[i] = orig[i].flip(2)  # H-flip
        if torch.rand(1).item() > 0.5:
            noisy[i] = noisy[i].flip(1); orig[i] = orig[i].flip(1)  # V-flip
    return noisy, orig

# =====================================================================
# Checkpoint
# =====================================================================
def save_ckpt(model, optimizer, epoch, path):
    torch.save({"epoch": epoch, "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict()}, path)

def load_ckpt(model, optimizer, ckpt_dir, device):
    if not os.path.isdir(ckpt_dir): return model, optimizer, 0
    files = sorted(glob.glob(os.path.join(ckpt_dir, "epoch-*.pth")),
                   key=lambda x: int(x.split("epoch-")[1].split(".pth")[0]))
    if not files:
        ckpt = os.path.join(ckpt_dir, "best_model.pth")
        if os.path.exists(ckpt):
            files = [ckpt]
    if not files: return model, optimizer, 0
    last = files[-1]
    print(f"[Resume] {last}")
    ckpt = torch.load(last, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    if optimizer: optimizer.load_state_dict(ckpt.get("optimizer", optimizer.state_dict()))
    return model, optimizer, ckpt.get("epoch", 0)

# =====================================================================
# Main
# =====================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["dicom","npz"], default="dicom")
    parser.add_argument("--dicom_dir", default=DICOM_DIR)
    parser.add_argument("--npz_dir", default=NPZ_DIR)
    parser.add_argument("--out_dir", default=OUT_DIR)
    parser.add_argument("--max_slices", type=int, default=MAX_SLICES)
    parser.add_argument("--slice_skip", type=int, default=SLICE_SKIP)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ---- Collect data paths ----
    if args.mode == "dicom":
        if not os.path.isdir(args.dicom_dir):
            print(f"[FATAL] {args.dicom_dir} not found"); sys.exit(1)
        paths = sorted(glob.glob(os.path.join(args.dicom_dir, "*.dcm")))
    else:
        if not args.npz_dir or not os.path.isdir(args.npz_dir):
            print(f"[FATAL] NPZ dir not found. Set --npz_dir or use --mode dicom"); sys.exit(1)
        paths = sorted(glob.glob(os.path.join(args.npz_dir, "*.npz")))

    paths = paths[::args.slice_skip]
    if args.max_slices > 0: paths = paths[:args.max_slices]
    print(f"[Data] {len(paths)} slices (skip={args.slice_skip})")

    # ---- Operator ----
    op = InteriorRadon2D(
        image_size=IMAGE_SIZE, num_views=NUM_VIEWS,
        det_count=DET_COUNT, det_count_roi=DET_COUNT_ROI,
        det_spacing=1.0, angle_max=np.pi,
        astra_proj_type=ASTRA_PROJ_TYPE, device=device,
    )

    # ---- Train/Val split ----
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(paths))
    n_train = int(len(paths) * TRAIN_RATIO)
    train_idx = idx[:n_train]; val_idx = idx[n_train:]

    if args.mode == "dicom":
        dataset = MayoFBPCDataset(paths, op, device)
    else:
        dataset = MayoNPZDataset(paths, op, device)

    train_ds = Subset(dataset, train_idx); val_ds = Subset(dataset, val_idx)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"[Split] train={len(train_idx)} val={len(val_idx)}")

    # ---- Model ----
    model = FBPConvNet(in_channels=1, out_channels=1).to(device)
    print(f"[Model] {sum(p.numel() for p in model.parameters()):,} params")

    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LR_START, momentum=MOMENTUM, weight_decay=1e-8)

    # LR schedule: logspace for first LR_STEPS, then constant
    lr_schedule = list(np.logspace(np.log10(LR_START), np.log10(LR_END), LR_STEPS))
    lr_schedule += [LR_END] * (args.epochs - LR_STEPS)

    start_epoch = 0
    if args.resume:
        model, optimizer, start_epoch = load_ckpt(model, optimizer, ckpt_dir, device)

    # ---- Training ----
    best_val = float("inf")
    t0 = time.time()
    print(f"\n[Train] {args.epochs} epochs, SGD(m={MOMENTUM}), "
          f"LR {LR_START:.0e}→{LR_END:.0e}, clip={GRAD_MAX}\n")

    for epoch in range(start_epoch, args.epochs):
        for pg in optimizer.param_groups:
            pg["lr"] = lr_schedule[min(epoch, len(lr_schedule)-1)]

        # -- Train --
        model.train()
        train_loss = 0.0; n = 0
        pbar = tqdm(train_loader, desc=f"E{epoch+1}/{args.epochs}", leave=False)
        for fbp_batch, ndct_batch in pbar:
            fbp_batch = fbp_batch.to(device); ndct_batch = ndct_batch.to(device)
            fbp_batch, ndct_batch = augment(fbp_batch, ndct_batch)

            optimizer.zero_grad()
            pred = model(fbp_batch)
            loss = criterion(pred, ndct_batch)
            loss.backward()
            nn.utils.clip_grad_value_(model.parameters(), GRAD_MAX)
            optimizer.step()

            train_loss += loss.item()*fbp_batch.size(0); n += fbp_batch.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        train_loss /= max(1, n)

        # -- Val --
        model.eval()
        val_loss = 0.0; n = 0
        with torch.no_grad():
            for fbp_batch, ndct_batch in val_loader:
                fbp_batch = fbp_batch.to(device); ndct_batch = ndct_batch.to(device)
                pred = model(fbp_batch)
                loss = criterion(pred, ndct_batch)
                val_loss += loss.item()*fbp_batch.size(0); n += fbp_batch.size(0)
        val_loss /= max(1, n)

        elapsed = time.time()-t0
        print(f"Epoch {epoch+1:3d} | train={train_loss:.4f} val={val_loss:.4f} "
              f"lr={optimizer.param_groups[0]['lr']:.2e} | {elapsed:.0f}s")

        # -- Checkpoint --
        if val_loss < best_val:
            best_val = val_loss
            save_ckpt(model, optimizer, epoch+1, os.path.join(ckpt_dir, "best_model.pth"))

        if (epoch+1) % 20 == 0:
            save_ckpt(model, optimizer, epoch+1,
                      os.path.join(ckpt_dir, f"epoch-{epoch+1}.pth"))

    # Final save
    save_ckpt(model, optimizer, epoch+1, os.path.join(ckpt_dir, "final_model.pth"))
    op.clear_cache()

    elapsed = time.time()-t0
    print(f"\n[DONE] {elapsed/60:.0f}min. Best val={best_val:.4f}")
    print(f"  Model: {ckpt_dir}/best_model.pth")


if __name__ == "__main__":
    main()
