"""
view_nifti.py
─────────────
Quick viewer for NIfTI volumes after each preprocessing step.
Shows axial, coronal, and sagittal slices at the center of the brain.

Usage:
  # View a single file
  python view_nifti.py --file "D:\\dataset proj\\preprocessing\\step1_n4\\Train\\AD\\002_S_5018\\MRI\\file.nii.gz"

  # View and compare before/after (side by side)
  python view_nifti.py `
      --before "D:\\dataset proj\\dataset_organised\\Train\\AD\\002_S_5018\\MRI\\file.nii.gz" `
      --after  "D:\\dataset proj\\preprocessing\\step3_skull_strip\\Train\\AD\\002_S_5018\\MRI\\file.nii.gz" `
      --title  "After skull stripping"

  # View first N files from a step folder (batch check)
  python view_nifti.py `
      --folder "D:\\dataset proj\\preprocessing\\step3_skull_strip" `
      --n 3
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")   # works without a display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import SimpleITK as sitk


# ─────────────────────────────────────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────────────────────────────────────

def load_vol(path: Path) -> np.ndarray:
    img = sitk.ReadImage(str(path), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img)   # (Z, Y, X)
    if arr.ndim == 4:
        arr = arr.mean(axis=0)
    return arr.astype(np.float32)


def clip_and_scale(arr: np.ndarray) -> np.ndarray:
    """Clip to 1–99th percentile and scale to [0, 1] for display."""
    mask = arr != 0
    if mask.sum() == 0:
        return arr
    lo = np.percentile(arr[mask], 1)
    hi = np.percentile(arr[mask], 99)
    out = np.clip(arr, lo, hi)
    out = (out - lo) / (hi - lo + 1e-8)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Single file viewer
# ─────────────────────────────────────────────────────────────────────────────

def view_single(arr: np.ndarray, title: str, out_path: Path) -> None:
    """Show axial, coronal, sagittal center slices."""
    D, H, W = arr.shape
    arr_d = clip_and_scale(arr)

    # Find center of mass for slice selection (better than geometric center
    # when volume is heavily skull-stripped)
    nz = np.argwhere(arr > 0)
    if len(nz) > 0:
        zc, yc, xc = nz.mean(axis=0).astype(int)
    else:
        zc, yc, xc = D // 2, H // 2, W // 2

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(title, fontsize=13, fontweight="bold")

    views = [
        (arr_d[zc, :, :],   f"Axial  z={zc}",    "RAS"),
        (arr_d[:, yc, :],   f"Coronal  y={yc}",  "RAS"),
        (arr_d[:, :, xc],   f"Sagittal  x={xc}", "RAS"),
    ]

    for ax, (slice2d, label, _) in zip(axes, views):
        ax.imshow(np.rot90(slice2d), cmap="gray", interpolation="none")
        ax.set_title(label, fontsize=11)
        ax.axis("off")

    # Stats
    mask = arr != 0
    if mask.sum() > 0:
        stats = (f"Shape: {arr.shape}  |  "
                 f"Brain voxels: {mask.sum():,}  |  "
                 f"Min: {arr[mask].min():.2f}  "
                 f"Max: {arr[mask].max():.2f}  "
                 f"Mean: {arr[mask].mean():.2f}")
    else:
        stats = f"Shape: {arr.shape}  |  ALL ZEROS"

    fig.text(0.5, 0.02, stats, ha="center", fontsize=9,
             color="white", bbox=dict(boxstyle="round", fc="black", alpha=0.7))

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.savefig(str(out_path), dpi=120, bbox_inches="tight",
                facecolor="black")
    plt.close()
    print(f"Saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Before / After comparison
# ─────────────────────────────────────────────────────────────────────────────

def view_comparison(before_arr: np.ndarray, after_arr: np.ndarray,
                    before_label: str, after_label: str,
                    out_path: Path) -> None:
    """Show before and after side by side for all 3 planes."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.patch.set_facecolor("black")
    fig.suptitle(f"{before_label}  vs  {after_label}",
                 fontsize=13, fontweight="bold", color="white")

    for row_idx, (arr, label) in enumerate(
            [(before_arr, before_label), (after_arr, after_label)]):

        D, H, W = arr.shape
        arr_d = clip_and_scale(arr)

        nz = np.argwhere(arr > 0)
        if len(nz) > 0:
            zc, yc, xc = nz.mean(axis=0).astype(int)
        else:
            zc, yc, xc = D // 2, H // 2, W // 2

        views = [
            (arr_d[zc, :, :],  f"Axial z={zc}"),
            (arr_d[:, yc, :],  f"Coronal y={yc}"),
            (arr_d[:, :, xc],  f"Sagittal x={xc}"),
        ]

        for col_idx, (slice2d, plane_label) in enumerate(views):
            ax = axes[row_idx, col_idx]
            ax.imshow(np.rot90(slice2d), cmap="gray", interpolation="none")
            ax.set_title(f"{label}\n{plane_label}",
                         fontsize=10, color="white")
            ax.axis("off")
            ax.set_facecolor("black")

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=120, bbox_inches="tight",
                facecolor="black")
    plt.close()
    print(f"Saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Batch folder viewer
# ─────────────────────────────────────────────────────────────────────────────

def view_folder(folder: Path, n: int, out_dir: Path) -> None:
    """Find first N NIfTI files in a folder tree and view them."""
    nii_files = []
    for ext in ["*.nii.gz", "*.nii"]:
        nii_files.extend(sorted(folder.rglob(ext)))
        if len(nii_files) >= n:
            break
    nii_files = nii_files[:n]

    if not nii_files:
        print(f"No NIfTI files found in {folder}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(nii_files, 1):
        arr = load_vol(f)
        # Build a short readable title
        parts = f.parts
        try:
            # Find split/class/patient in path
            idx = next(j for j, p in enumerate(parts) if p in ("Train", "Validation", "Test"))
            short = "/".join(parts[idx:idx+4])
        except StopIteration:
            short = f.name
        out_file = out_dir / f"view_{i:02d}_{f.stem[:30]}.png"
        view_single(arr, short, out_file)
        print(f"[{i}/{len(nii_files)}] {short}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="View NIfTI slices")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--file",   type=Path,
                       help="Single NIfTI file to view")
    group.add_argument("--before", type=Path,
                       help="Before NIfTI (use with --after)")
    group.add_argument("--folder", type=Path,
                       help="Folder to scan for NIfTI files (use with --n)")

    p.add_argument("--after",  type=Path, default=None,
                   help="After NIfTI file (requires --before)")
    p.add_argument("--title",  type=str,  default="",
                   help="Title for single/comparison view")
    p.add_argument("--n",      type=int,  default=5,
                   help="Number of files to view from --folder")
    p.add_argument("--out_dir", type=Path, default=Path("./nifti_views"),
                   help="Output folder for PNG images (default ./nifti_views)")

    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.file:
        arr = load_vol(args.file)
        title = args.title or args.file.name
        out = args.out_dir / f"view_{args.file.stem[:40]}.png"
        view_single(arr, title, out)

    elif args.before:
        if not args.after:
            print("Error: --before requires --after")
            sys.exit(1)
        b_arr = load_vol(args.before)
        a_arr = load_vol(args.after)
        b_label = args.before.parent.parent.parent.name + "/" + args.before.name
        a_label = args.title or ("After: " + args.after.parent.parent.parent.name)
        out = args.out_dir / f"compare_{args.before.stem[:30]}.png"
        view_comparison(b_arr, a_arr, b_label, a_label, out)

    elif args.folder:
        view_folder(args.folder, args.n, args.out_dir)


if __name__ == "__main__":
    main()
