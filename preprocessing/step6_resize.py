"""
step6_resize.py
───────────────
Step 6 of 6: Resize to Consistent 3D Shape.

Resamples all volumes to the same cubic voxel grid (default 128×128×128)
so they can be stacked into batches for CNN training.

Uses linear interpolation for both MRI and PET at this stage — the volume
has already been skull-stripped and normalised, so interpolation quality
matters less than consistency.

Input:   output of step5_normalize
Output:  fixed-size 128³ (or 160³) volumes — FINAL preprocessed dataset

Usage:
  python preprocessing\step6_resize.py `
      --in_root    "..\preprocessing\step5_normalize" `
      --out_root   "..\preprocessing\dataset_preprocessed" `
      --target_size 128 `
      --n_jobs 3
"""

import logging
import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import SimpleITK as sitk

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

CLASSES = ["AD", "EMCI", "LMCI", "CN"]
SPLITS  = ["Train", "Validation", "Test"]


# ─────────────────────────────────────────────────────────────────────────────
# Shared I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_nifti(path: Path) -> Tuple[sitk.Image, np.ndarray]:
    img = sitk.ReadImage(str(path), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img)
    if arr.ndim == 4:
        arr = arr.mean(axis=0).astype(np.float32)
        img3d = sitk.GetImageFromArray(arr)
        img3d.SetSpacing(img.GetSpacing()[:3])
        img3d.SetOrigin(img.GetOrigin()[:3])
        img3d.SetDirection((1.0, 0.0, 0.0,
                            0.0, 1.0, 0.0,
                            0.0, 0.0, 1.0))
        return img3d, arr
    return img, arr.astype(np.float32)


def save_nifti(img: sitk.Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(out_path))


def collect_tasks(in_root: Path, out_root: Path):
    tasks = []
    for split in SPLITS:
        for dx in CLASSES:
            class_dir = in_root / split / dx
            if not class_dir.exists():
                continue
            for patient_dir in sorted(class_dir.iterdir()):
                if not patient_dir.is_dir():
                    continue
                for modality in ("MRI", "PET"):
                    mod_dir = patient_dir / modality
                    if not mod_dir.exists():
                        continue
                    out_dir = out_root / split / dx / patient_dir.name / modality
                    for f in sorted(mod_dir.glob("*.nii*")):
                        tasks.append((f, out_dir / f.name, modality == "PET"))
    return tasks


# ─────────────────────────────────────────────────────────────────────────────
# Resize
# ─────────────────────────────────────────────────────────────────────────────

def resize_volume(img: sitk.Image, target_size: int, is_pet: bool = False, use_bspline_pet: bool = False, name: str = "") -> sitk.Image:
    """
    Resample volume to target_size³ using linear interpolation.
    Optionally BSpline for PET images.
    Updates spacing proportionally so physical brain size is preserved.
    """
    orig_size    = img.GetSize()       # (X, Y, Z) in sitk
    orig_spacing = img.GetSpacing()

    # Compute new spacing to fill the target grid
    new_spacing = tuple(
        (orig_size[i] * orig_spacing[i]) / target_size
        for i in range(3))

    log.info("[%s] Resize %s → (%d, %d, %d) | Spacing %s → %s",
             name, orig_size, target_size, target_size, target_size,
             tuple(round(s,3) for s in orig_spacing),
             tuple(round(s,3) for s in new_spacing))

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize([target_size] * 3)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputDirection(img.GetDirection())  # Preserve direction
    resampler.SetOutputOrigin(img.GetOrigin())        # Preserve origin
    
    if is_pet and use_bspline_pet:
        resampler.SetInterpolator(sitk.sitkBSpline)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        
    resampler.SetDefaultPixelValue(0.0)

    return resampler.Execute(img)


def process_volume(in_path: Path, out_path: Path, is_pet: bool,
                   target_size: int, use_bspline_pet: bool, skip_if_exists: bool = True) -> bool:
    if skip_if_exists and out_path.exists():
        return True

    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        img, _ = load_nifti(in_path)
        resized = resize_volume(img, target_size, is_pet, use_bspline_pet, in_path.name)
        save_nifti(resized, out_path)
        return True
    except Exception as e:
        log.error("Failed %s: %s", in_path.name, e)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run(in_root: Path, out_root: Path, target_size: int = 128, use_bspline_pet: bool = False,
        n_jobs: int = 1, skip_if_exists: bool = True) -> None:
    tasks = collect_tasks(in_root, out_root)
    log.info("Step 6 — Resize to %d³", target_size)
    log.info("Interpolation: Linear (BSpline for PET: %s)", use_bspline_pet)
    log.info("Total volumes: %d", len(tasks))

    already = sum(1 for _, o, _ in tasks if o.exists()) if skip_if_exists else 0
    todo    = len(tasks) - already
    log.info("Already done: %d  |  Remaining: %d", already, todo)
    if todo == 0:
        log.info("All done. Use --no_skip to reprocess.")
        log.info("✓ PREPROCESSING COMPLETE → %s", out_root)
        return

    ok = fail = 0
    if n_jobs == 1:
        for i, (inp, outp, is_pet) in enumerate(tasks, 1):
            r = process_volume(inp, outp, is_pet, target_size, use_bspline_pet, skip_if_exists)
            ok += r; fail += not r
            if i % 20 == 0 or i == len(tasks):
                log.info("Progress: %d/%d  ok=%d  failed=%d", i, len(tasks), ok, fail)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing
        multiprocessing.freeze_support()
        done = 0
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = {
                ex.submit(process_volume, inp, outp, is_pet, target_size, use_bspline_pet, skip_if_exists): inp.name
                for inp, outp, is_pet in tasks
            }
            for f in as_completed(futures):
                done += 1
                try:
                    r = f.result()
                    ok += r; fail += not r
                except Exception as e:
                    fail += 1; log.error("Worker error: %s", e)
                if done % 20 == 0 or done == len(tasks):
                    log.info("Progress: %d/%d  ok=%d  failed=%d",
                             done, len(tasks), ok, fail)

    log.info("Step 6 complete: ok=%d  failed=%d", ok, fail)
    log.info("✓ PREPROCESSING COMPLETE → %s", out_root)
    log.info("Next: python ../train.py --dataset_root \"%s\" ...", out_root)


def main():
    p = argparse.ArgumentParser(description="Step 6: Resize to consistent 3D shape")
    p.add_argument("--in_root",     type=Path, required=True)
    p.add_argument("--out_root",    type=Path, required=True,
                   help="Final preprocessed dataset (input for train.py)")
    p.add_argument("--target_size", type=int, default=128,
                   help="Output cube size in voxels (default 128, alternative 160)")
    p.add_argument("--use_bspline_pet", action="store_true",
                   help="Use BSpline interpolation for PET scans instead of Linear")               
    p.add_argument("--n_jobs",      type=int, default=1)
    p.add_argument("--no_skip",     action="store_true")
    args = p.parse_args()
    run(args.in_root, args.out_root, args.target_size, args.use_bspline_pet, args.n_jobs, not args.no_skip)

if __name__ == "__main__":
    main()
