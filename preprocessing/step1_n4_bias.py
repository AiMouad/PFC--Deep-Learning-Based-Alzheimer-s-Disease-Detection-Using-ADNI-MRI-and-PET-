"""
step1_n4_bias.py
────────────────
Step 1 of 6: N4 Bias Field Correction.

Applied to MRI only — PET scans are copied unchanged.
N4 corrects the slow spatial intensity variation (bias field) caused by
RF coil inhomogeneity in MRI scanners. Essential for reliable segmentation
and registration downstream.

Input:   dataset_organised/  {split}/{class}/{patient}/{MRI|PET}/*.nii.gz
Output:  dataset_step1_n4/   {split}/{class}/{patient}/{MRI|PET}/*.nii.gz

Usage:
  python step1_n4_bias.py `
      --in_root  "..\dataset_preprocessing\step0_filterMRI" `
      --out_root "..\dataset_preprocessing\step1_n4" `
      --n_jobs 1
"""

import logging
import argparse
import shutil
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import SimpleITK as sitk

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

CLASSES = ["AD", "EMCI", "LMCI", "CN"]
SPLITS  = ["Train", "Validation", "Test"]


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers (shared across all steps)
# ─────────────────────────────────────────────────────────────────────────────

def load_nifti(path: Path) -> Tuple[sitk.Image, np.ndarray]:
    """Load NIfTI. Collapses 4D PET to 3D mean automatically."""
    img = sitk.ReadImage(str(path), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img)

    if arr.ndim == 4:
        log.info("4D volume detected (%d frames) in %s — collapsing to 3D mean",
                 arr.shape[0], path.name)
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
                        tasks.append((f, out_dir / f.name, modality == "MRI"))
    return tasks


# ─────────────────────────────────────────────────────────────────────────────
# N4 Bias Field Correction
# ─────────────────────────────────────────────────────────────────────────────

def n4_bias_correction(img: sitk.Image,
                        n_fitting_levels: int = 4,
                        n_iterations: int = 50) -> sitk.Image:
    """
    Apply N4ITK bias field correction.
    Uses Otsu mask so correction focuses on brain tissue, not background.
    """
    img_cast = sitk.Cast(img, sitk.sitkFloat32)

    # Create brain mask using Otsu threshold
    mask_filter = sitk.OtsuThresholdImageFilter()
    mask_filter.SetInsideValue(0)
    mask_filter.SetOutsideValue(1)
    mask = mask_filter.Execute(img_cast)

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([n_iterations] * n_fitting_levels)

    return corrector.Execute(img_cast, mask)


def process_volume(in_path: Path, out_path: Path, is_mri: bool,
                   skip_if_exists: bool = True) -> bool:
    if skip_if_exists and out_path.exists():
        return True

    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        img, arr = load_nifti(in_path)

        # Validate: skip non-brain volumes
        if img.GetSize()[2] < 10:
            log.warning("Skipping %s — too few slices (%d)",
                        in_path.name, img.GetSize()[2])
            return True
        if any(s <= 0 for s in img.GetSpacing()):
            log.warning("Skipping %s — invalid spacing %s",
                        in_path.name, img.GetSpacing())
            return True

        if is_mri:
            img = n4_bias_correction(img)
            log.debug("N4 corrected: %s", in_path.name)
        else:
            # PET: copy unchanged (no bias field correction needed)
            log.debug("PET copied unchanged: %s", in_path.name)

        save_nifti(img, out_path)
        return True

    except Exception as e:
        log.error("Failed %s: %s", in_path.name, e)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run(in_root: Path, out_root: Path, n_jobs: int = 1,
        skip_if_exists: bool = True) -> None:
    tasks = collect_tasks(in_root, out_root)
    log.info("Step 1 — N4 Bias Field Correction")
    log.info("Input:  %s", in_root)
    log.info("Output: %s", out_root)
    log.info("Total volumes: %d  (MRI will be corrected, PET copied)", len(tasks))

    already = sum(1 for _, o, _ in tasks if o.exists()) if skip_if_exists else 0
    todo    = len(tasks) - already
    log.info("Already done: %d  |  Remaining: %d", already, todo)

    if todo == 0:
        log.info("All done. Use --no_skip to reprocess.")
        return

    ok = fail = 0

    if n_jobs == 1:
        for i, (inp, outp, is_mri) in enumerate(tasks, 1):
            r = process_volume(inp, outp, is_mri, skip_if_exists)
            ok += r; fail += not r
            if i % 10 == 0 or i == len(tasks):
                log.info("Progress: %d/%d  ok=%d  failed=%d", i, len(tasks), ok, fail)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing
        multiprocessing.freeze_support()
        done = 0
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = {
                ex.submit(process_volume, inp, outp, is_mri, skip_if_exists): inp.name
                for inp, outp, is_mri in tasks
            }
            for f in as_completed(futures):
                done += 1
                try:
                    r = f.result()
                    ok += r; fail += not r
                except Exception as e:
                    fail += 1
                    log.error("Worker error: %s", e)
                if done % 10 == 0 or done == len(tasks):
                    log.info("Progress: %d/%d  ok=%d  failed=%d",
                             done, len(tasks), ok, fail)

    log.info("Step 1 complete: ok=%d  failed=%d → %s", ok, fail, out_root)
    log.info("Next: python step2_registration.py --in_root \"%s\" ...", out_root)


def main():
    p = argparse.ArgumentParser(description="Step 1: N4 Bias Field Correction")
    p.add_argument("--in_root",  type=Path, required=True,
                   help="Output of dataset_organizer.py")
    p.add_argument("--out_root", type=Path, required=True,
                   help="Where to save N4-corrected volumes")
    p.add_argument("--n_jobs",   type=int, default=1)
    p.add_argument("--no_skip",  action="store_true")
    args = p.parse_args()
    run(args.in_root, args.out_root, args.n_jobs, not args.no_skip)


if __name__ == "__main__":
    main()
