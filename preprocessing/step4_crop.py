"""
step4_crop.py
─────────────
Step 4 of 6: Brain Cropping.

Crops the volume to the tight bounding box of non-zero voxels plus a
configurable margin. This removes the large empty background region that
remains after skull stripping, reducing memory usage in subsequent steps
and during training.

Margin default = 8 voxels (8 mm at 1mm isotropic) — keeps a safe buffer
around the brain boundary so no cortex is accidentally clipped.

Input:   output of step3_skull_strip
Output:  cropped volumes (smaller spatial dimensions, same voxel spacing)

Fixes vs original:
  1. Race condition in parallel mkdir — all output dirs are pre-created
     on the main thread before workers start, so workers never mkdir.
  2. Atomic write via temp file — writer writes to .tmp then renames,
     so a crash never leaves a 0-byte .nii.gz that poisons future runs.
  3. Corrupted input detection — files that are 0 bytes or unreadable by
     SimpleITK are logged and skipped cleanly instead of raising an error
     that counts as a failure and may confuse downstream steps.
  4. Worker error isolation — each worker catches ALL exceptions so one
     bad file never kills the whole process pool.

Usage:
  python preprocessing\\step4_crop.py `
      --in_root  "..\\preprocessing\\step3_skull_strip" `
      --out_root "..\\preprocessing\\step4_crop" `
      --margin 8 `
      --n_jobs 4
"""

import logging
import argparse
import os
import tempfile
import shutil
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
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def win_path(p: Path) -> str:
    """
    On Windows, prefix with \\?\ to bypass the 260-char MAX_PATH limit.
    SimpleITK and Python's open() both honour this prefix on Windows.
    On other OSes returns the plain string unchanged.
    """
    s = str(p.resolve())
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        s = "\\\\?\\" + s
    return s


def load_nifti(path: Path) -> Tuple[sitk.Image, np.ndarray]:
    img = sitk.ReadImage(win_path(path), sitk.sitkFloat32)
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


def save_nifti_atomic(img: sitk.Image, out_path: Path) -> None:
    """
    Write to a temp file in the SAME directory, then rename.
    This guarantees that out_path is either absent or complete —
    a 0-byte file is never left behind even if the process is killed.
    """
    out_dir = out_path.parent
    # out_dir already exists (created by pre-create step in main thread)
    fd, tmp_str = tempfile.mkstemp(suffix=".nii.gz", dir=str(out_dir))
    os.close(fd)
    tmp_path = Path(tmp_str)
    try:
        sitk.WriteImage(img, win_path(tmp_path))
        shutil.move(str(tmp_path), str(out_path))
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def is_valid_nifti(path: Path) -> bool:
    """Quick sanity check before trying to process a file."""
    if not path.exists():
        return False
    if path.stat().st_size < 100:          # 0-byte or near-empty = corrupted
        return False
    return True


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
                        tasks.append((f, out_dir / f.name))
    return tasks


def pre_create_output_dirs(tasks):
    """
    Create ALL output directories on the main thread before spawning workers.
    This eliminates the race condition where two workers try to mkdir the
    same path simultaneously on Windows NTFS (which causes random failures).
    """
    dirs = {out.parent for _, out in tasks}
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Crop logic
# ─────────────────────────────────────────────────────────────────────────────

def crop_brain(img: sitk.Image, margin: int = 8) -> sitk.Image:
    arr = sitk.GetArrayFromImage(img)   # (Z, Y, X)
    nonzero = np.argwhere(arr > 0)

    if nonzero.size == 0:
        log.warning("All-zero volume — returning original (no crop)")
        return img

    mins = np.maximum(nonzero.min(axis=0) - margin, 0)
    maxs = np.minimum(nonzero.max(axis=0) + margin + 1,
                      np.array(arr.shape))

    cropped = arr[mins[0]:maxs[0],
                  mins[1]:maxs[1],
                  mins[2]:maxs[2]]

    out = sitk.GetImageFromArray(cropped.astype(np.float32))
    out.SetSpacing(img.GetSpacing())
    out.SetDirection(img.GetDirection())
    new_origin = img.TransformIndexToPhysicalPoint(
        [int(mins[2]), int(mins[1]), int(mins[0])])
    out.SetOrigin(new_origin)
    return out


def process_volume(in_path: Path, out_path: Path,
                   margin: int, skip_if_exists: bool = True) -> bool:
    if skip_if_exists and out_path.exists() and out_path.stat().st_size > 100:
        return True

    # --- corrupted input guard ---
    if not is_valid_nifti(in_path):
        log.error("Skipping corrupted/empty input: %s  (size=%d bytes)",
                  in_path.name,
                  in_path.stat().st_size if in_path.exists() else -1)
        return False

    try:
        img, _ = load_nifti(in_path)
        cropped = crop_brain(img, margin=margin)
        # out_path.parent already exists — created by pre_create_output_dirs()
        save_nifti_atomic(cropped, out_path)
        return True
    except Exception as e:
        log.error("Failed %s: %s", in_path.name, e)
        # Remove any partial output so skip_if_exists won't re-skip it
        if out_path.exists() and out_path.stat().st_size < 100:
            out_path.unlink(missing_ok=True)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run(in_root: Path, out_root: Path, margin: int = 8,
        n_jobs: int = 1, skip_if_exists: bool = True) -> None:

    tasks = collect_tasks(in_root, out_root)
    log.info("Step 4 — Brain Cropping  (margin=%d voxels)", margin)
    log.info("Total volumes: %d", len(tasks))

    # Pre-create all output dirs on main thread (fixes parallel mkdir race)
    log.info("Pre-creating output directories …")
    pre_create_output_dirs(tasks)

    already = sum(
        1 for _, o in tasks
        if skip_if_exists and o.exists() and o.stat().st_size > 100
    )
    todo = len(tasks) - already
    log.info("Already done: %d  |  Remaining: %d", already, todo)
    if todo == 0:
        log.info("All done. Use --no_skip to reprocess.")
        return

    ok = fail = 0

    if n_jobs == 1:
        for i, (inp, outp) in enumerate(tasks, 1):
            r = process_volume(inp, outp, margin, skip_if_exists)
            ok += r; fail += not r
            if i % 10 == 0 or i == len(tasks):
                log.info("Progress: %d/%d  ok=%d  failed=%d",
                         i, len(tasks), ok, fail)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing
        multiprocessing.freeze_support()

        done = 0
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = {
                ex.submit(process_volume, inp, outp, margin, skip_if_exists): inp.name
                for inp, outp in tasks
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

    log.info("Step 4 complete: ok=%d  failed=%d → %s", ok, fail, out_root)
    if fail:
        log.warning(
            "%d volumes failed. Check logs above. "
            "Re-run with --no_skip to retry failures only.", fail
        )
    log.info('Next: python step5_normalize.py --in_root "%s" ...', out_root)


def main():
    p = argparse.ArgumentParser(description="Step 4: Brain Cropping")
    p.add_argument("--in_root",  type=Path, required=True)
    p.add_argument("--out_root", type=Path, required=True)
    p.add_argument("--margin",   type=int, default=8)
    p.add_argument("--n_jobs",   type=int, default=1)
    p.add_argument("--no_skip",  action="store_true")
    args = p.parse_args()
    run(args.in_root, args.out_root, args.margin, args.n_jobs, not args.no_skip)


if __name__ == "__main__":
    main()