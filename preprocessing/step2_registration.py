"""
step2_registration.py
─────────────────────
Step 2 of 6: Affine Registration to MNI152 Standard Space.

Registers every volume to the MNI152 1mm isotropic template so all
subjects share the same coordinate space. This is mandatory for voxel-wise
comparison across patients.

Interpolation:
  MRI → sitk.sitkLinear   (preserves structural contrast)
  PET → sitk.sitkBSpline  (preserves SUV distribution, no blurring)

The MNI grid is already 1×1×1 mm isotropic, so after this step no
separate resampling is needed.

Input:   output of step1_n4_bias
Output:  dataset registered to MNI space

Usage:
  python preprocessing\step2_registration.py `
>>     --in_root "..\dataset_preprocessing\step1_n4" `
>>     --out_root "..\dataset_preprocessing\step2_registration" `
>>     --mni_template "..\MNI152_T1_1mm.nii.gz" `
>>     --n_jobs 3
"""

import logging
import argparse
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
# Shared I/O helpers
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
                        tasks.append((f, out_dir / f.name, modality == "MRI"))
    return tasks


# ─────────────────────────────────────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────────────────────────────────────

def register_to_mni(
    img: sitk.Image,
    mni_template: sitk.Image,
    is_mri: bool,
) -> sitk.Image:
    """
    Affine registration to MNI152 template.

    - Uses Mattes Mutual Information (correct for both MRI and PET)
    - Sampling at 10% of voxels (sufficient for brain volumes)
    - Multi-resolution: 4→2→1 shrink factors
    - MRI:  linear interpolation at final resample
    - PET:  B-spline interpolation at final resample (preserves SUV)
    """
    final_interpolator = sitk.sitkLinear if is_mri else sitk.sitkBSpline

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.10)
    reg.SetInterpolator(sitk.sitkLinear)   # linear during optimisation (fast)

    reg.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=200,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10)
    reg.SetOptimizerScalesFromPhysicalShift()

    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    # Initialise transform by aligning image centres
    initial_tx = sitk.CenteredTransformInitializer(
        mni_template, img, sitk.AffineTransform(3),
        sitk.CenteredTransformInitializerFilter.GEOMETRY)
    reg.SetInitialTransform(initial_tx, inPlace=False)

    try:
        final_tx = reg.Execute(
            sitk.Cast(mni_template, sitk.sitkFloat32),
            sitk.Cast(img, sitk.sitkFloat32))
        registered = sitk.Resample(
            img, mni_template, final_tx,
            final_interpolator, 0.0, img.GetPixelID())
    except RuntimeError as e:
        log.warning("Registration failed (%s) — using identity transform", e)
        registered = sitk.Resample(
            img, mni_template, sitk.Transform(),
            final_interpolator, 0.0, img.GetPixelID())

    return registered


def process_volume(in_path: Path, out_path: Path, is_mri: bool,
                   mni_path_str: str, skip_if_exists: bool = True) -> bool:
    if skip_if_exists and out_path.exists():
        return True

    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        mni_template = sitk.ReadImage(mni_path_str, sitk.sitkFloat32)
        img, arr = load_nifti(in_path)

        if img.GetSize()[2] < 10:
            log.warning("Skipping %s — too few slices", in_path.name)
            return True
        if any(s <= 0 for s in img.GetSpacing()):
            log.warning("Skipping %s — invalid spacing", in_path.name)
            return True

        registered = register_to_mni(img, mni_template, is_mri)
        save_nifti(registered, out_path)
        return True

    except Exception as e:
        log.error("Failed %s: %s", in_path.name, e)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run(in_root: Path, out_root: Path, mni_path: Path,
        n_jobs: int = 1, skip_if_exists: bool = True) -> None:

    if not mni_path.exists():
        log.error("MNI template not found: %s", mni_path)
        log.error("Download it with:")
        log.error("  python -c \"import urllib.request; urllib.request.urlretrieve("
                  "'https://templateflow.s3.amazonaws.com/tpl-MNI152NLin2009cAsym/"
                  "tpl-MNI152NLin2009cAsym_res-01_T1w.nii.gz', r'%s')\"", mni_path)
        return

    tasks = collect_tasks(in_root, out_root)
    log.info("Step 2 — Registration to MNI")
    log.info("MNI template: %s", mni_path)
    log.info("Total volumes: %d", len(tasks))

    already = sum(1 for _, o, _ in tasks if o.exists()) if skip_if_exists else 0
    todo    = len(tasks) - already
    log.info("Already done: %d  |  Remaining: %d", already, todo)
    if todo == 0:
        log.info("All done. Use --no_skip to reprocess.")
        return

    mni_str = str(mni_path)
    ok = fail = 0

    if n_jobs == 1:
        # Load template once in the main process
        mni_template = sitk.ReadImage(mni_str, sitk.sitkFloat32)
        for i, (inp, outp, is_mri) in enumerate(tasks, 1):
            if skip_if_exists and outp.exists():
                ok += 1
                continue
            outp.parent.mkdir(parents=True, exist_ok=True)
            try:
                img, _ = load_nifti(inp)
                if img.GetSize()[2] < 10 or any(s <= 0 for s in img.GetSpacing()):
                    ok += 1
                    continue
                reg = register_to_mni(img, mni_template, is_mri)
                save_nifti(reg, outp)
                ok += 1
            except Exception as e:
                fail += 1
                log.error("Failed %s: %s", inp.name, e)
            if i % 5 == 0 or i == len(tasks):
                log.info("Progress: %d/%d  ok=%d  failed=%d", i, len(tasks), ok, fail)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing
        multiprocessing.freeze_support()
        done = 0
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = {
                ex.submit(process_volume, inp, outp, is_mri, mni_str, skip_if_exists): inp.name
                for inp, outp, is_mri in tasks
            }
            for f in as_completed(futures):
                done += 1
                try:
                    r = f.result()
                    ok += r; fail += not r
                except Exception as e:
                    fail += 1; log.error("Worker error: %s", e)
                if done % 5 == 0 or done == len(tasks):
                    log.info("Progress: %d/%d  ok=%d  failed=%d",
                             done, len(tasks), ok, fail)

    log.info("Step 2 complete: ok=%d  failed=%d → %s", ok, fail, out_root)
    log.info("Next: python step3_skull_strip.py --in_root \"%s\" ...", out_root)


def main():
    p = argparse.ArgumentParser(description="Step 2: Registration to MNI")
    p.add_argument("--in_root",      type=Path, required=True)
    p.add_argument("--out_root",     type=Path, required=True)
    p.add_argument("--mni_template", type=Path, required=True,
                   help="Path to MNI152_T1_1mm.nii.gz")
    p.add_argument("--n_jobs",  type=int, default=1)
    p.add_argument("--no_skip", action="store_true")
    args = p.parse_args()
    run(args.in_root, args.out_root, args.mni_template,
        args.n_jobs, not args.no_skip)


if __name__ == "__main__":
    main()
