"""
preprocessing.py
────────────────
Six-step preprocessing pipeline for MRI and PET brain volumes.

Correct pipeline order (AUDIT FIX P01/P02/P03):
  1. N4 Bias Field Correction  (MRI only; PET skipped)
  2. Affine registration to MNI152 template
       → MRI uses linear interpolation
       → PET uses B-spline interpolation (preserves SUV smoothness)
       → Registration output is already at MNI spacing (1×1×1 mm, 182×218×182)
         so a separate resample step is REDUNDANT and was removed (was Step 3).
  3. Skull stripping
  4. Brain crop + margin
  5. Intensity normalisation (z-score over brain mask)
  6. Resize to target voxel shape (default 128³)

Outputs are saved as NIfTI files in-place (or to a parallel directory tree).

Usage:
  python preprocessing.py \
      --dataset_root ./dataset \
      --out_root     ./dataset_preprocessed \
      --target_size  128 \
      --n_jobs       4
"""

import os
import logging
import argparse
from pathlib import Path
from typing import Tuple, Optional

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import label as scipy_label, zoom, gaussian_filter

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")

CLASSES = ["AD", "EMCI", "LMCI", "CN"]
SPLITS  = ["Train", "Validation", "Test"]
MNI_TEMPLATE_SIZE = (182, 218, 182)   # voxels at 1 mm isotropic


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_nifti(path: Path) -> Tuple[sitk.Image, np.ndarray]:
    """
    Load a NIfTI file.

    BUG FIX: ADNI FDG-PET scans are 4D (multiple dynamic time frames).
    Collapsing by mean → standard approach for static FDG-PET.

    BUG FIX (direction): A 4D image has a 4×4 = 16-element direction matrix.
    Slicing [:9] gives a degenerate 3×3 block (determinant = 0). Use identity.
    """
    img = sitk.ReadImage(str(path), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img)   # (Z, Y, X) or (T, Z, Y, X)

    if arr.ndim == 4:
        log.info("4D PET detected (%d frames) in %s — collapsing to 3D mean",
                 arr.shape[0], path.name)
        arr = arr.mean(axis=0).astype(np.float32)
        img3d = sitk.GetImageFromArray(arr)
        img3d.SetSpacing(img.GetSpacing()[:3])
        img3d.SetOrigin(img.GetOrigin()[:3])
        # Use identity — slicing 4D direction matrix gives degenerate result
        img3d.SetDirection((1.0, 0.0, 0.0,
                            0.0, 1.0, 0.0,
                            0.0, 0.0, 1.0))
        return img3d, arr

    return img, arr.astype(np.float32)


def save_nifti(arr: np.ndarray, reference: sitk.Image, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = sitk.GetImageFromArray(arr.astype(np.float32))
    out_img.CopyInformation(reference)
    sitk.WriteImage(out_img, str(out_path))


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — N4 Bias Field Correction
# ─────────────────────────────────────────────────────────────────────────────

def n4_bias_correction(img: sitk.Image,
                       n_fitting_levels: int = 4,
                       n_iterations: int = 50) -> sitk.Image:
    """Apply N4 bias field correction.  MRI only — skip for PET."""
    img_cast = sitk.Cast(img, sitk.sitkFloat32)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([n_iterations] * n_fitting_levels)
    # Otsu mask to focus correction on brain tissue
    mask_filter = sitk.OtsuThresholdImageFilter()
    mask_filter.SetInsideValue(0)
    mask_filter.SetOutsideValue(1)
    mask = mask_filter.Execute(img_cast)
    return corrector.Execute(img_cast, mask)


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Registration to MNI152
# ─────────────────────────────────────────────────────────────────────────────

def register_to_mni(
    img: sitk.Image,
    mni_template: Optional[sitk.Image] = None,
    is_mri: bool = True,
) -> sitk.Image:
    """
    Affine registration of img to MNI152 template.

    AUDIT FIX P01: PET scans must use sitk.sitkBSpline as the final
    resampling interpolator (preserves SUV distribution smoothness),
    not sitk.sitkLinear which blurs metabolic contrast.

    AUDIT FIX P02: Registration output is already in MNI space at 1×1×1 mm
    (the reference space IS the template).  A separate resample_isotropic()
    call after this is therefore redundant and was removed from the pipeline.

    In production, pass the actual MNI152_T1_1mm.nii.gz as mni_template.
    """
    if mni_template is None:
        # Placeholder: create a blank 182×218×182 reference at 1 mm
        mni_template = sitk.Image(182, 218, 182, sitk.sitkFloat32)
        mni_template.SetSpacing((1.0, 1.0, 1.0))
        mni_template.SetOrigin((-90.0, -126.0, -72.0))

    # AUDIT FIX P01: choose interpolator by modality
    final_interpolator = sitk.sitkLinear if is_mri else sitk.sitkBSpline

    registration_method = sitk.ImageRegistrationMethod()

    # Mutual information is the right metric for multi-modal (MRI↔template)
    # and for intra-modal PET↔template registration.
    # AUDIT FIX P07: raise sampling to 0.10 to cover enough brain voxels
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    registration_method.SetMetricSamplingPercentage(0.10)   # was 0.01 (too low)
    # Always use linear during optimisation (speed); apply correct interpolator at resample
    registration_method.SetInterpolator(sitk.sitkLinear)

    registration_method.SetOptimizerAsGradientDescent(
        learningRate=1.0,
        numberOfIterations=200,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10)
    registration_method.SetOptimizerScalesFromPhysicalShift()

    registration_method.SetShrinkFactorsPerLevel([4, 2, 1])
    registration_method.SetSmoothingSigmasPerLevel([2, 1, 0])
    registration_method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    initial_tx = sitk.CenteredTransformInitializer(
        mni_template, img, sitk.AffineTransform(3),
        sitk.CenteredTransformInitializerFilter.GEOMETRY)
    registration_method.SetInitialTransform(initial_tx, inPlace=False)

    try:
        final_tx = registration_method.Execute(
            sitk.Cast(mni_template, sitk.sitkFloat32),
            sitk.Cast(img, sitk.sitkFloat32))
        # AUDIT FIX P01: apply modality-correct interpolator at resample
        registered = sitk.Resample(
            img, mni_template, final_tx,
            final_interpolator, 0.0, img.GetPixelID())
    except RuntimeError as e:
        log.warning("Registration failed (%s); using identity transform", e)
        registered = sitk.Resample(
            img, mni_template, sitk.Transform(),
            final_interpolator, 0.0, img.GetPixelID())

    return registered


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Resample to 1×1×1 mm
# ─────────────────────────────────────────────────────────────────────────────

def resample_isotropic(
    img: sitk.Image,
    target_spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    interpolator=sitk.sitkLinear,
) -> sitk.Image:
    original_spacing = img.GetSpacing()
    original_size    = img.GetSize()

    new_size = [
        int(round(osz * osp / tsp))
        for osz, osp, tsp in zip(original_size, original_spacing, target_spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(0.0)
    return resampler.Execute(img)


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Skull Stripping
# ─────────────────────────────────────────────────────────────────────────────

def skull_strip(img: sitk.Image, is_mri: bool = True) -> sitk.Image:
    """
    Brain extraction via Otsu thresholding + largest connected component.
    For MRI this reliably captures white matter signal.
    For PET, a simple intensity threshold is used.
    """
    arr = sitk.GetArrayFromImage(img)

    if is_mri:
        # Otsu threshold
        thresh_filter = sitk.OtsuThresholdImageFilter()
        thresh_filter.SetInsideValue(0)
        thresh_filter.SetOutsideValue(1)
        mask_img = thresh_filter.Execute(img)
        mask = sitk.GetArrayFromImage(mask_img).astype(bool)
    else:
        # AUDIT FIX P06: 20% of max is far too high for PET — regions with
        # low metabolic activity (e.g. CN cerebellum) fall below that and get
        # erroneously stripped.  Use 5% of mean of positive voxels instead.
        pos = arr[arr > 0]
        threshold = pos.mean() * 0.05 if len(pos) > 0 else arr.max() * 0.05
        mask = arr > threshold

    # Keep only the largest connected component
    labelled, n_components = scipy_label(mask)
    if n_components == 0:
        log.warning("Skull stripping: no components found; returning original")
        return img
    sizes = [(labelled == i).sum() for i in range(1, n_components + 1)]
    largest = np.argmax(sizes) + 1
    brain_mask = (labelled == largest).astype(np.float32)

    # Morphological closing to fill small holes
    from scipy.ndimage import binary_closing, generate_binary_structure
    struct = generate_binary_structure(3, 2)
    brain_mask = binary_closing(brain_mask, structure=struct,
                                iterations=3).astype(np.float32)

    stripped = arr * brain_mask
    out = sitk.GetImageFromArray(stripped.astype(np.float32))
    out.CopyInformation(img)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Brain Crop
# ─────────────────────────────────────────────────────────────────────────────

def crop_brain(img: sitk.Image, margin: int = 5) -> sitk.Image:
    """Crop the image to the bounding box of non-zero voxels + margin."""
    arr = sitk.GetArrayFromImage(img)
    nonzero = np.argwhere(arr > 0)
    if nonzero.size == 0:
        return img
    mins = np.maximum(nonzero.min(axis=0) - margin, 0)
    maxs = np.minimum(nonzero.max(axis=0) + margin + 1, arr.shape)
    cropped = arr[mins[0]:maxs[0], mins[1]:maxs[1], mins[2]:maxs[2]]
    out = sitk.GetImageFromArray(cropped.astype(np.float32))
    # Adjust origin
    new_origin = img.TransformIndexToPhysicalPoint(
        [int(mins[2]), int(mins[1]), int(mins[0])])
    out.SetSpacing(img.GetSpacing())
    out.SetDirection(img.GetDirection())
    out.SetOrigin(new_origin)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Intensity Normalisation
# ─────────────────────────────────────────────────────────────────────────────

def normalize_intensity(img: sitk.Image) -> sitk.Image:
    """Z-score normalisation over non-zero voxels."""
    arr = sitk.GetArrayFromImage(img).astype(np.float32)
    mask = arr > 0
    if mask.sum() == 0:
        return img
    mu  = arr[mask].mean()
    std = arr[mask].std()
    if std < 1e-8:
        std = 1.0
    arr[mask] = (arr[mask] - mu) / std
    out = sitk.GetImageFromArray(arr)
    out.CopyInformation(img)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Resize to target shape
# ─────────────────────────────────────────────────────────────────────────────

def resize_volume(
    img: sitk.Image,
    target_size: Tuple[int, int, int] = (128, 128, 128),
) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(target_size)
    # Compute new spacing to fill target size
    orig_size    = img.GetSize()
    orig_spacing = img.GetSpacing()
    new_spacing = tuple(
        (orig_size[i] * orig_spacing[i]) / target_size[i]
        for i in range(3))
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0.0)
    return resampler.Execute(img)


# ─────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_volume(
    in_path: Path,
    out_path: Path,
    is_mri: bool,
    target_size: Tuple[int, int, int] = (128, 128, 128),
    mni_template: Optional[sitk.Image] = None,
    skip_if_exists: bool = True,
) -> bool:
    """Apply full preprocessing pipeline. Returns True on success."""
    if skip_if_exists and out_path.exists():
        return True

    # Create output directory before attempting to write
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        img, arr = load_nifti(in_path)

        # Skip clearly non-brain volumes: field maps, 2D slices, scouts
        # These have very few slices (< 10 in Z) or zero spacing
        if img.GetSize()[2] < 10:
            log.warning("Skipping %s — too few slices (%d), likely not a 3D brain volume",
                        in_path.name, img.GetSize()[2])
            return True  # Return True to not count as failure

        # Check for zero spacing (field maps often have this)
        spacing = img.GetSpacing()
        if any(s <= 0 for s in spacing):
            log.warning("Skipping %s — invalid spacing %s",
                        in_path.name, spacing)
            return True

        log.debug("Preprocessing %s", in_path.name)

        # Step 1 — N4 (MRI only)
        if is_mri:
            img = n4_bias_correction(img)

        # Step 2 — Registration to MNI
        img = register_to_mni(img, mni_template, is_mri=is_mri)

        # Step 3 — Skull strip
        img = skull_strip(img, is_mri=is_mri)

        # Step 4 — Crop
        img = crop_brain(img, margin=5)

        # Step 5 — Normalise
        img = normalize_intensity(img)

        # Step 6 — Resize
        img = resize_volume(img, target_size=target_size)

        sitk.WriteImage(img, str(out_path))
        return True

    except Exception as e:
        log.error("Failed to preprocess %s: %s", in_path.name, e)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Dataset-level runner
# ─────────────────────────────────────────────────────────────────────────────

def run_dataset_preprocessing(
    dataset_root: Path,
    out_root: Path,
    target_size: int = 128,
    mni_template_path: Optional[Path] = None,
    n_jobs: int = 1,
    skip_if_exists: bool = True,
) -> None:
    target = (target_size, target_size, target_size)

    # Load MNI template (single-process only — not picklable)
    mni_template = None
    if mni_template_path and mni_template_path.exists():
        mni_template, _ = load_nifti(mni_template_path)
        log.info("Loaded MNI template from %s", mni_template_path)
    elif mni_template_path:
        log.warning("MNI template not found at %s — using blank placeholder",
                    mni_template_path)

    tasks = []  # list of (in_path, out_path, is_mri)

    for split in SPLITS:
        for dx in CLASSES:
            class_dir = dataset_root / split / dx
            if not class_dir.exists():
                continue
            for patient_dir in class_dir.iterdir():
                if not patient_dir.is_dir():
                    continue
                for modality in ("MRI", "PET"):
                    mod_dir = patient_dir / modality
                    if not mod_dir.exists():
                        continue
                    out_mod_dir = (out_root / split / dx /
                                   patient_dir.name / modality)
                    out_mod_dir.mkdir(parents=True, exist_ok=True)
                    for fpath in mod_dir.glob("*.nii*"):
                        out_path = out_mod_dir / fpath.name
                        tasks.append((fpath, out_path, modality == "MRI"))

    log.info("Total volumes to preprocess: %d", len(tasks))

    already_done = sum(1 for _, o, _ in tasks if o.exists()) if skip_if_exists else 0
    todo = len(tasks) - already_done
    log.info("Already done (skip): %d  |  Remaining: %d", already_done, todo)

    if todo == 0:
        log.info("Nothing to do — all outputs exist. "
                 "Run with --no_skip to reprocess everything.")
        log.info("Preprocessing complete → %s", out_root)
        return

    ok_count = 0
    fail_count = 0

    # ── n_jobs == 1  (default, safest on Windows) ────────────────────────────
    if n_jobs == 1:
        for i, (inp, outp, is_mri) in enumerate(tasks, 1):
            ok = preprocess_volume(inp, outp, is_mri, target,
                                   mni_template, skip_if_exists)
            if ok:
                ok_count += 1
            else:
                fail_count += 1
            if i % 10 == 0 or i == len(tasks):
                log.info("Progress: %d / %d  (ok=%d  failed=%d  skipped=%d)",
                         i, len(tasks), ok_count, fail_count,
                         i - ok_count - fail_count)

    # ── n_jobs > 1  (Windows-safe multiprocessing) ──────────────────────────
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        mni_str = str(mni_template_path) if mni_template_path else None

        completed = 0
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            # Submit all tasks — worker is a top-level function (picklable on Windows)
            futures = {
                ex.submit(
                    _preprocess_worker,
                    str(inp), str(outp), is_mri,
                    target, mni_str, skip_if_exists
                ): inp.name
                for inp, outp, is_mri in tasks
            }

            for future in as_completed(futures):
                completed += 1
                fname = futures[future]
                try:
                    result = future.result(timeout=600)  # 10 min max per volume
                    if result:
                        ok_count += 1
                    else:
                        fail_count += 1
                        log.warning("Failed (returned False): %s", fname)
                except Exception as e:
                    fail_count += 1
                    log.error("Worker exception for %s: %s", fname, e)

                if completed % 10 == 0 or completed == len(tasks):
                    log.info("Progress: %d / %d  (ok=%d  failed=%d)",
                             completed, len(tasks), ok_count, fail_count)

    log.info("Preprocessing complete → %s  (ok=%d  failed=%d)",
             out_root, ok_count, fail_count)


# ── Top-level worker — MUST be at module level for Windows pickling ──────────
def _preprocess_worker(
    inp_str: str,
    outp_str: str,
    is_mri: bool,
    target: tuple,
    mni_str: Optional[str],
    skip_if_exists: bool,
) -> bool:
    """
    Called by ProcessPoolExecutor workers.
    Must be a top-level function (not a closure) so Python can pickle it on Windows.
    Each worker reloads the MNI template from disk — sitk.Image is not picklable.
    """
    tmpl = None
    if mni_str:
        try:
            tmpl = sitk.ReadImage(mni_str, sitk.sitkFloat32)
        except Exception as e:
            import logging
            logging.getLogger(__name__).error(
                "Worker: failed to load MNI template: %s", e)
    return preprocess_volume(
        Path(inp_str), Path(outp_str), is_mri, target, tmpl, skip_if_exists
    )


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="MRI/PET preprocessing pipeline"
    )
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument("--out_root",     type=Path, required=True)
    parser.add_argument("--target_size",  type=int,  default=128,
                        help="Output voxel cube size (default 128)")
    parser.add_argument("--mni_template", type=Path, default=None,
                        help="Path to MNI152_T1_1mm.nii.gz")
    parser.add_argument("--n_jobs",       type=int,  default=1,
                        help="Parallel workers. Use 1 if Windows causes issues.")
    parser.add_argument("--no_skip",      action="store_true",
                        help="Re-process even if output already exists")
    args = parser.parse_args()

    # Windows multiprocessing requires this guard
    import multiprocessing
    multiprocessing.freeze_support()

    run_dataset_preprocessing(
        dataset_root=args.dataset_root,
        out_root=args.out_root,
        target_size=args.target_size,
        mni_template_path=args.mni_template,
        n_jobs=args.n_jobs,
        skip_if_exists=not args.no_skip,
    )


if __name__ == "__main__":
    main()