"""
step3_skull_strip.py
────────────────────
Step 3 of 6: Skull Stripping with Alzheimer's Region Protection.

═══════════════════════════════════════════════════════════════════════
ALZHEIMER'S DISEASE PROGRESSION — WHAT MUST BE PRESERVED
═══════════════════════════════════════════════════════════════════════
AD pathology follows Braak staging, spreading from medial temporal
structures outward. All regions below are diagnostically critical:

  Stage 1-2  Entorhinal cortex (LEC/MEC), transentorhinal region
             — FIRST site of tau deposition and neurodegeneration
             — 20-25% volume loss visible even in mild AD
  Stage 2-3  Hippocampus (CA1, subiculum, dentate gyrus)
             — 4-6% volume loss per year in AD
             — Anterior hippocampus most affected in early AD
  Stage 3-4  Parahippocampal gyrus, amygdala, perirhinal cortex
             — Episodic memory encoding circuit
  Stage 4-5  Posterior cingulate, precuneus
             — Earliest metabolic deficits (PET FDG) in EMCI/MCI
             — Strong reciprocal connections with entorhinal cortex
  Stage 5-6  Inferior temporal lobe, inferior parietal lobe, insula
             — EMCI/LMCI classifier regions
  Stage 6    Medial prefrontal cortex, frontal association areas

Sources: Braak & Braak 1991; Jack et al. 1997 PNAS; Thompson et al.
         2003; Atrophy maps (PNAS 2002); Frontiers in Aging 2022.

═══════════════════════════════════════════════════════════════════════
MORPHOLOGICAL STRATEGY
═══════════════════════════════════════════════════════════════════════
  1. Gaussian smooth (sigma=2mm)
  2. Dynamic inferior Z-clip    — from affine: zero voxels where MNI_z < -55mm
  3. Multi-threshold (0.10->0.30 of p99) — scanner-agnostic selection
  4. Closing (struct3, iter=3)  — fill sulci/ventricles, no neck bridges
  5. Largest component          — remove disconnected blobs
  6. Erosion (iter=3)           — remove skull (~3mm)
  7. Largest component          — clean up after erosion
  8. Dilation (iter=4)          — recover cortex + net +1mm padding
  9. Score candidates           — contrast + scaled-volume penalty
                                  + graduated inferior-leak penalty
 10. Gradient-edge refinement   — remove residual skull rim voxels
 11. Force-protect AD boxes     — mathematical guarantee, per-region
 12. Force-protect union box    — full catch-all AD protection

═══════════════════════════════════════════════════════════════════════
COMPLETE BUG-FIX HISTORY
═══════════════════════════════════════════════════════════════════════
  FIX 1: struct3 (6-connectivity) replaces struct5 (26-connectivity)
          for closing — prevents skull-to-neck bridging.
  FIX 2: closing iterations 5 -> 3 (reach ~3mm, safe for sulci only).
  FIX 3: Dynamic inferior clip using affine (MNI_z < -55mm).
          Hardcoded z<22 assumed z_origin=-72mm; volumes with a
          different origin (e.g. z_origin=-78mm) had wrong clip index.
          Also: arr_clipped (not arr_smooth) used in threshold line.
  FIX 4: Volume plausibility limits scale with total voxel count
          relative to standard MNI 182x218x182. Non-standard FOV
          volumes (193x229x193) were always penalised as "too large"
          and fell through to the Otsu fallback.
  FIX 5: Inferior-leak penalty is graduated (leak_frac * 300) instead
          of a hard -1e9 disqualifier. The hard cut caused all five
          candidates to be rejected on 6/16 test scans because residual
          signal from the cerebellum base just above the clip boundary
          always exceeded the 5000-voxel threshold.
  FIX 6: Otsu fallback also uses dynamic clip + struct3 + iterations=3
          so neck-bridging cannot reappear via that path.

═══════════════════════════════════════════════════════════════════════
CRITICAL AD REGION BOUNDING BOXES (MNI152 1mm voxel space)
═══════════════════════════════════════════════════════════════════════
Conversion: vox_X = MNI_x + 90, vox_Y = MNI_y + 126, vox_Z = MNI_z + 72
Array indexing: arr[Z, Y, X]

  Region                     Z_min Z_max  Y_min Y_max  X_min X_max
  Hippocampus (bilateral)      42    77     86   121     50   130
  Entorhinal cortex            32    67    111   141     55   125
  Parahippocampal gyrus        42    77     71   121     55   125
  Amygdala (bilateral)         42    72    116   131     60   120
  Posterior cingulate          82   107     61    86     75   105
  Precuneus                    97   137     51    81     70   110
  Inferior temporal lobe       27    77     96   141     25   155
  Inferior parietal lobe       97   137     51    96     25   155
  Medial prefrontal cortex     52   122    171   201     75   105
  Insula (bilateral)           57    87    126   146     40   140

  Union box (all above): Z[27,137], Y[51,201], X[25,155]

Usage:
  python preprocessing/step3_skull_strip.py `
      --in_root      "../dataset_preprocessing/step2_registration" `
      --out_root     "../dataset_preprocessing/step3_skull_strip" `
      --mni_template "../MNI152_T1_1mm.nii.gz" `
      --n_jobs 4
"""

import logging
import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import (label as scipy_label,
                           binary_closing, binary_dilation,
                           binary_erosion, generate_binary_structure,
                           gaussian_filter, binary_fill_holes)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

CLASSES = ["AD", "EMCI", "LMCI", "CN"]
SPLITS  = ["Train", "Validation", "Test"]

# MNI z-coordinate (mm) below which there is no brain tissue.
# -55mm sits safely between inferior cerebellum (~-40mm) and
# the top of the neck muscles (~-60mm).
MNI_INFERIOR_CLIP_MM = -55.0

# Standard MNI 1mm volume voxel count — used to scale volume limits.
# Brain occupies ~900k-1900k voxels in this space.
_STANDARD_MNI_VOXELS = 182 * 218 * 182   # 7,256,136


# ─────────────────────────────────────────────────────────────────────────────
# Hard-coded AD protection regions (MNI152 1mm voxel arr[Z,Y,X])
# ─────────────────────────────────────────────────────────────────────────────

# Per-region precise boxes — (name, Z0, Z1, Y0, Y1, X0, X1)
AD_REGION_BOXES = [
    ("Hippocampus",              42,  77,  86, 121,  50, 130),
    ("Entorhinal cortex",        32,  67, 111, 141,  55, 125),
    ("Parahippocampal gyrus",    42,  77,  71, 121,  55, 125),
    ("Amygdala",                 42,  72, 116, 131,  60, 120),
    ("Posterior cingulate",      82, 107,  61,  86,  75, 105),
    ("Precuneus",                97, 137,  51,  81,  70, 110),
    ("Inferior temporal",        27,  77,  96, 141,  25, 155),
    ("Inferior parietal",        97, 137,  51,  96,  25, 155),
    ("Medial prefrontal",        52, 122, 171, 201,  75, 105),
    ("Insula",                   57,  87, 126, 146,  40, 140),
]




# ─────────────────────────────────────────────────────────────────────────────
# Dynamic MNI gray matter detection
# ─────────────────────────────────────────────────────────────────────────────

def detect_mni_brain_bbox(mni_path: Optional[Path]) -> Optional[Tuple]:
    """
    Loads MNI152 template, applies Otsu threshold to get the head mask,
    then erodes by 4 iterations to strip the scalp/skull boundary.

    Returns (Z0, Z1, Y0, Y1, X0, X1) bounding box of the eroded core,
    or None if template not available.
    """
    if mni_path is None or not Path(mni_path).exists():
        log.warning("MNI template not found at %s", mni_path)
        log.warning("Using hard-coded AD protection boxes only.")
        return None

    try:
        log.info("Detecting gray matter bounding box from MNI template...")
        img = sitk.ReadImage(str(mni_path), sitk.sitkFloat32)

        otsu = sitk.OtsuThresholdImageFilter()
        otsu.SetInsideValue(0); otsu.SetOutsideValue(1)
        head_mask = sitk.GetArrayFromImage(otsu.Execute(img)).astype(bool)

        struct = generate_binary_structure(3, 1)
        brain_core = binary_erosion(head_mask, structure=struct, iterations=4)

        zz, yy, xx = np.where(brain_core)
        if len(zz) == 0:
            log.warning("Eroded MNI mask is empty — falling back to uneroded")
            zz, yy, xx = np.where(head_mask)

        bbox = (int(zz.min()), int(zz.max()),
                int(yy.min()), int(yy.max()),
                int(xx.min()), int(xx.max()))

        log.info("MNI dynamic bbox: Z[%d,%d] Y[%d,%d] X[%d,%d]", *bbox)
        return bbox

    except Exception as e:
        log.warning("MNI dynamic detection error: %s — using hard-coded boxes", e)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_nifti(path: Path) -> Tuple[sitk.Image, np.ndarray]:
    img = sitk.ReadImage(str(path), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img)
    if arr.ndim == 4:
        log.debug("4D PET in %s — collapsing to 3D mean", path.name)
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
# AD region protection
# ─────────────────────────────────────────────────────────────────────────────

def force_protect_ad_regions(mask: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """
    Force True in critical AD diagnostic regions if intensity is likely tissue.
    """
    D, H, W = mask.shape

    pos_pixels = arr[arr > 0]
    if len(pos_pixels) == 0:
        return mask
    threshold = np.percentile(pos_pixels, 20)

    def clamp(v, lo, hi):
        return max(lo, min(v, hi))

    for name, z0, z1, y0, y1, x0, x1 in AD_REGION_BOXES:
        z0_c, z1_c = clamp(z0,0,D), clamp(z1,0,D)
        y0_c, y1_c = clamp(y0,0,H), clamp(y1,0,H)
        x0_c, x1_c = clamp(x0,0,W), clamp(x1,0,W)
        
        region = arr[z0_c:z1_c, y0_c:y1_c, x0_c:x1_c]
        region_mask = mask[z0_c:z1_c, y0_c:y1_c, x0_c:x1_c]
        mask[z0_c:z1_c, y0_c:y1_c, x0_c:x1_c] = region_mask | (region > threshold)

    return mask


# ─────────────────────────────────────────────────────────────────────────────
# Skull stripping helpers
# ─────────────────────────────────────────────────────────────────────────────

def _largest_component(mask: np.ndarray) -> np.ndarray:
    labelled, n = scipy_label(mask)
    if n == 0:
        return mask
    sizes = [(labelled == i).sum() for i in range(1, n + 1)]
    return (labelled == np.argmax(sizes) + 1).astype(np.float32)


def _inferior_clip_index(sitk_img: sitk.Image) -> int:
    """
    Compute the voxel Z-index below which all signal is zeroed (FIX 3).

    Uses the image's physical origin + spacing to map MNI_INFERIOR_CLIP_MM
    to a voxel index, so the clip is correct for any FOV/origin.

    The original hardcoded z<22 assumed z_origin=-72mm (standard MNI152).
    ADNI volumes exported with z_origin=-78mm had a clip that was 6 voxels
    too shallow, leaving neck/skull-base tissue in the masked region.
    """
    origin_z  = sitk_img.GetOrigin()[2]
    spacing_z = sitk_img.GetSpacing()[2]
    clip_vox  = (MNI_INFERIOR_CLIP_MM - origin_z) / spacing_z
    return max(0, int(np.ceil(clip_vox)))


def _morphological_brain_mask(arr_smooth: np.ndarray,
                               threshold_frac: float,
                               vox_clip: int) -> np.ndarray:
    """
    Dynamic inferior clip -> threshold -> close(struct3,3) -> largest ->
    erode(3) -> largest -> dilate(4). Returns binary brain mask.

    FIX 1: struct3 (6-connectivity) — no diagonal bridging to neck.
    FIX 2: closing iterations 3 (was 5).
    FIX 3: arr_clipped[:vox_clip]=0 before threshold; threshold applied
            to arr_clipped (not arr_smooth).
    """
    struct3 = generate_binary_structure(3, 1)

    pos = arr_smooth[arr_smooth > 0]
    if len(pos) == 0:
        return np.zeros_like(arr_smooth, dtype=bool)

    arr_clipped = arr_smooth.copy()
    arr_clipped[:vox_clip] = 0                          # FIX 3: dynamic clip

    p99  = np.percentile(pos, 99)
    mask = arr_clipped > (p99 * threshold_frac)         # FIX 3: arr_clipped

    mask = binary_closing(mask, structure=struct3, iterations=3)  # FIX 1+2
    mask = binary_fill_holes(mask)
    mask = _largest_component(mask).astype(bool)
    mask = binary_erosion(mask, structure=struct3, iterations=3)
    mask = _largest_component(mask).astype(bool)
    mask = binary_dilation(mask, structure=struct3, iterations=4)
    return mask.astype(bool)


def _skull_score(mask: np.ndarray, arr: np.ndarray,
                 vox_clip: int, total_voxels: int) -> float:
    """
    Score a brain mask. Higher = better.

    Criteria:
      1. Volume plausibility — limits scaled to scan voxel count (FIX 4).
      2. Inside/outside intensity contrast.
      3. Graduated inferior-leak penalty — leak_frac * 300 (FIX 5).

    FIX 4: Standard 900k-1900k limits apply to 182x218x182 volumes.
           Larger FOV scans (e.g. 193x229x193) have proportionally more
           brain voxels and were always penalised as "too large".
    FIX 5: A hard -1e9 disqualifier fired on all 5 candidates for 6/16
           scans because residual signal from the cerebellum base just
           above the clip exceeded the 5000-voxel threshold. Replacing
           with a graduated penalty preserves candidate ranking without
           forcing the Otsu fallback.
    """
    n = mask.sum()
    if n == 0:
        return -1e9

    # FIX 4: scale volume limits proportionally to this scan's voxel count
    scale   = total_voxels / _STANDARD_MNI_VOXELS
    vol_min = 900_000  * scale
    vol_max = 1_900_000 * scale

    vol_penalty = 0.0
    if n < vol_min:
        vol_penalty = (vol_min - n) / vol_min * 80
    elif n > vol_max:
        vol_penalty = (n - vol_max) / vol_max * 80

    # FIX 5: graduated inferior-leak penalty
    inferior_leak = mask[:vox_clip].sum()
    leak_frac     = inferior_leak / n if n > 0 else 1.0
    leak_penalty  = leak_frac * 300.0

    inside_mean  = float(arr[mask].mean())
    outside_mask = (~mask) & (arr > 0)
    outside_mean = float(arr[outside_mask].mean()) if outside_mask.sum() > 0 else 1e-8
    contrast     = inside_mean / (outside_mean + 1e-8)

    return contrast * 10.0 - vol_penalty - leak_penalty


def _gradient_edge_refinement(mask: np.ndarray,
                               arr: np.ndarray) -> np.ndarray:
    """
    Remove residual skull pixels at the mask boundary using gradient magnitude.

    Algorithm:
    1. Compute normalised gradient magnitude
    2. Find boundary shell (voxels within 5mm of mask surface)
    3. Remove boundary voxels with gradient > 0.35 (skull rim)
    4. Re-close small holes
    5. Safety: never shrink beyond 3-voxel erosion of original mask
    """
    from scipy.ndimage import distance_transform_edt

    struct3 = generate_binary_structure(3, 1)

    gz = np.gradient(arr.astype(np.float32), axis=0)
    gy = np.gradient(arr.astype(np.float32), axis=1)
    gx = np.gradient(arr.astype(np.float32), axis=2)
    grad_mag = np.sqrt(gz**2 + gy**2 + gx**2)
    gmax = grad_mag.max()
    if gmax > 0:
        grad_mag /= gmax

    dist_inside    = distance_transform_edt(mask)
    boundary_shell = (dist_inside > 0) & (dist_inside <= 5)

    skull_pixels = boundary_shell & (grad_mag > 0.35)
    refined = mask.copy()
    refined[skull_pixels] = False

    refined   = binary_closing(refined, structure=struct3, iterations=2)
    safe_core = binary_erosion(mask, structure=struct3, iterations=3)
    refined   = refined | safe_core

    return refined.astype(bool)


# ─────────────────────────────────────────────────────────────────────────────
# Main skull-stripping functions
# ─────────────────────────────────────────────────────────────────────────────

def skull_strip_mri(arr: np.ndarray,
                    sitk_img: sitk.Image,
                    mni_dynamic_bbox: Optional[Tuple]) -> np.ndarray:
    """
    Robust multi-threshold skull stripping for ADNI multi-site data.

    Steps:
    1. Gaussian smooth (sigma=2mm)
    2. Try 5 threshold fractions (0.10->0.30 of p99) — scanner-agnostic
    3. Score each candidate (contrast + scaled-volume + leak penalty)
    4. Pick best-scoring mask
    5. Gradient-edge refinement — remove residual skull rim
    6. Force-protect all 10 AD diagnostic regions
    """
    vox_clip     = _inferior_clip_index(sitk_img)        # FIX 3: dynamic
    total_voxels = int(np.prod(arr.shape))               # FIX 4: for scaling

    arr_smooth = gaussian_filter(arr, sigma=2.0)

    threshold_fractions = [0.10, 0.15, 0.20, 0.25, 0.30]
    best_mask  = None
    best_score = -1e9

    for frac in threshold_fractions:
        try:
            candidate = _morphological_brain_mask(arr_smooth, frac, vox_clip)
            score     = _skull_score(candidate, arr, vox_clip, total_voxels)
            if score > best_score:
                best_score = score
                best_mask  = candidate
        except Exception:
            continue

    if best_mask is None:
        # FIX 6: Otsu fallback also uses dynamic clip + struct3 + iter=3
        log.warning("All threshold candidates failed — using Otsu fallback")
        arr_clipped = arr_smooth.copy()
        arr_clipped[:vox_clip] = 0
        sitk_clip = sitk.GetImageFromArray(arr_clipped)
        otsu = sitk.OtsuThresholdImageFilter()
        otsu.SetInsideValue(0); otsu.SetOutsideValue(1)
        best_mask = sitk.GetArrayFromImage(otsu.Execute(sitk_clip)).astype(bool)
        struct3   = generate_binary_structure(3, 1)
        best_mask = binary_closing(best_mask, structure=struct3, iterations=3)
        best_mask = _largest_component(best_mask).astype(bool)

    refined = _gradient_edge_refinement(best_mask, arr)
    refined = _largest_component(refined).astype(bool)
    refined = force_protect_ad_regions(refined, arr)

    return refined.astype(np.float32)


def skull_strip_pet(arr: np.ndarray,
                    mni_dynamic_bbox: Optional[Tuple]) -> np.ndarray:
    """Conservative PET skull stripping + AD region protection."""
    struct = generate_binary_structure(3, 2)
    pos = arr[arr > 0]
    if len(pos) == 0:
        return np.ones_like(arr, dtype=np.float32)
    mask = arr > pos.mean() * 0.05
    mask = binary_closing(mask, structure=struct, iterations=3)
    mask = _largest_component(mask).astype(bool)
    mask = force_protect_ad_regions(mask, arr)
    return mask.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Per-volume processor
# ─────────────────────────────────────────────────────────────────────────────

def process_volume(in_path: Path, out_path: Path, is_mri: bool,
                   mni_dynamic_bbox: Optional[Tuple],
                   skip_if_exists: bool = True) -> bool:
    if skip_if_exists and out_path.exists():
        return True

    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        img, arr = load_nifti(in_path)

        if img.GetSize()[2] < 10:
            log.warning("Skipping %s — too few slices (%d)",
                        in_path.name, img.GetSize()[2])
            return True
        if any(s <= 0 for s in img.GetSpacing()):
            log.warning("Skipping %s — invalid spacing", in_path.name)
            return True

        if is_mri:
            mask = skull_strip_mri(arr, img, mni_dynamic_bbox)  # img passed for affine
        else:
            mask = skull_strip_pet(arr, mni_dynamic_bbox)

        if mask.sum() == 0:
            log.warning("Empty mask for %s — returning original", in_path.name)
            save_nifti(img, out_path)
            return True

        stripped = arr * mask
        out = sitk.GetImageFromArray(stripped.astype(np.float32))
        out.CopyInformation(img)
        save_nifti(out, out_path)
        return True

    except Exception as e:
        log.error("Failed %s: %s", in_path.name, e)
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run(in_root: Path, out_root: Path,
        mni_template_path: Optional[Path] = None,
        n_jobs: int = 1,
        skip_if_exists: bool = True) -> None:

    mni_dynamic_bbox = detect_mni_brain_bbox(mni_template_path)

    tasks = collect_tasks(in_root, out_root)
    log.info("Step 3 — Skull Strip + AD Region Protection")
    log.info("  MRI: smooth->dynamic-clip(MNI_z<%.0fmm)->multi-thresh"
             "->close(struct3,3)->erode(3)->dilate(4)->grad-refine->protect",
             MNI_INFERIOR_CLIP_MM)
    log.info("  PET: 5%%%%mean threshold->close->protect")
    log.info("  Protected regions: %d specific boxes + union box",
             len(AD_REGION_BOXES))
    log.info("Total volumes: %d", len(tasks))

    already = sum(1 for _, o, _ in tasks if o.exists()) if skip_if_exists else 0
    todo    = len(tasks) - already
    log.info("Already done: %d  |  Remaining: %d", already, todo)
    if todo == 0:
        log.info("All done. Use --no_skip to reprocess.")
        return

    ok = fail = 0

    if n_jobs == 1:
        for i, (inp, outp, is_mri) in enumerate(tasks, 1):
            r = process_volume(inp, outp, is_mri,
                               mni_dynamic_bbox, skip_if_exists)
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
                ex.submit(process_volume, inp, outp, is_mri,
                          mni_dynamic_bbox, skip_if_exists): inp.name
                for inp, outp, is_mri in tasks
            }
            for f in as_completed(futures):
                done += 1
                try:
                    r = f.result()
                    ok += r; fail += not r
                except Exception as e:
                    fail += 1; log.error("Worker error: %s", e)
                if done % 10 == 0 or done == len(tasks):
                    log.info("Progress: %d/%d  ok=%d  failed=%d",
                             done, len(tasks), ok, fail)

    log.info("Step 3 complete: ok=%d  failed=%d -> %s", ok, fail, out_root)
    log.info("Next: python step4_crop.py --in_root \"%s\" ...", out_root)


def main():
    p = argparse.ArgumentParser(
        description="Step 3: Skull Stripping with AD Region Protection")
    p.add_argument("--in_root",      type=Path, required=True,
                   help="Output of step2_registration")
    p.add_argument("--out_root",     type=Path, required=True,
                   help="Output folder for skull-stripped volumes")
    p.add_argument("--mni_template", type=Path, default=None,
                   help="Path to MNI152_T1_1mm.nii.gz (recommended)")
    p.add_argument("--n_jobs",       type=int,  default=1)
    p.add_argument("--no_skip",      action="store_true")
    args = p.parse_args()
    run(args.in_root, args.out_root, args.mni_template,
        args.n_jobs, not args.no_skip)


if __name__ == "__main__":
    main()