"""
dataset.py  —  dataset_loading\dataset.py
==========================================
PyTorch Dataset for 4-class Alzheimer's classification (AD / EMCI / LMCI / CN).

Design decisions
----------------
• Each patient yields a 2-channel tensor  [MRI, PET]  shape (2, D, H, W).
• MISSING MODALITY → zero tensor of the same shape (no GAN, no synthesis).
• A modality_mask tensor [mri_present, pet_present] travels with every sample
  so the model can optionally learn to weight channels by availability.
• Augmentation applied ONLY to the Train split, and the SAME random transform
  is applied to MRI and PET simultaneously so they stay spatially aligned.
• Val and Test splits are NEVER augmented.

Expected folder layout (output of dataset_organizer + preprocessing)
----------------------------------------------------------------------
dataset_preprocessed/
  Train/
    AD/
      002_S_0413/
        MRI/  *.nii.gz   (may be absent)
        PET/  *.nii.gz   (may be absent)
      ...
    EMCI/  LMCI/  CN/
  Validation/
    AD/ ...
  Test/
    AD/ ...

Usage
-----
  from dataset import build_dataloaders, CLASSES
  train_loader, val_loader, test_loader, train_ds = build_dataloaders(
      dataset_root = Path("../../preprocessing/dataset_preprocessed"),
      batch_size   = 2,
      target_size  = 128,
      num_workers  = 0,      # 0 on Windows
  )
  vol, label, mask, meta = next(iter(train_loader))
  # vol  : (B, 2, 128, 128, 128)   float32
  # label: (B,)                    int64
  # mask : (B, 2)                  float32  [mri_ok, pet_ok]
  # meta : list of dicts
"""

import logging
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import SimpleITK as sitk
from scipy.ndimage import rotate, shift
from scipy.ndimage import zoom as nd_zoom

log = logging.getLogger(__name__)

CLASSES   = ["AD", "EMCI", "LMCI", "CN"]
CLASS2IDX = {c: i for i, c in enumerate(CLASSES)}
SPLITS    = ["Train", "Validation", "Test"]


# ─────────────────────────────────────────────────────────────────────────────
# NIfTI loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_nifti(path: Path) -> np.ndarray:
    """
    Load a NIfTI file → float32 (D, H, W).

    Handles 4D ADNI PET scans (multiple time frames) by mean-collapsing
    along the time axis.
    """
    img = sitk.ReadImage(str(path), sitk.sitkFloat32)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)   # (D,H,W) or (T,D,H,W)
    if arr.ndim == 4:
        arr = arr.mean(axis=0)
    return arr


def _resize(arr: np.ndarray, target: int) -> np.ndarray:
    """Trilinear resize to (target, target, target)."""
    if arr.shape == (target, target, target):
        return arr
    factors = [target / s for s in arr.shape]
    return nd_zoom(arr, factors, order=1).astype(np.float32)


def _znorm(arr: np.ndarray) -> np.ndarray:
    """Z-score normalise. Safe against all-zero (missing) volumes."""
    mu, sigma = arr.mean(), arr.std()
    if sigma < 1e-8:
        return arr
    return ((arr - mu) / sigma).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Shared 3-D augmentation
# ─────────────────────────────────────────────────────────────────────────────

class Augment3D:
    """
    Applies the SAME spatial transform to every volume in the list, and then
    independent intensity transforms per channel.

    Spatial (applied identically to MRI + PET):
      • Random rotation   ±rot_deg  around the axial plane  (axes 1,2)
      • Left-right flip   with probability flip_prob
      • Random translation  ±translate_frac × voxel_dim
      • Random zoom       in [zoom_min, zoom_max]  (centre-crop / pad back)

    Intensity (applied independently per channel):
      • Gaussian noise    σ ~ U(0, noise_std_max) × channel_std
      • Contrast stretch  × factor ~ U(contrast_lo, contrast_hi)
    """

    def __init__(
        self,
        rot_deg:       float = 10.0,
        flip_prob:     float = 0.5,
        translate_frac: float = 0.05,
        zoom_min:      float = 0.9,
        zoom_max:      float = 1.1,
        noise_std_max: float = 0.05,
        contrast_lo:   float = 0.85,
        contrast_hi:   float = 1.15,
    ):
        self.rot_deg        = rot_deg
        self.flip_prob      = flip_prob
        self.translate_frac = translate_frac
        self.zoom_min       = zoom_min
        self.zoom_max       = zoom_max
        self.noise_std_max  = noise_std_max
        self.contrast_lo    = contrast_lo
        self.contrast_hi    = contrast_hi
        # No fixed seed — each DataLoader worker gets independent randomness
        self._rng = np.random.default_rng()

    def _crop_or_pad(self, arr: np.ndarray, target_shape: tuple) -> np.ndarray:
        """Centre-crop or zero-pad arr to exactly target_shape."""
        out = np.zeros(target_shape, dtype=arr.dtype)
        slices_src, slices_dst = [], []
        for s_a, s_t in zip(arr.shape, target_shape):
            if s_a >= s_t:
                start = (s_a - s_t) // 2
                slices_src.append(slice(start, start + s_t))
                slices_dst.append(slice(0, s_t))
            else:
                pad = (s_t - s_a) // 2
                slices_src.append(slice(0, s_a))
                slices_dst.append(slice(pad, pad + s_a))
        out[tuple(slices_dst)] = arr[tuple(slices_src)]
        return out

    def __call__(
        self,
        volumes: List[np.ndarray],   # list of (D, H, W) float32 arrays
        masks: List[bool],           # True = real data, False = zero-filled
    ) -> List[np.ndarray]:
        """
        Parameters
        ----------
        volumes : [mri_arr, pet_arr]  each (D, H, W) float32
        masks   : [mri_present, pet_present]
                  Zero-filled channels are carried through spatial transforms
                  (they stay zero) but skip intensity augmentation.

        Returns
        -------
        Augmented list of (D, H, W) arrays in the same order.
        """
        D, H, W = volumes[0].shape

        # ── 1. Rotation (same angle for all channels) ──────────────────────
        angle = self._rng.uniform(-self.rot_deg, self.rot_deg)
        volumes = [
            rotate(v, angle, axes=(1, 2), reshape=False, order=1, mode="nearest")
            for v in volumes
        ]

        # ── 2. Left-right flip ─────────────────────────────────────────────
        if self._rng.random() < self.flip_prob:
            volumes = [v[:, :, ::-1].copy() for v in volumes]

        # ── 3. Translation ─────────────────────────────────────────────────
        max_shift = np.array([D, H, W]) * self.translate_frac
        shifts    = self._rng.uniform(-max_shift, max_shift)
        volumes   = [shift(v, shifts, order=1, mode="nearest") for v in volumes]

        # ── 4. Zoom (same factor, crop/pad back to original shape) ─────────
        factor = self._rng.uniform(self.zoom_min, self.zoom_max)
        if abs(factor - 1.0) > 0.01:
            volumes = [
                self._crop_or_pad(
                    nd_zoom(v, factor, order=1),
                    (D, H, W)
                )
                for v in volumes
            ]

        # ── 5. Per-channel intensity augmentation (real channels only) ─────
        result = []
        for v, present in zip(volumes, masks):
            if present:
                # Gaussian noise
                noise_sigma = self._rng.uniform(0, self.noise_std_max) * (v.std() + 1e-8)
                v = v + self._rng.standard_normal(v.shape).astype(np.float32) * noise_sigma
                # Contrast adjustment
                v = v * self._rng.uniform(self.contrast_lo, self.contrast_hi)
            result.append(v.astype(np.float32))

        return result


# ─────────────────────────────────────────────────────────────────────────────
# Find modality files
# ─────────────────────────────────────────────────────────────────────────────

def _find_niftis(mod_dir: Path) -> List[Path]:
    if not mod_dir.exists():
        return []
    files = sorted(mod_dir.glob("*.nii.gz")) + sorted(mod_dir.glob("*.nii"))
    # Prefer real scans over any synthetic leftovers
    real = [f for f in files if not f.name.startswith("synthetic_")]
    return real if real else files


def _pick_best(files: List[Path]) -> Optional[Path]:
    return files[0] if files else None


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class AlzheimerDataset(Dataset):
    """
    Returns
    -------
    volume        : torch.FloatTensor   (2, D, H, W)
                    channel 0 = MRI,  channel 1 = PET
                    missing channel is ALL ZEROS
    label         : torch.LongTensor   scalar
    modality_mask : torch.FloatTensor  (2,)
                    [1.0, 1.0] both present
                    [1.0, 0.0] MRI only
                    [0.0, 1.0] PET only
                    [0.0, 0.0] neither  (should not happen after preprocessing)
    meta          : dict  {patient_id, split, class, mri_path, pet_path,
                           mri_present, pet_present}
    """

    def __init__(
        self,
        dataset_root: Path,
        split: str,
        target_size:  int  = 128,
        augment:      bool = False,
    ):
        assert split in SPLITS, f"split must be one of {SPLITS}"
        self.dataset_root = Path(dataset_root)
        self.split        = split
        self.target_size  = target_size
        self.augment      = augment
        self._aug         = Augment3D() if augment else None
        self.samples: List[Dict] = []
        self._build_index()

    # ── index builder ─────────────────────────────────────────────────────────

    def _build_index(self) -> None:
        split_dir = self.dataset_root / self.split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split folder not found: {split_dir}\n"
                f"Make sure --dataset_root points to the folder that "
                f"contains Train/ Validation/ Test/ sub-folders."
            )

        for cls in CLASSES:
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                log.warning("Class folder missing: %s", cls_dir)
                continue
            for patient_dir in sorted(cls_dir.iterdir()):
                if not patient_dir.is_dir():
                    continue

                mri_files = _find_niftis(patient_dir / "MRI")
                pet_files = _find_niftis(patient_dir / "PET")

                mri_path = _pick_best(mri_files)
                pet_path = _pick_best(pet_files)

                self.samples.append({
                    "patient_id":   patient_dir.name,
                    "split":        self.split,
                    "class":        cls,
                    "label":        CLASS2IDX[cls],
                    "mri_path":     str(mri_path) if mri_path is not None else None,
                    "pet_path":     str(pet_path) if pet_path is not None else None,
                    "mri_present":  mri_path is not None,
                    "pet_present":  pet_path is not None,
                })

        # Summary log
        n_both = sum(1 for s in self.samples if s["mri_present"] and s["pet_present"])
        n_mri  = sum(1 for s in self.samples if s["mri_present"] and not s["pet_present"])
        n_pet  = sum(1 for s in self.samples if not s["mri_present"] and s["pet_present"])
        n_none = sum(1 for s in self.samples if not s["mri_present"] and not s["pet_present"])
        log.info(
            "Split=%-12s  total=%d  both=%d  MRI-only=%d  PET-only=%d  neither=%d",
            self.split, len(self.samples), n_both, n_mri, n_pet, n_none,
        )
        if n_none > 0:
            log.warning(
                "%d patients in %s have NEITHER modality — they will output "
                "all-zero volumes.", n_none, self.split,
            )

    # ── volume loader ─────────────────────────────────────────────────────────

    def _load(self, path: Optional[Path]) -> Tuple[np.ndarray, bool]:
        """
        Load and resize a volume, or return zeros + present=False.
        """
        if path is None:
            zeros = np.zeros(
                (self.target_size, self.target_size, self.target_size),
                dtype=np.float32,
            )
            return zeros, False
        try:
            arr = _load_nifti(path)
            arr = _resize(arr, self.target_size)
            arr = _znorm(arr)
            return arr, True
        except Exception as e:
            log.error("Cannot load %s: %s — using zeros", path, e)
            zeros = np.zeros(
                (self.target_size, self.target_size, self.target_size),
                dtype=np.float32,
            )
            return zeros, False

    # ── __getitem__ ───────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]

        mri_arr, mri_ok = self._load(s["mri_path"])
        pet_arr, pet_ok = self._load(s["pet_path"])

        # Augment train split only — same transform applied to both channels
        if self._aug is not None:
            mri_arr, pet_arr = self._aug(
                [mri_arr, pet_arr],
                masks=[mri_ok, pet_ok],
            )

        # Stack → (2, D, H, W)
        volume = torch.from_numpy(np.stack([mri_arr, pet_arr], axis=0))

        # Modality mask → (2,)  1.0 = real  0.0 = zero-filled
        modality_mask = torch.tensor(
            [float(mri_ok), float(pet_ok)], dtype=torch.float32
        )

        label = torch.tensor(s["label"], dtype=torch.long)

        return volume, label, modality_mask, s

    # ── class weights ─────────────────────────────────────────────────────────

    def class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights for CrossEntropyLoss."""
        counts = torch.zeros(len(CLASSES))
        for s in self.samples:
            counts[s["label"]] += 1
        w = counts.sum() / (len(CLASSES) * counts.clamp(min=1))
        return w


# ─────────────────────────────────────────────────────────────────────────────
# Custom collate function to handle None values
# ─────────────────────────────────────────────────────────────────────────────

def custom_collate_fn(batch):
    """
    Custom collate function that handles None values in metadata.
    """
    from torch.utils.data._utils.collate import default_collate
    
    # Separate the main tensors from metadata
    volumes = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    modality_masks = [item[2] for item in batch]
    metadatas = [item[3] for item in batch]
    
    # Use default collate for tensors
    volumes_tensor = default_collate(volumes)
    labels_tensor = default_collate(labels)
    modality_masks_tensor = default_collate(modality_masks)
    
    # Handle metadata with None values manually
    keys = metadatas[0].keys() if metadatas else []
    collated_metadata = {}
    for key in keys:
        values = [meta.get(key) for meta in metadatas]
        # Convert None to "None" string for consistency
        collated_metadata[key] = [v if v is not None else "None" for v in values]
    
    return volumes_tensor, labels_tensor, modality_masks_tensor, collated_metadata


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(
    dataset_root:  Path,
    batch_size:    int   = 4,
    target_size:   int   = 128,
    num_workers:   int   = 0,
    augment_train: bool  = True,
    seed:          int   = 42,
    # kept for backward-compat with train.py (ignored — no synthesis used)
    include_synthetic: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, AlzheimerDataset]:
    """
    Build Train / Validation / Test DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader, train_dataset
    (train_dataset exposes .class_weights() for loss rebalancing)

    Notes
    -----
    • Train loader uses WeightedRandomSampler for balanced class batches.
    • Val and Test loaders are sequential, no augmentation, no sampling tricks.
    • include_synthetic is accepted but ignored — missing modalities are
      handled by zero-filling inside __getitem__, not by synthesis.
    """
    train_ds = AlzheimerDataset(
        dataset_root, "Train",
        target_size=target_size,
        augment=augment_train,
    )
    val_ds = AlzheimerDataset(
        dataset_root, "Validation",
        target_size=target_size,
        augment=False,
    )
    test_ds = AlzheimerDataset(
        dataset_root, "Test",
        target_size=target_size,
        augment=False,
    )

    # Balanced sampler — every batch sees roughly equal class representation
    class_w = train_ds.class_weights()
    sample_weights = [class_w[s["label"]].item() for s in train_ds.samples]
    sampler = WeightedRandomSampler(
        weights    = sample_weights,
        num_samples= len(sample_weights),
        replacement= True,
        generator  = torch.Generator().manual_seed(seed),
    )

    pin = torch.cuda.is_available()
    pw  = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        sampler     = sampler,       # mutually exclusive with shuffle=True
        num_workers = num_workers,
        pin_memory  = pin,
        persistent_workers = pw,
        drop_last   = True,          # avoids 1-sample batches with BatchNorm
        collate_fn  = custom_collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = pin,
        persistent_workers = pw,
        collate_fn  = custom_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = pin,
        persistent_workers = pw,
        collate_fn  = custom_collate_fn,
    )

    return train_loader, val_loader, test_loader, train_ds


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check:  python dataset.py --dataset_root <path>
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_root", type=Path, required=True)
    p.add_argument("--target_size",  type=int, default=128)
    p.add_argument("--batch_size",   type=int, default=2)
    args = p.parse_args()

    tl, vl, testl, tds = build_dataloaders(
        args.dataset_root,
        batch_size  = args.batch_size,
        target_size = args.target_size,
        num_workers = 0,
    )
    print(f"\nTrain batches : {len(tl)}")
    print(f"Val   batches : {len(vl)}")
    print(f"Test  batches : {len(testl)}")
    print(f"Class weights : {tds.class_weights().tolist()}")

    vol, lbl, mask, meta = next(iter(tl))
    print(f"\nBatch shapes:")
    print(f"  volume        : {tuple(vol.shape)}   dtype={vol.dtype}")
    print(f"  label         : {tuple(lbl.shape)}   values={lbl.tolist()}")
    print(f"  modality_mask : {tuple(mask.shape)}  values={mask.tolist()}")
    print(f"  patients      : {[m['patient_id'] for m in meta]}")
    print(f"\nMRI channel — min={vol[:,0].min():.3f}  max={vol[:,0].max():.3f}")
    print(f"PET channel — min={vol[:,1].min():.3f}  max={vol[:,1].max():.3f}")
    print("\n[OK] dataset.py sanity check passed")
    