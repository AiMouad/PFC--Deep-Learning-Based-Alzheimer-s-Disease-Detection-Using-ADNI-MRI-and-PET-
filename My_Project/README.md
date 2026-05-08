# Alzheimer's Disease Detection — 3D Deep Learning Pipeline
### Final Year Project (PFC) — 2026

---

## Abstract

This project presents a complete end-to-end deep learning pipeline for automated classification of Alzheimer's Disease (AD) and its prodromal stages using 3D volumetric brain scans from the **ADNI (Alzheimer's Disease Neuroimaging Initiative)** dataset. Two imaging modalities are investigated independently:

- **MRI (T1-weighted)** — structural morphological information (by Student)
- **FDG-PET** — brain glucose metabolic activity (by Friend)

Both pipelines classify subjects into **4 diagnostic categories**: AD, EMCI (Early MCI), LMCI (Late MCI), and CN (Cognitively Normal) using 3D Convolutional Neural Networks based on ResNet architectures.

---

## Results Summary

| Metric              | MRI Model (ResNet-34)   | PET Model (ResNet3D v6)  |
|---------------------|------------------------|--------------------------|
| Architecture        | 3D ResNet-34           | 3D ResNet + SE Blocks    |
| Pretraining         | MedicalNet (23 datasets)| None (from scratch)     |
| Parameters          | 63.5 M                 | 2.1 M                    |
| Best Val Accuracy   | **79.09%** (ep 249)    | 43.22% (ep 19)           |
| Test Accuracy       | 45.33%                 | 40.77%                   |
| Test Macro-F1       | 0.270                  | **0.278**                |
| Test AUC (macro)    | 0.618                  | 0.592                    |
| Best class (F1)     | CN → 0.691             | CN → 0.618               |
| Worst class (F1)    | LMCI → 0.000           | EMCI → 0.107             |

---

## Project Structure

```
alzheimer_pipeline/
│
├── dataset_loading/
│   ├── dataset_organizer.py      # ADNI CSV → structured Train/Val/Test folders
│   ├── dataset.py                # PyTorch Dataset with augmentation & modality mask
│   ├── mrifin.csv                # MRI metadata (Subject ID, Diagnosis, Series, Date)
│   └── pet_fdg.csv               # PET metadata
│
├── preprocessing/
│   ├── preprocessing.py          # Full 6-step pipeline (SimpleITK)
│   ├── step1_n4_bias.py          # N4 Bias Field Correction
│   ├── step2_registration.py     # MNI152 affine registration
│   ├── step3_skull_strip.py      # Skull stripping (Otsu / threshold)
│   ├── step4_crop.py             # Brain crop + 5-voxel margin
│   ├── step5_normalize.py        # Z-score normalisation (brain voxels)
│   ├── step6_resize.py           # Trilinear resize to 128³
│   ├── run_all.py                # Run all 6 steps in sequence
│   ├── MNI152_T1_1mm.nii.gz      # Standard template (182×218×182)
│   └── run stp by step .txt      # CLI run instructions
│
├── model_training/
│   ├── top-result-acc79-300epoch_mixup.ipynb   # MRI training (best result)
│   ├── notebookresnet34_v5.ipynb               # Offline augmentation + earlier runs
│   └── 3D_Cnn_PET.ipynb                        # PET training
│
├── Balaced_Train_MRI.tar.gz      # Balanced MRI train set (post offline-aug)
│
└── My_Project/                   # Presentation web app (this folder)
    ├── index.html
    ├── App.jsx
    ├── styles/main.css
    ├── data/project_data.js
    ├── components/
    │   ├── Nav.jsx
    │   ├── ConfusionMatrix.jsx
    │   ├── MetricCard.jsx
    │   ├── PipelineStep.jsx
    │   ├── ComparisonTable.jsx
    │   └── BarChart.jsx
    └── pages/
        ├── Home.jsx
        ├── Pipeline.jsx
        ├── Models.jsx
        ├── Results.jsx
        └── Comparison.jsx
```

---

## 1. Data Organisation

### Dataset Source
- **ADNI** (Alzheimer's Disease Neuroimaging Initiative) — `ida.loni.usc.edu`
- Provided as NIfTI (`.nii.gz`) files after DICOM conversion via `dcm2niix`

### MRI Matching Strategy
The MRI CSV (`mrifin.csv`) cannot be matched by Subject ID alone — one subject may have multiple T1 scans per session.

**Strategy:** Parse the `dcm2niix` JSON sidecar for each `.nii.gz` file, extract `SeriesDescription` and acquisition date, then match against the CSV.

**Filter:** Only `MPRAGE`, `IR-SPGR`, and `IR-FSPGR` sequences are accepted. Field maps, scout scans, and localiser images are rejected.

### PET Matching Strategy
PET filenames embed the Subject ID directly (format: `NNN_S_NNNN`). A regex match against `pet_fdg.csv` assigns the diagnosis label.

**4D → 3D:** Multi-frame PET volumes are collapsed to 3D by averaging along the time axis.

### Patient-Level Split (Critical)
```
Train: 70% · Validation: 15% · Test: 15%  |  Seed: 42
```

> **Key guarantee:** All scans from the same patient are assigned to the **same** split. No subject appears in both Train and Test — this prevents anatomy-based data leakage.

Stratified by class to maintain proportional representation across all splits.

---

## 2. Preprocessing Pipeline (6 Steps)

All steps implemented with **SimpleITK** in `preprocessing.py`. Run via:
```powershell
python preprocessing\run_all.py `
  --organised    "D:\dataset proj\dataset_organised" `
  --work_dir     "D:\dataset proj\preprocessing" `
  --final_out    "D:\dataset proj\dataset_preprocessed" `
  --mni_template "D:\dataset proj\MNI152_T1_1mm.nii.gz" `
  --target_size  128 `
  --n_jobs       1
```

### Step 1 — N4 Bias Field Correction *(MRI only)*
**What:** Removes low-frequency intensity inhomogeneities caused by scanner RF field non-uniformity.  
**Why:** Bias fields create artificial brightness gradients that can mislead CNNs into learning scanner artefacts instead of brain anatomy.  
**Config:** 4 fitting levels, 50 iterations/level. Otsu brain mask. **Skipped for PET** (SUV intensities must be preserved).

### Step 2 — MNI152 Affine Registration *(Both)*
**What:** Aligns each brain volume to the standard MNI152 template (182×218×182 voxels at 1mm isotropic).  
**Why:** Ensures that corresponding anatomical regions (e.g., hippocampus) occupy the same voxel coordinates across subjects — prerequisite for meaningful inter-subject comparison.  
**MRI:** Linear (trilinear) interpolation.  **PET:** B-spline interpolation (preserves SUV signal smoothness).  
**Optimizer:** Gradient Descent on Mattes Mutual Information (200 iterations, multi-resolution pyramid).

### Step 3 — Skull Stripping *(Both)*
**What:** Removes non-brain tissue (skull, scalp, dura, eyes).  
**Why:** The skull exhibits strong signal but contains no Alzheimer's-relevant information. Including it allows the model to learn spurious skull-based features.  
**MRI:** Otsu threshold → binary mask → largest connected component → morphological close (3 iter).  
**PET:** 5% of mean positive voxel value as threshold.

### Step 4 — Brain Crop + 5-Voxel Margin *(Both)*
**What:** Crops the volume to the tight bounding box of brain voxels + 5 voxel margin on all sides.  
**Why:** Reduces the proportion of empty (black) background voxels, improving computational efficiency and reducing the resize interpolation artefacts for subsequent steps.

### Step 5 — Z-Score Normalisation *(Both)*
**What:** Standardises voxel intensities to zero mean and unit variance, computed over brain voxels only.  
**Why:** Neural networks are sensitive to input scale. Without normalisation, large intensity differences across sites and scanners cause unstable gradients.  
**Formula:** `z = (v - μ_brain) / σ_brain`  
**Safety:** If `σ < 1e-8`, sets `σ = 1.0`. NaN/Inf guard applied (critical for PET).

### Step 6 — Resize to 128³ *(Both)*
**What:** Resamples all volumes to a fixed 128×128×128 voxel cube using trilinear interpolation.  
**Why:** PyTorch `DataLoader` requires all tensors in a batch to have identical shape.  
**Output:** `float32` NumPy array saved as `.nii.gz`.

---

## 3. Data Augmentation

### 3.1 Offline Augmentation (MRI only, pre-training)
Generates synthetic NIfTI files **on-disk** before training begins to balance the class distribution.

| Class | Before | After |
|-------|--------|-------|
| AD    | 104    | 244   |
| EMCI  | 125    | 244   |
| LMCI  | 94     | 244   |
| CN    | 244    | 244   |

**Technique:** `medical_safe_augment` — random rotation ±5° (axial plane) + translation ±2 voxels.  
Intentionally conservative: aggressive augmentation on brain volumes can destroy diagnostic features (e.g., hippocampal boundaries).

### 3.2 Online Augmentation — `Augment3D` (MRI, during training)

Applied **per-batch** in `dataset.py`. Spatial transforms applied **identically** to both MRI and PET channels to preserve inter-modal registration.

| Transform        | Probability | Parameters                  |
|-----------------|------------|------------------------------|
| Axial rotation   | 90%        | ±10°                        |
| Left-right flip  | 50%        | Lateral symmetry             |
| 3D translation   | 80%        | ±5% of each dimension        |
| Gaussian noise   | 70%        | σ ∈ U(0.01, 0.03) × std     |
| Contrast jitter  | 70%        | × U(0.85, 1.15)             |

### 3.3 PET Synthetic Augmentation (`SyntheticPETDataset`)

Generates `N_SYNTHETIC=5` augmented copies per minority-class sample using `StrongAugmentPET3D`:
- Rotation ±20° (all axes), random flips
- Gamma correction ∈ U(0.7, 1.4)
- Zoom ±10% (random crop + resize)

**Result:** Real 1,222 + Synthetic 3,720 = **4,942 training samples**.  
`WeightedRandomSampler` ensures balanced class representation per batch.

### 3.4 MixUp Regularisation (Both models)

```python
λ ~ Beta(α=0.4, α=0.4),  clipped so λ ≥ 0.5
x_mix = λ·xA + (1-λ)·xB
y_mix = λ·yA + (1-λ)·yB   # soft one-hot labels

L_mix = 0.7 × soft_CE(logits, y_mix) + 0.3 × soft_Focal(logits, y_mix)
```

**Why:** Forces the model to learn smooth, interpolatable decision boundaries rather than sharp, overconfident ones. Reduces spurious memorisation of individual volume quirks.  
**MRI:** Enabled from epoch 31 (Phase 2) — harmful before layer3/4 are unfrozen.

---

## 4. Model Architectures

### 4.1 MRI — 3D ResNet-34 (MedicalNet pretrained)

```
Input: [B, 1, 128, 128, 128]
Stem:    Conv3d(1→64, 7×7×7, stride=2) + BN + ReLU + MaxPool3d
Layer 1: 3 × BasicBlock3D(64→64)
Layer 2: 4 × BasicBlock3D(64→128, stride=2)
Layer 3: 6 × BasicBlock3D(128→256, stride=2)
Layer 4: 3 × BasicBlock3D(256→512, stride=2)
Head:    AdaptiveAvgPool3d(1) → Flatten → Dropout(0.5) → FC(512→4)
```

**Pretraining:** MedicalNet weights (pretrained on 23 medical imaging segmentation datasets).  
**Loaded:** 192 / 218 layers successfully transferred.

**Two-Phase Training:**
- **Phase 1 (ep 1–30):** Only FC head trained (2,052 params). Frozen backbone preserves MedicalNet features.
- **Phase 2 (ep 31–294):** `layer3` + `layer4` + `fc` unfrozen with differential LRs:
  - `layer3`: LR × 0.05 = 1.5e-5
  - `layer4`: LR × 0.20 = 6.0e-5
  - `fc`:     LR × 0.50 = 1.5e-4

### 4.2 PET — 3D ResNet v6 with SE Blocks (from scratch)

```
Input: [B, 1, 96, 96, 96]
Stem:    Conv3d(1→16, 7×7×7, stride=2) + BN + ReLU + MaxPool3d
Layers:  4 × [2 × ResBlock3D + SEBlock(reduction=8)] with stride=2
Head:    AdaptiveAvgPool3d(1) → Flatten → Dropout(0.5) → FC(128→4)
Parameters: 2,090,260
```

**SE Block:** Channel attention → `GlobalAvgPool → FC(C/8) → ReLU → FC(C) → Sigmoid → scale`  
Allows the model to up-weight diagnostically relevant feature maps.

---

## 5. Loss Functions

### Hybrid Loss (MRI)
```
L = 0.7 × CE(logits, y, label_smoothing=0.05)
  + 0.3 × FocalLoss(logits, y, γ=2.0, label_smoothing=0.05)
```
- **CrossEntropy:** Stable gradients, prevents extreme weight updates
- **FocalLoss (γ=2):** Penalises easy (CN) samples, emphasises hard AD/EMCI/LMCI
- **Label smoothing (0.05):** Prevents over-confident softmax outputs

### Class-Weighted FocalLoss (PET)
```python
weights = [0.891, 0.691, 0.958, 2.585]   # AD, EMCI, LMCI, CN
```
CN receives weight 2.585 (despite being the majority) to counteract the model's tendency to collapse to CN predictions.

---

## 6. Training Configuration

| Hyperparameter  | MRI                          | PET                      |
|-----------------|------------------------------|--------------------------|
| Optimizer       | Adam                         | AdamW                    |
| Learning Rate   | 3e-4 (Phase 1)               | 1e-4                     |
| Weight Decay    | 2e-4                         | 1e-3                     |
| Batch Size      | 6 × 2 GPUs × accum 4 = 24   | 4 × accum 4 = 16         |
| Epochs          | 300 (early stop ep 294)      | 40                       |
| Scheduler       | CosineAnnealingLR (T=300)    | Cosine warmup (5 ep)     |
| Early Stop      | Patience = 60                | Patience = 30            |
| Mixed Precision | ✅ torch.amp.autocast        | ✅                       |
| Dropout         | 0.5                          | 0.5                      |
| Gradient Clip   | 0.5                          | 1.0                      |
| Platform        | Kaggle (2× Tesla T4)         | Kaggle (Tesla T4)        |

---

## 7. Evaluation Metrics

| Metric     | Formula | Why Used |
|------------|---------|----------|
| Accuracy   | Correct / Total | Overall performance — easy to interpret |
| Macro F1   | Mean F1 per class | Fair evaluation when classes are imbalanced |
| AUC (OvR)  | Area under ROC curve | Measures discrimination ability independent of threshold |
| Confusion Matrix | True vs Predicted counts | Reveals which classes are confused with which |

---

## 8. Identified Weaknesses

1. **Large Val→Test Gap (MRI):** 79% → 45% — overfitting to validation checkpoint selection
2. **Class Collapse (PET):** CN dominance in early training despite FocalLoss
3. **EMCI/LMCI Confusion:** Near-identical structural/metabolic patterns make 4-class separation fundamentally hard
4. **Small Test Set:** MRI test n=75 — single misclassified patient changes F1 significantly
5. **No MRI+PET Fusion:** The dual-channel model was designed but never trained
6. **PET: No Pretraining:** Custom ResNet3D incompatible with MedicalNet weight shapes

---

## 9. Future Work

- **Multi-modal fusion** (MRI + PET joint input) — modality_mask already implemented in `dataset.py`
- **MedicalNet for PET** — requires using ResNet-10/18 with exact MedicalNet architecture
- **5-fold cross-validation** — for reliable metric estimation on small datasets
- **3-class simplification** (AD / MCI / CN) — clinically justified, expected large F1 gain
- **Two-stage training (PET)** — binary AD vs CN stage → 4-class fine-tune (code in Cell 14)
- **ADNI 2 / ADNI 3** — larger cohorts for better generalisation

---

## How to Run the Presentation

1. Open `My_Project/index.html` in any modern browser (Chrome, Firefox, Edge)
2. No build step or server required — runs entirely in the browser via CDN React
3. Navigate using the top bar: Home → Pipeline → Models → Results → Comparison

> **Note:** An internet connection is required on first load (CDN scripts: React 18, Babel).

---

## Dependencies

### Python Pipeline
```
SimpleITK >= 2.3      # Registration, skull stripping, resampling
nibabel >= 5.0        # NIfTI I/O
numpy >= 1.24         # Array operations
scipy >= 1.11         # Augmentation transforms
torch >= 2.0          # Deep learning
torchvision           # Transforms utilities
sklearn               # Class weights, metrics
pandas                # CSV handling
```

### Presentation App
- React 18 (CDN — no install)
- Babel Standalone (CDN — for JSX transform)
- No other dependencies

---

## Citation

If you use this pipeline, please cite ADNI:

> Data used in preparation of this article were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI) database (adni.loni.usc.edu). The ADNI was launched in 2003 as a public-private partnership, led by Principal Investigator Michael W. Weiner, MD.

---

*Final Year Project — PFC 2026 | Alzheimer's Disease Detection using 3D Deep Learning*
