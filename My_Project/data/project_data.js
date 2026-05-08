// ============================================================
// PROJECT DATA — Extracted from real code & notebooks
// Alzheimer Detection PFC 2026
// ============================================================
window.PROJECT_DATA = {

  // ── PROJECT META ──────────────────────────────────────────
  meta: {
    title:      "Alzheimer's Disease Detection",
    subtitle:   "4-Class Brain Scan Classification using 3D Deep Learning",
    authors:    ["Student (MRI)", "Friend (PET)"],
    university: "Université / École",
    year:       2026,
    dataset:    "ADNI (Alzheimer's Disease Neuroimaging Initiative)",
    classes:    ["AD", "EMCI", "LMCI", "CN"],
    classNames: {
      AD:   "Alzheimer's Disease",
      EMCI: "Early Mild Cognitive Impairment",
      LMCI: "Late Mild Cognitive Impairment",
      CN:   "Cognitively Normal"
    }
  },

  // ── DATASET STATS ─────────────────────────────────────────
  datasetStats: {
    mri: {
      source:  "mrifin.csv",
      scanType:"T1-weighted MPRAGE / IR-SPGR (structural MRI)",
      linking: "Date + SeriesDescription from dcm2niix sidecar JSON",
      filter:  "Only MPRAGE / IR-SPGR / IR-FSPGR (field maps & scouts rejected)",
      format:  "NIfTI (.nii.gz)",
      size:    "7.2 GB (Balanced_Train_MRI.tar.gz)"
    },
    pet: {
      source:  "pet_fdg.csv",
      scanType:"FDG-PET (18F-Fluorodeoxyglucose)",
      linking: "Subject ID embedded in filename: NNN_S_NNNN",
      filter:  "4D frames collapsed to 3D mean (temporal averaging)",
      format:  "NIfTI (.nii.gz)",
      note:    "4D PET → 3D mean along time axis"
    },
    split: { train: 70, val: 15, test: 15, seed: 42 },
    splitNote: "Patient-level split: ALL scans of same patient → same split (no data leakage)",
    classDistMRI: { AD: 104, EMCI: 125, LMCI: 94, CN: 244 },
    classDistPET_train: { AD: 231, EMCI: 298, LMCI: 215, CN: 478 },
    afterAugMRI: { AD: 244, EMCI: 244, LMCI: 244, CN: 244 }
  },

  // ── PREPROCESSING STEPS ───────────────────────────────────
  preprocessingSteps: [
    {
      id: 1, icon: "🔬",
      title: "N4 Bias Field Correction",
      tag: "MRI only",
      desc: "Removes low-frequency intensity inhomogeneities caused by MRI scanner field variations. PET is skipped — it uses SUV intensity which should not be altered.",
      details: [
        "Algorithm: SimpleITK N4BiasFieldCorrectionImageFilter",
        "Fitting levels: 4 — Iterations per level: 50",
        "Otsu thresholding mask applied to focus correction on brain tissue",
        "Skipped for PET: SUV distribution must be preserved"
      ]
    },
    {
      id: 2, icon: "📐",
      title: "Registration to MNI152 Template",
      tag: "Both modalities",
      desc: "Aligns all brain volumes to the standard MNI152 space (182×218×182 at 1mm isotropic). Ensures spatial consistency across subjects for fair inter-subject comparison.",
      details: [
        "Method: Affine registration (12 DoF) — SimpleITK ImageRegistrationMethod",
        "Metric: Mattes Mutual Information (50 bins, 10% random sampling)",
        "Optimizer: Gradient Descent (lr=1.0, 200 iters, convergence 1e-6)",
        "Multi-resolution: Shrink [4,2,1], Smooth [2,1,0]mm",
        "MRI: Linear interpolation (preserves tissue boundaries)",
        "PET: B-spline interpolation (preserves SUV smoothness)",
        "Template: MNI152_T1_1mm.nii.gz (standard 182×218×182)"
      ]
    },
    {
      id: 3, icon: "💀",
      title: "Skull Stripping",
      tag: "Both modalities",
      desc: "Removes non-brain tissue (skull, scalp, eyes). Essential to prevent the model from using bone or skin patterns that are irrelevant to Alzheimer's pathology.",
      details: [
        "MRI: Otsu threshold → binary mask → largest connected component",
        "PET: 5% of mean positive voxels threshold (NOT 20% — too aggressive)",
        "Morphological closing (3 iterations, 3D structure) to fill holes",
        "Prevents skull features from confusing the classifier"
      ]
    },
    {
      id: 4, icon: "✂️",
      title: "Brain Crop + Margin",
      tag: "Both modalities",
      desc: "Crops the volume to the tight bounding box of brain voxels plus a 5-voxel margin. Reduces wasted computation on black background and standardises volume content.",
      details: [
        "Finds min/max of nonzero voxels in all 3 axes",
        "Adds 5-voxel margin on all sides",
        "Adjusts NIfTI origin to maintain world-space accuracy",
        "Reduces volume size before resize → less interpolation error"
      ]
    },
    {
      id: 5, icon: "📊",
      title: "Intensity Normalisation (Z-Score)",
      tag: "Both modalities",
      desc: "Standardises voxel intensities to zero mean, unit variance over brain voxels. Required for stable neural network training — prevents gradient explosion from large intensity ranges.",
      details: [
        "Computed over non-zero voxels only (inside brain mask)",
        "Z-score: (v - μ) / σ where μ,σ from brain voxels",
        "Safe guard: σ < 1e-8 → std set to 1.0 to avoid division by zero",
        "PET: NaN/Inf guard applied before normalisation"
      ]
    },
    {
      id: 6, icon: "📦",
      title: "Resize to 128³ voxels",
      tag: "Both modalities",
      desc: "Resamples all volumes to a fixed 128×128×128 cube. Required for batched training with PyTorch — all inputs must have identical dimensions.",
      details: [
        "Method: Trilinear interpolation (scipy.ndimage.zoom, order=1)",
        "Target: 128×128×128 float32",
        "PET in preprocessing: SimpleITK ResampleImageFilter",
        "Final output: Float32 NumPy array saved as NIfTI"
      ]
    }
  ],

  // ── AUGMENTATION ──────────────────────────────────────────
  augmentation: {
    offline: {
      title: "Offline Augmentation (Pre-training, MRI only)",
      who: "Performed by student on Kaggle before training",
      purpose: "Balance class distribution from {AD:104, EMCI:125, LMCI:94, CN:244} to 244 each",
      targets: { AD: 140, EMCI: 119, LMCI: 150, CN: 0 },
      result:  { AD: 244, EMCI: 244, LMCI: 244, CN: 244 },
      technique: "medical_safe_augment: rotation ±5° + shift ±2 voxels",
      code: `def medical_safe_augment(volume):
    # 1. Random small rotation between -5 and 5 degrees
    angle = random.uniform(-5, 5)
    aug_vol = rotate(volume, angle, axes=(1, 2),
                     reshape=False, order=1)
    # 2. Tiny shift (between -2 and 2 pixels)
    shift_val = [0, random.uniform(-2, 2),
                      random.uniform(-2, 2)]
    aug_vol = shift(aug_vol, shift_val, order=1)
    return aug_vol.astype(np.float32)`
    },
    online: {
      title: "Online Augmentation (During Training)",
      who: "Applied dynamically per-batch for MRI",
      purpose: "Generalisation — prevent overfitting, increase effective training set size",
      ops: [
        { name: "Rotation ±10°",    prob: "90%", axes: "Axial plane (H×W)" },
        { name: "Left-right flip",  prob: "50%", axes: "Lateral axis" },
        { name: "Translation ±5%",  prob: "80%", axes: "All 3 axes" },
        { name: "Gaussian noise",   prob: "70%", axes: "σ ∈ U(0.01, 0.03)×std" },
        { name: "Contrast jitter",  prob: "70%", axes: "×U(0.85, 1.15)" }
      ],
      note: "Applied IDENTICALLY to both MRI and PET channels to preserve spatial alignment"
    },
    pet: {
      title: "PET Synthetic Augmentation (In-training)",
      who: "Friend — used for minority class oversampling",
      strategies: [
        { name:"AugmentPET3D (Normal)",  desc:"Rotation ±15° (all axes), flip, ±5% jitter, Gaussian noise" },
        { name:"StrongAugmentPET3D",     desc:"Rotation ±20° + gamma correction U(0.7,1.4) + zoom ±10%" },
        { name:"SyntheticPETDataset",    desc:"N_SYNTHETIC=5 copies per minority sample with StrongAug" }
      ],
      result: "Real 1222 + Synthetic 3720 = 4942 training samples"
    },
    mixup: {
      title: "MixUp Augmentation",
      alpha: 0.4,
      startEpoch: 31,
      desc: "Linearly interpolates between two training samples: x_mix = λ·xA + (1-λ)·xB. Forces the model to learn smooth decision boundaries, reduces overconfidence.",
      formula: "λ ~ Beta(0.4, 0.4), clipped so λ ≥ 0.5",
      loss: "Soft cross-entropy on mixed one-hot targets",
      when: "Enabled from Phase 2 (epoch 31) when deeper layers are unfrozen — earlier it hurts convergence"
    }
  },

  // ── MRI MODEL ─────────────────────────────────────────────
  mriModel: {
    name: "3D ResNet-34 (MedicalNet pretrained)",
    arch: "resnet34",
    pretraining: "MedicalNet — pretrained on 23 medical imaging datasets",
    params: "63,471,684 (full) — 2,052 trainable in Phase 1",
    inputShape: "[B, 1, 128, 128, 128]",
    architecture: [
      { layer: "Stem",    desc: "Conv3d(1→64, 7×7×7, stride=2) + BN + ReLU + MaxPool3d" },
      { layer: "Layer 1", desc: "3 × BasicBlock3D(64→64)" },
      { layer: "Layer 2", desc: "4 × BasicBlock3D(64→128, stride=2)" },
      { layer: "Layer 3", desc: "6 × BasicBlock3D(128→256, stride=2)" },
      { layer: "Layer 4", desc: "3 × BasicBlock3D(256→512, stride=2)" },
      { layer: "Head",    desc: "AdaptiveAvgPool3d(1) → Dropout(0.5) → FC(512→4)" }
    ],
    training: {
      platform: "Kaggle (Tesla T4, 14.6 GB VRAM)",
      epochs: 300,
      batchSize: 6,
      gradAccum: 4,  // effective batch = 24
      optimizer: "Adam",
      lr: "3e-4",
      weightDecay: "2e-4",
      scheduler: "CosineAnnealingLR (T_max=300, eta_min=1e-8)",
      gradClip: 0.5,
      earlyStop: "Patience=60 epochs",
      mixed_precision: true,
      multiGPU: "DataParallel (2× T4 GPUs)",
      phase1: "Epochs 1–30: Only fc layer trained (2,052 params)",
      phase2: "Epoch 31+: layer3 + layer4 + fc unfrozen (59M params)",
      lrSchedulePhase2: "layer3: LR×0.05 | layer4: LR×0.2 | fc: LR×0.5"
    },
    loss: {
      name: "Hybrid: 70% CrossEntropy + 30% FocalLoss",
      labelSmoothing: 0.05,
      focalGamma: 2.0,
      formula: "L = 0.7·CE(logits,y) + 0.3·FL(logits,y)"
    },
    results: {
      bestEpoch: 249,
      bestValAcc: 0.7909,
      bestValF1: 0.7884,
      testAcc: 0.4533,
      testMacroF1: 0.2704,
      testAUC: 0.6175,
      perClass: {
        AD:   { prec: 0.2500, rec: 0.3333, f1: 0.2857, n: 12 },
        EMCI: { prec: 0.1429, rec: 0.0833, f1: 0.1053, n: 12 },
        LMCI: { prec: 0.0000, rec: 0.0000, f1: 0.0000, n: 15 },
        CN:   { prec: 0.6042, rec: 0.8056, f1: 0.6905, n: 36 }
      }
    },
    confMatrix: [
      [4,  2,  0,  6],
      [1,  1,  1,  9],
      [0,  0,  0, 15],
      [2,  2,  3, 29]
    ]
  },

  // ── PET MODEL ─────────────────────────────────────────────
  petModel: {
    name: "3D ResNet (Custom — ResNet3D v6 with SE blocks)",
    arch: "resnet3d_v6",
    params: "2,090,260",
    inputShape: "[B, 1, 96, 96, 96]",
    architecture: [
      { layer: "Stem",    desc: "Conv3d(1→16, 7×7×7, stride=2) + BN + ReLU + MaxPool3d" },
      { layer: "Layer 1", desc: "2 × ResBlock3D+SEBlock(16→16)" },
      { layer: "Layer 2", desc: "2 × ResBlock3D+SEBlock(16→32, stride=2)" },
      { layer: "Layer 3", desc: "2 × ResBlock3D+SEBlock(32→64, stride=2)" },
      { layer: "Layer 4", desc: "2 × ResBlock3D+SEBlock(64→128, stride=2)" },
      { layer: "Head",    desc: "AdaptiveAvgPool3d(1) → Flatten → Dropout(0.5) → FC(128→4)" }
    ],
    seBlock: "Squeeze-and-Excitation: channel attention with reduction ratio r=8",
    training: {
      platform: "Kaggle (Tesla T4, 14.6 GB VRAM)",
      epochs: 40,
      batchSize: 4,
      gradAccum: 4, // effective batch = 16
      optimizer: "AdamW",
      lr: "1e-4",
      weightDecay: "1e-3",
      scheduler: "Cosine warmup (5 warmup epochs)",
      gradClip: 1.0,
      earlyStop: "Patience=30",
      syntheticData: "N_SYNTHETIC=5 (StrongAugmentPET3D copies per minority sample)",
      tta: "Test-Time Augmentation: 4 flips averaged",
      thresholdCalib: "Grid search over [0.15,0.20,...,0.50]^4 to maximise macro-F1"
    },
    loss: {
      name: "FocalLoss (class-weighted)",
      labelSmoothing: 0.05,
      focalGamma: 2.0,
      classWeights: [0.891, 0.691, 0.958, 2.585],
      note: "sklearn balanced class_weight + WeightedRandomSampler"
    },
    results: {
      bestEpoch: 19,
      bestValAcc: 0.4322,
      testAcc: 0.4077,
      testMacroF1: 0.2781,
      testAUC: 0.5917,
      method: "Threshold calibration (best vs argmax)",
      perClass: {
        AD:   { prec: 0.2037, rec: 0.2245, f1: 0.2136, n: 49 },
        EMCI: { prec: 0.2500, rec: 0.0678, f1: 0.1067, n: 59 },
        LMCI: { prec: 0.2105, rec: 0.1481, f1: 0.1739, n: 54 },
        CN:   { prec: 0.5251, rec: 0.7520, f1: 0.6184, n: 125 }
      },
      collapse: "CN class dominance observed (97-99% early epochs) — due to class imbalance"
    },
    confMatrix: [
      [11, 3,  8, 27],
      [4,  4, 11, 40],
      [4,  5,  8, 37],
      [7,  2, 23, 93]
    ]
  },

  // ── COMPARISON TABLE ──────────────────────────────────────
  comparison: [
    { metric: "Modality",          mri: "T1w MRI (structural)",     pet: "FDG-PET (metabolic)" },
    { metric: "Architecture",      mri: "3D ResNet-34",             pet: "3D ResNet (SE blocks)" },
    { metric: "Parameters",        mri: "63.5 M",                   pet: "2.1 M" },
    { metric: "Input Resolution",  mri: "128³",                     pet: "96³" },
    { metric: "Pretraining",       mri: "MedicalNet (23 datasets)", pet: "None (from scratch)" },
    { metric: "Training Epochs",   mri: "300 (early stop ep 294)",  pet: "40" },
    { metric: "Optimizer",         mri: "Adam",                     pet: "AdamW" },
    { metric: "LR Schedule",       mri: "CosineAnnealing",          pet: "Cosine Warmup (5ep)" },
    { metric: "Loss Function",     mri: "70% CE + 30% Focal",       pet: "Focal (class-weighted)" },
    { metric: "Class Balancing",   mri: "Offline aug → 244 each",   pet: "StrongAug synthetic ×5" },
    { metric: "MixUp",             mri: "✅ α=0.4, from ep31",      pet: "✅ α=0.4" },
    { metric: "Best Val Accuracy", mri: "79.09%",                   pet: "43.22%",  highlight: "mri" },
    { metric: "Test Accuracy",     mri: "45.33%",                   pet: "40.77%" },
    { metric: "Test Macro-F1",     mri: "0.2704",                   pet: "0.2781" },
    { metric: "Test AUC (macro)",  mri: "0.6175",                   pet: "0.5917" },
    { metric: "Best Class (CN F1)",mri: "0.6905",                   pet: "0.6184" },
    { metric: "Worst Class",       mri: "LMCI (F1=0.00)",           pet: "EMCI (F1=0.11)" },
    { metric: "Val→Test Gap",      mri: "79% → 45% (overfitting)",  pet: "43% → 41% (stable)" }
  ],

  // ── WEAKNESSES & IMPROVEMENTS ─────────────────────────────
  weaknesses: [
    {
      title: "Large Val→Test Accuracy Gap (MRI)",
      severity: "high",
      desc: "MRI model achieved 79.09% on validation but only 45.33% on test — a ~34% drop. This indicates overfitting to the validation set distribution despite early stopping.",
      fix: "Use a held-out test set never seen during model selection. Apply stronger regularisation (higher dropout, L2 weight decay)."
    },
    {
      title: "Class Collapse (PET — CN dominance)",
      severity: "high",
      desc: "PET model predicted CN ~97-99% of predictions in early epochs. The class imbalance (CN=478 vs AD=231) caused the model to exploit the majority class.",
      fix: "Threshold calibration partially helped. Two-stage training (AD vs CN first) was available but not enabled. Consider SMOTE or stronger focal gamma."
    },
    {
      title: "LMCI / EMCI Confusion (Both Models)",
      severity: "high",
      desc: "Neither model could reliably distinguish EMCI from LMCI — their brain patterns overlap heavily. LMCI got F1=0.00 on MRI test. These two classes are on the same disease continuum.",
      fix: "Merge EMCI+LMCI into one MCI class (3-class problem). Or use longitudinal data to track progression."
    },
    {
      title: "Small Test Set",
      severity: "medium",
      desc: "MRI test set: only 75 samples (AD:12, EMCI:12, LMCI:15, CN:36). With 12 samples per class, a single misclassified patient changes F1 dramatically.",
      fix: "Use cross-validation over the full dataset. Increase dataset size or use data from other ADNI releases."
    },
    {
      title: "No Fusion of MRI+PET",
      severity: "medium",
      desc: "Both modalities were trained separately. The combined 2-channel model (defined in dataset.py) was never trained to completion.",
      fix: "Train the dual-channel model. Use modality_mask to handle missing modalities via attention gating."
    },
    {
      title: "PET: Trained from Scratch Without Pretraining",
      severity: "medium",
      desc: "The PET ResNet3D (2M params) had no pretrained weights. MedicalNet weights were loaded but not compatible with the custom architecture.",
      fix: "Use MedicalNet ResNet-10/18 architecture exactly to leverage pretrained weights for PET."
    }
  ]
};
