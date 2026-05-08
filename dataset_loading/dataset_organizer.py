"""
dataset_organizer.py
────────────────────
Organises YOUR specific ADNI NIfTI structure into the pipeline hierarchy.

YOUR input structure (dcm2niix output):
    dataset_nii/
      MRI/   ← flat folder
               MRI_(3.22)_ADNI3_Study_Hum_20200303111907_2_cHead_24.nii.gz
               MRI_(3.22)_ADNI3_Study_Hum_20200303111907_2_cHead_24.json
               ...
      PET/   ← flat folder
               002_S_2073_499060_1.nii.gz
               002_S_2073_499060_1.json
               ...

YOUR metadata files:
    mrifin.csv     columns: Image Data ID, Subject, Group, Sex, Age, Visit,
                            Modality, Description, Type, Acq Date, Format, Downloaded
    pet_fdg.csv    same columns

Output structure:
    dataset_organised/
      stats/
        modality_stats_before.csv   ← subject counts per class × modality
        split_manifest.csv          ← every file with subject/group/split
        ambiguous_mri.csv           ← MRI files matched to >1 subject (review manually)
        unmatched.csv               ← files that could not be linked to any subject
      Train/
        AD/   {subject_id}/  MRI/  *.nii.gz
                             PET/  *.nii.gz
        EMCI/ ...
        LMCI/ ...
        CN/   ...
      Validation/ ...
      Test/   ...

Linking strategy
────────────────
PET  → Subject ID is embedded in the filename:
         "002_S_2073_499060_1.nii.gz"  →  subject = "002_S_2073"
       Lookup Subject in pet_fdg.csv to get Group (diagnosis).

MRI  → Subject ID is NOT in the filename (dcm2niix used the protocol name).
       Use the .json sidecar that dcm2niix generates alongside every NIfTI:
         1. Extract date: filename contains a 14-digit timestamp (YYYYMMDDHHMMSS)
         2. Read SeriesDescription from the .json file
         3. Match date (YYYYMMDD) + SeriesDescription against
            mrifin.csv columns "Acq Date" + "Description"
       When multiple subjects share the same date+scan type (rare but possible),
       the first alphabetical match is used and the case is saved in
       ambiguous_mri.csv for your manual review.

Patient-level split
───────────────────
Subjects are split 70 / 15 / 15 (Train / Validation / Test) stratified by class.
ALL scans from the same patient always land in the same split — no data leakage.

Usage
─────
  # Dry run first (no files copied)
  python dataset_organizer.py ^
      --nii_root  "D:\\dataset proj\\dataset_nii" ^
      --mri_csv   "D:\\dataset proj\\mrifin.csv" ^
      --pet_csv   "D:\\dataset proj\\pet_fdg.csv" ^
      --out_root  "D:\\dataset proj\\dataset_organised" ^
      --dry_run

  # Real run
  python dataset_organizer.py ^
      --nii_root  "D:\\dataset proj\\dataset_nii" ^
      --mri_csv   "D:\\dataset proj\\mrifin.csv" ^
      --pet_csv   "D:\\dataset proj\\pet_fdg.csv" ^
      --out_root  "D:\\dataset proj\\dataset_organised" ^
      --seed      42 ^
      --n_workers 4
"""

import re
import csv
import json
import shutil
import logging
import argparse
import random
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

CLASSES      = ["AD", "EMCI", "LMCI", "CN"]
SPLITS       = ["Train", "Validation", "Test"]
SPLIT_RATIOS = (0.70, 0.15, 0.15)


# ─────────────────────────────────────────────────────────────────────────────
# 1. CSV loaders
# ─────────────────────────────────────────────────────────────────────────────

def _normalise_group(g: str) -> Optional[str]:
    g = str(g).strip().upper()
    if g == "AD":            return "AD"
    if g == "CN":            return "CN"
    if g == "EMCI":          return "EMCI"
    if g == "LMCI":          return "LMCI"
    if g in ("MCI", "SMC"): return "LMCI"
    return None


def load_mri_csv(csv_path: Path) -> pd.DataFrame:
    """
    Load mrifin.csv and return only STRUCTURAL MRI scans.

    FIX: ADNI mrifin.csv contains ALL MRI scan types including field maps,
    calibration scans, scout images, and structural T1w (MPRAGE/IR-SPGR).
    Only structural T1w scans should be used for classification.

    Accepted descriptions (case-insensitive):
      MPRAGE*, IR-SPGR*, IR-FSPGR*, Sagittal*MPRAGE*, Sag*SPGR*
    Rejected: Field Mapping, Calibration Scan, AAHead_Scout, ASSET Cal, etc.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().strip('"') for c in df.columns]

    df = df.rename(columns={
        "Subject":       "subject",
        "Group":         "group",
        "Description":   "description",
        "Acq Date":      "acq_date",
        "Image Data ID": "image_id",
    })
    df["group"]    = df["group"].apply(_normalise_group)
    df["acq_date"] = pd.to_datetime(df["acq_date"], errors="coerce")
    df["date_key"] = df["acq_date"].dt.strftime("%Y%m%d")

    # Keep only structural MRI (MPRAGE or IR-SPGR family)
    STRUCTURAL_KEYWORDS = ["MPRAGE", "IR-SPGR", "IR-FSPGR"]
    def _is_structural(desc: str) -> bool:
        d = str(desc).upper()
        return any(kw in d for kw in STRUCTURAL_KEYWORDS)

    before = len(df)
    df["description_raw"] = df["description"].str.strip()
    df = df[df["description_raw"].apply(_is_structural)].copy()
    df["description"] = df["description_raw"].str.strip().str.lower()
    df = df.dropna(subset=["group", "date_key"])

    log.info("MRI CSV: kept %d / %d rows (MPRAGE/IR-SPGR only), %d unique subjects",
             len(df), before, df["subject"].nunique())
    log.info("MRI classes: %s", df["group"].value_counts().to_dict())
    return df


def load_pet_csv(csv_path: Path) -> pd.DataFrame:
    """
    Load pet_fdg.csv and return a deduplicated subject → group mapping.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().strip('"') for c in df.columns]

    df = df.rename(columns={"Subject": "subject", "Group": "group"})
    df["group"] = df["group"].apply(_normalise_group)
    df = df.dropna(subset=["group"])

    # Deduplicate: same subject can appear multiple times (multiple visits)
    df = (df.groupby("subject")["group"]
            .agg(lambda x: x.mode().iloc[0])
            .reset_index())

    log.info("PET CSV: %d unique subjects, classes: %s",
             len(df), df["group"].value_counts().to_dict())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. MRI file → subject linking helpers
# ─────────────────────────────────────────────────────────────────────────────

# dcm2niix puts a 14-digit datetime in the filename: YYYYMMDDHHMMSS
_DATE_RE = re.compile(r'(\d{8})\d{6}')


def _stem(path: Path) -> str:
    """Filename without .nii.gz or .nii extension."""
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    return path.stem


def _date_from_mri_filename(stem: str) -> Optional[str]:
    """Extract YYYYMMDD from the 14-digit timestamp dcm2niix puts in the name."""
    m = _DATE_RE.search(stem)
    return m.group(1) if m else None


def _series_desc_from_json(json_path: Path) -> Optional[str]:
    """Read SeriesDescription from dcm2niix sidecar JSON (lowercase)."""
    try:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        val = data.get("SeriesDescription", "").strip().lower()
        return val or None
    except Exception:
        return None


def build_mri_lookup(
    mri_df: pd.DataFrame,
) -> Dict[Tuple[str, str], List[str]]:
    """
    Build lookup:  (date_key, description_lower) → [subject_id, ...]
    A list is used because multiple subjects can share the same
    date + scan type (ambiguous).
    """
    lookup: Dict[Tuple[str, str], List[str]] = {}
    for _, row in mri_df.iterrows():
        key = (row["date_key"], row["description"])
        lookup.setdefault(key, [])
        if row["subject"] not in lookup[key]:
            lookup[key].append(row["subject"])
    return lookup


# ─────────────────────────────────────────────────────────────────────────────
# 3. File scanners
# ─────────────────────────────────────────────────────────────────────────────

def scan_pet_files(
    pet_dir: Path,
    pet_df: pd.DataFrame,
) -> Tuple[List[Dict], List[Dict]]:
    """
    Match PET NIfTI files to subjects.
    PET filename pattern: {site}_S{subject}_{series}_{...}.nii.gz
    e.g. 002_S_2073_499060_1.nii.gz  →  subject = 002_S_2073
    """
    subj2group = dict(zip(pet_df["subject"], pet_df["group"]))
    # Pattern: NNN_S_NNNN at start of filename
    PET_ID_RE = re.compile(r'^(\d{3}_S_\d{4})')

    records, unmatched = [], []

    for nii in sorted(pet_dir.glob("*.nii*")):
        st = _stem(nii)
        m  = PET_ID_RE.match(st)
        if not m:
            unmatched.append({"file": str(nii),
                               "reason": "no NNN_S_NNNN pattern in filename"})
            continue

        subject = m.group(1)
        group   = subj2group.get(subject)
        if group is None:
            unmatched.append({"file": str(nii),
                               "reason": f"subject {subject} not found in pet_fdg.csv"})
            continue

        records.append({
            "file":      nii,
            "subject":   subject,
            "group":     group,
            "modality":  "PET",
            "ambiguous": False,
        })

    log.info("PET: matched %d / %d NIfTI files  (%d unmatched)",
             len(records), len(records) + len(unmatched), len(unmatched))
    return records, unmatched


def scan_mri_files(
    mri_dir: Path,
    mri_df: pd.DataFrame,
    mri_lookup: Dict,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Match MRI NIfTI files to subjects using date + SeriesDescription.

    FIX: Also rejects non-structural scan types (field maps, calibration,
    scouts) by checking SeriesDescription from the JSON sidecar against
    the structural keyword list before even attempting a CSV match.

    Returns (records, ambiguous_list, unmatched_list).
    """
    subj2group = dict(zip(mri_df["subject"], mri_df["group"]))

    # Keywords that identify structural T1w scans
    STRUCTURAL_KEYWORDS = ["mprage", "ir-spgr", "ir-fspgr"]
    # Keywords that definitely exclude a scan
    EXCLUDE_KEYWORDS = [
        "field map", "fieldmap", "calibration", "scout",
        "asset cal", "cal 8hr", "localizer", "localiser",
        "field_map", "axial field",
    ]

    records, ambiguous, unmatched = [], [], []

    for nii in sorted(mri_dir.glob("*.nii*")):
        st       = _stem(nii)
        date_key = _date_from_mri_filename(st)

        if date_key is None:
            unmatched.append({"file": str(nii),
                               "reason": "no 14-digit timestamp in filename"})
            continue

        # Read SeriesDescription from sidecar JSON
        json_path = nii.parent / (st + ".json")
        series_desc = _series_desc_from_json(json_path) if json_path.exists() else None

        # ── Filter: reject non-structural scans ───────────────────────────
        if series_desc is not None:
            sd_lower = series_desc.lower()
            # Reject explicit non-structural types
            if any(ex in sd_lower for ex in EXCLUDE_KEYWORDS):
                unmatched.append({
                    "file":        str(nii),
                    "date_key":    date_key,
                    "series_desc": series_desc,
                    "reason":      f"non-structural scan type rejected: {series_desc}",
                })
                continue
            # If it doesn't match any structural keyword either, skip it
            # (e.g. "Calibration Scan" doesn't contain field/cal but isn't structural)
            # We require at least one structural keyword OR a CSV match to proceed
            is_structural_by_name = any(kw in sd_lower for kw in STRUCTURAL_KEYWORDS)
        else:
            is_structural_by_name = False  # no JSON — rely on CSV match only

        # ── CSV lookup ────────────────────────────────────────────────────
        candidates = []
        if series_desc:
            candidates = mri_lookup.get((date_key, series_desc), [])

        # Fallback: date only
        if not candidates:
            for (dk, desc_key), subjects in mri_lookup.items():
                if dk == date_key:
                    # When using date-only fallback, require structural name
                    if is_structural_by_name or any(
                            kw in desc_key for kw in STRUCTURAL_KEYWORDS):
                        for s in subjects:
                            if s not in candidates:
                                candidates.append(s)

        if not candidates:
            reason = ("no structural match in mrifin.csv"
                      if not is_structural_by_name
                      else "no matching date in mrifin.csv")
            unmatched.append({
                "file":        str(nii),
                "date_key":    date_key,
                "series_desc": series_desc,
                "reason":      reason,
            })
            continue

        # Remove duplicates preserving order
        seen = set()
        unique = [s for s in candidates if not (s in seen or seen.add(s))]
        is_ambiguous = len(unique) > 1

        if is_ambiguous:
            ambiguous.append({
                "file":        str(nii),
                "date_key":    date_key,
                "series_desc": series_desc,
                "candidates":  " | ".join(unique),
                "auto_chosen": unique[0],
            })

        subject = unique[0]
        group   = subj2group.get(subject)
        if group is None:
            unmatched.append({"file": str(nii),
                               "reason": f"group missing for {subject}"})
            continue

        records.append({
            "file":      nii,
            "subject":   subject,
            "group":     group,
            "modality":  "MRI",
            "ambiguous": is_ambiguous,
        })

    log.info("MRI: matched %d / %d NIfTI files  (%d ambiguous, %d unmatched)",
             len(records), len(records) + len(unmatched),
             len(ambiguous), len(unmatched))
    return records, ambiguous, unmatched


# ─────────────────────────────────────────────────────────────────────────────
# 4. Patient-level split (stratified, no data leakage)
# ─────────────────────────────────────────────────────────────────────────────

def patient_level_split(
    records: List[Dict],
    ratios: Tuple[float, float, float] = SPLIT_RATIOS,
    seed: int = 42,
) -> List[Dict]:
    """
    Assign each UNIQUE SUBJECT to exactly one split.
    Every scan from the same subject always stays in the same split.
    Stratified by diagnosis class.
    """
    rng = random.Random(seed)

    # Collect unique subject → group
    subj_group: Dict[str, str] = {}
    for r in records:
        subj_group[r["subject"]] = r["group"]

    subject2split: Dict[str, str] = {}
    for dx in CLASSES:
        patients = sorted(s for s, g in subj_group.items() if g == dx)
        rng.shuffle(patients)
        n       = len(patients)
        n_train = int(n * ratios[0])
        n_val   = int(n * ratios[1])
        for s in patients[:n_train]:
            subject2split[s] = "Train"
        for s in patients[n_train: n_train + n_val]:
            subject2split[s] = "Validation"
        for s in patients[n_train + n_val:]:
            subject2split[s] = "Test"
        log.info("  %-5s → %d train / %d val / %d test  (%d total patients)",
                 dx, n_train, n_val, n - n_train - n_val, n)

    for r in records:
        r["split"] = subject2split.get(r["subject"], "Train")

    return records


# ─────────────────────────────────────────────────────────────────────────────
# 5. Modality statistics
# ─────────────────────────────────────────────────────────────────────────────

def write_modality_stats(records: List[Dict], out_path: Path) -> None:
    """
    Count per-class: subjects with both MRI+PET, MRI only, PET only.
    Writes CSV and prints a readable summary.
    """
    subj_mods:  Dict[str, set] = defaultdict(set)
    subj_group: Dict[str, str] = {}
    for r in records:
        subj_mods[r["subject"]].add(r["modality"])
        subj_group[r["subject"]] = r["group"]

    by_class = {dx: {"both": 0, "MRI_only": 0, "PET_only": 0} for dx in CLASSES}
    totals   = {"both": 0, "MRI_only": 0, "PET_only": 0}

    for subj, mods in subj_mods.items():
        dx = subj_group.get(subj)
        if not dx:
            continue
        has_mri = "MRI" in mods
        has_pet = "PET" in mods
        key = "both" if (has_mri and has_pet) else (
              "MRI_only" if has_mri else "PET_only")
        by_class[dx][key] += 1
        totals[key] += 1

    rows = []
    for dx in CLASSES:
        c = by_class[dx]
        rows.append({"class": dx, **c, "total": sum(c.values())})
    rows.append({"class": "TOTAL", **totals, "total": sum(totals.values())})

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # Print table to console
    log.info("─── Modality statistics (before synthesis) ───")
    log.info("  %-6s  %6s  %8s  %8s  %6s", "class", "both", "MRI_only", "PET_only", "total")
    for row in rows:
        log.info("  %-6s  %6d  %8d  %8d  %6d",
                 row["class"], row["both"], row["MRI_only"],
                 row["PET_only"], row["total"])
    log.info("Modality stats → %s", out_path)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Split manifest
# ─────────────────────────────────────────────────────────────────────────────

def write_split_manifest(records: List[Dict], out_path: Path) -> None:
    rows = []
    for r in records:
        rows.append({
            "subject":   r["subject"],
            "group":     r["group"],
            "split":     r["split"],
            "modality":  r["modality"],
            "ambiguous": r["ambiguous"],
            "file":      str(r["file"]),
        })
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    log.info("Split manifest → %s  (%d rows)", out_path, len(rows))


# ─────────────────────────────────────────────────────────────────────────────
# 7. File copy (parallel)
# ─────────────────────────────────────────────────────────────────────────────

def copy_files(
    records: List[Dict],
    out_root: Path,
    n_workers: int = 4,
    dry_run: bool = False,
) -> None:
    """
    Copy each NIfTI (and its .json sidecar if present) to:
      out_root / {split} / {group} / {subject_id} / {modality} / filename
    """
    def _copy(r: Dict) -> str:
        src: Path = r["file"]
        dst_dir = (out_root / r["split"] / r["group"] /
                   r["subject"] / r["modality"])
        dst_dir.mkdir(parents=True, exist_ok=True)

        # Copy NIfTI
        dst = dst_dir / src.name
        if not dst.exists():
            shutil.copy2(src, dst)

        # Copy companion .json sidecar if it exists
        st       = _stem(src)
        json_src = src.parent / (st + ".json")
        if json_src.exists():
            json_dst = dst_dir / json_src.name
            if not json_dst.exists():
                shutil.copy2(json_src, json_dst)

        return str(dst)

    if dry_run:
        log.info("[DRY RUN] Would copy %d files. First 5 destinations:", len(records))
        for r in records[:5]:
            log.info("  → %s/%s/%s/%s/%s",
                     r["split"], r["group"], r["subject"],
                     r["modality"], r["file"].name)
        return

    ok = 0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futures = {ex.submit(_copy, r): r for r in records}
        for future in as_completed(futures):
            try:
                future.result()
                ok += 1
                if ok % 200 == 0:
                    log.info("  Copied %d / %d …", ok, len(records))
            except Exception as e:
                log.error("Copy error: %s", e)

    log.info("Copied %d / %d files → %s", ok, len(records), out_root)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Final report
# ─────────────────────────────────────────────────────────────────────────────

def write_report(
    records:   List[Dict],
    ambiguous: List[Dict],
    unmatched: List[Dict],
    stats_dir: Path,
) -> None:
    mri_n = sum(1 for r in records if r["modality"] == "MRI")
    pet_n = sum(1 for r in records if r["modality"] == "PET")

    log.info("══════════════════════════════════════")
    log.info("  ORGANISATION COMPLETE")
    log.info("  Total files organised : %d", len(records))
    log.info("  MRI                   : %d", mri_n)
    log.info("  PET                   : %d", pet_n)
    log.info("  Ambiguous MRI matches : %d", len(ambiguous))
    log.info("  Unmatched files       : %d", len(unmatched))
    log.info("══════════════════════════════════════")

    if ambiguous:
        amb_path = stats_dir / "ambiguous_mri.csv"
        pd.DataFrame(ambiguous).to_csv(amb_path, index=False)
        log.warning(
            "%d MRI files matched more than one subject (same date + scan type).\n"
            "  The first alphabetical subject was used automatically.\n"
            "  Review %s and move files manually if needed.",
            len(ambiguous), amb_path)

    if unmatched:
        unm_path = stats_dir / "unmatched.csv"
        pd.DataFrame(unmatched).to_csv(unm_path, index=False)
        log.warning(
            "%d files could not be linked to any subject.\n"
            "  Review %s — these files were NOT copied.",
            len(unmatched), unm_path)

    log.info("")
    log.info("Next steps:")
    log.info("  1. Review stats/modality_stats_before.csv")
    log.info("  2. If MRI-only or PET-only subjects exist, run:")
    log.info("       python modality_synthesis.py --dataset_root <out_root>")
    log.info("  3. Then run preprocessing:")
    log.info("       python preprocessing.py --dataset_root <out_root> ...")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Organise ADNI NIfTI files into Train/Val/Test hierarchy"
    )
    parser.add_argument("--nii_root",  type=Path, required=True,
                        help="Folder containing MRI/ and PET/ subdirectories "
                             "(dcm2niix output)")
    parser.add_argument("--mri_csv",   type=Path, required=True,
                        help="Path to mrifin.csv (ADNI MRI metadata)")
    parser.add_argument("--pet_csv",   type=Path, required=True,
                        help="Path to pet_fdg.csv (ADNI PET metadata)")
    parser.add_argument("--out_root",  type=Path,
                        default=Path("./dataset_organised"),
                        help="Output root for organised dataset")
    parser.add_argument("--seed",      type=int,  default=42,
                        help="Random seed for reproducible splits")
    parser.add_argument("--n_workers", type=int,  default=4,
                        help="Parallel copy workers (default 4)")
    parser.add_argument("--dry_run",   action="store_true",
                        help="Show what would happen without copying files")
    args = parser.parse_args()

    mri_dir   = args.nii_root / "MRI"
    pet_dir   = args.nii_root / "PET"
    stats_dir = args.out_root / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    # Validate directories
    for d, name in [(mri_dir, "MRI"), (pet_dir, "PET")]:
        if not d.exists():
            log.error("%s directory not found: %s", name, d)
            return

    # ── 1. Load metadata CSVs ────────────────────────────────────────────────
    mri_df = load_mri_csv(args.mri_csv)
    pet_df = load_pet_csv(args.pet_csv)

    # ── 2. Build MRI lookup table ────────────────────────────────────────────
    mri_lookup = build_mri_lookup(mri_df)
    log.info("MRI lookup: %d unique (date, SeriesDescription) keys", len(mri_lookup))

    # ── 3. Scan and match files ──────────────────────────────────────────────
    pet_records, pet_unmatched         = scan_pet_files(pet_dir, pet_df)
    mri_records, ambiguous, mri_unmatched = scan_mri_files(mri_dir, mri_df, mri_lookup)

    all_records   = pet_records + mri_records
    all_unmatched = pet_unmatched + mri_unmatched

    if not all_records:
        log.error("No files could be matched. "
                  "Check --nii_root, --mri_csv, --pet_csv paths.")
        return

    # ── 4. Patient-level split ───────────────────────────────────────────────
    log.info("Splitting patients (seed=%d):", args.seed)
    all_records = patient_level_split(all_records, seed=args.seed)

    # ── 5. Write modality statistics ─────────────────────────────────────────
    write_modality_stats(all_records, stats_dir / "modality_stats_before.csv")

    # ── 6. Write split manifest ──────────────────────────────────────────────
    write_split_manifest(all_records, stats_dir / "split_manifest.csv")

    # ── 7. Copy files ────────────────────────────────────────────────────────
    copy_files(all_records, args.out_root,
               n_workers=args.n_workers, dry_run=args.dry_run)

    # ── 8. Final report ──────────────────────────────────────────────────────
    write_report(all_records, ambiguous, all_unmatched, stats_dir)


if __name__ == "__main__":
    main()