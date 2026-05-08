"""
step0_filter_mri.py
───────────────────
Step 0: Remove all MRI scans that are not MPRAGE.

This step cleans up the dataset by creating a new version of the dataset
in `out_root`. Only MRI NIfTI and JSON files whose filenames contain
"MPRAGE" (case-insensitive) are copied.
PET files are copied unchanged.

Usage:
  python preprocessing\step0_filter_mri.py --in_root "..\dataset_organised" --out_root "..\dataset_preprocessing\step0_filterMRI"
"""

import logging
import argparse
import shutil
import csv
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

CLASSES = ["AD", "EMCI", "LMCI", "CN"]
SPLITS  = ["Train", "Validation", "Test"]

def run(in_root: Path, out_root: Path):
    log.info("Step 0 — Filter MRI (Keep only MPRAGE)")
    log.info("Input directory: %s", in_root)
    log.info("Output directory: %s", out_root)

    if not in_root.exists():
        log.error("Input root %s does not exist.", in_root)
        return

    kept_mri = 0
    skipped_mri = 0
    copied_pet = 0

    class_stats = {dx: {"both": 0, "MRI_only": 0, "PET_only": 0} for dx in CLASSES}

    for split in SPLITS:
        for dx in CLASSES:
            class_dir = in_root / split / dx
            if not class_dir.exists():
                continue
            for patient_dir in class_dir.iterdir():
                if not patient_dir.is_dir():
                    continue
                
                has_mri = False
                has_pet = False

                for modality in ["MRI", "PET"]:
                    mod_dir = patient_dir / modality
                    if not mod_dir.exists():
                        continue
                    
                    out_mod_dir = out_root / split / dx / patient_dir.name / modality
                    out_mod_dir.mkdir(parents=True, exist_ok=True)
                    
                    for f in mod_dir.iterdir():
                        if not f.is_file():
                            continue
                            
                        if modality == "MRI":
                            is_mprage = "MPRAGE" in f.name.upper()
                            
                            if is_mprage:
                                shutil.copy2(f, out_mod_dir / f.name)
                                kept_mri += 1
                                has_mri = True
                            else:
                                skipped_mri += 1
                                log.debug("Skipping non-MPRAGE MRI file: %s", f.name)
                        else:
                            # Modality == PET
                            shutil.copy2(f, out_mod_dir / f.name)
                            copied_pet += 1
                            has_pet = True

                if has_mri and has_pet:
                    class_stats[dx]["both"] += 1
                elif has_mri:
                    class_stats[dx]["MRI_only"] += 1
                elif has_pet:
                    class_stats[dx]["PET_only"] += 1

    stats_dir = out_root / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = stats_dir / "modality_stats_filter_mri.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "both", "MRI_only", "PET_only", "total"])
        
        total_both = 0
        total_mri = 0
        total_pet = 0
        
        for dx in CLASSES:
            b = class_stats[dx]["both"]
            m = class_stats[dx]["MRI_only"]
            p = class_stats[dx]["PET_only"]
            t = b + m + p
            total_both += b
            total_mri += m
            total_pet += p
            writer.writerow([dx, b, m, p, t])
        
        writer.writerow(["TOTAL", total_both, total_mri, total_pet, total_both + total_mri + total_pet])

    log.info("Finished filtering MRIs and copying dataset.")
    log.info("Kept %d MPRAGE MRI files (including JSONs).", kept_mri)
    log.info("Skipped %d non-MPRAGE MRI files.", skipped_mri)
    log.info("Copied %d PET files.", copied_pet)
    log.info("Saved dataset statistics to %s", csv_path)


def main():
    p = argparse.ArgumentParser(description="Step 0: Remove non-MPRAGE MRI files and copy to out_root.")
    p.add_argument("--in_root", type=Path, required=True,
                   help="Path to the organised dataset directory")
    p.add_argument("--out_root", type=Path, required=True,
                   help="Path to save the filtered dataset")
    
    args = p.parse_args()
    run(args.in_root, args.out_root)

if __name__ == "__main__":
    main()
