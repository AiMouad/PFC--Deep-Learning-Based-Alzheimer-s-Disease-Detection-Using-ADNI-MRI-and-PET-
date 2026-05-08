"""
run_all.py
──────────
Runs all 6 preprocessing steps in sequence.
Each step reads from the previous step's output folder.

Usage:
  python preprocessing\run_all.py `
      --organised    "..\dataset_preprocessing\step0_filterMRI" `
      --work_dir     "..\preprocessing" `
      --final_out    "..\dataset_preprocessing\dataset_preprocessed" `
      --mni_template "..\MNI152_T1_1mm.nii.gz" `
      --target_size  128 `
      --n_jobs       3

  # Resume from a specific step (e.g. after step 2 crashed):
  python run_all.py ... --start_step 3

Intermediate folders (inside --work_dir):
  step1_n4/
  step2_registration/
  step3_skull_strip/
  step4_crop/
  step5_normalize/
  (step6 writes directly to --final_out)
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


def run_step(script: str, args: list) -> bool:
    cmd = [sys.executable, script] + args
    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        log.error("Step FAILED (returncode=%d). Fix the error and resume with --start_step.",
                  result.returncode)
        return False
    return True


def main():
    p = argparse.ArgumentParser(description="Run all 6 preprocessing steps")
    p.add_argument("--organised",    type=Path, required=True,
                   help="Output of dataset_organizer.py")
    p.add_argument("--work_dir",     type=Path, required=True,
                   help="Folder for intermediate step outputs")
    p.add_argument("--final_out",    type=Path, required=True,
                   help="Final preprocessed dataset (input for train.py)")
    p.add_argument("--mni_template", type=Path, required=True,
                   help="Path to MNI152_T1_1mm.nii.gz")
    p.add_argument("--target_size",  type=int, default=128)
    p.add_argument("--n_jobs",       type=int, default=1)
    p.add_argument("--start_step",   type=int, default=1, choices=range(1, 7),
                   help="Resume from this step (1-6, default 1)")
    p.add_argument("--no_skip",      action="store_true")
    args = p.parse_args()

    skip_flag = ["--no_skip"] if args.no_skip else []
    n = ["--n_jobs", str(args.n_jobs)]

    # Define step input/output paths
    s1 = args.work_dir / "step1_n4"
    s2 = args.work_dir / "step2_registration"
    s3 = args.work_dir / "step3_skull_strip"
    s4 = args.work_dir / "step4_crop"
    s5 = args.work_dir / "step5_normalize"
    s6 = args.final_out

    steps = [
        (1, "preprocessing/step1_n4_bias.py",
         ["--in_root", str(args.organised), "--out_root", str(s1)] + n + skip_flag),

        (2, "preprocessing/step2_registration.py",
         ["--in_root", str(s1), "--out_root", str(s2),
          "--mni_template", str(args.mni_template)] + n + skip_flag),

        (3, "preprocessing/step3_skull_strip.py",
         ["--in_root", str(s2), "--out_root", str(s3),
          "--mni_template", str(args.mni_template)] + n + skip_flag),

        (4, "preprocessing/step4_crop.py",
         ["--in_root", str(s3), "--out_root", str(s4)] + n + skip_flag),

        (5, "preprocessing/step5_normalize.py",
         ["--in_root", str(s4), "--out_root", str(s5)] + n + skip_flag),

        (6, "preprocessing/step6_resize.py",
         ["--in_root", str(s5), "--out_root", str(s6),
          "--target_size", str(args.target_size)] + n + skip_flag),
    ]

    log.info("═══════════════════════════════════════════")
    log.info("  PREPROCESSING PIPELINE — %d steps", len(steps))
    log.info("  Starting from step %d", args.start_step)
    log.info("═══════════════════════════════════════════")

    for step_num, script, step_args in steps:
        if step_num < args.start_step:
            log.info("Skipping step %d (--start_step=%d)", step_num, args.start_step)
            continue

        log.info("─── Step %d / 6 ─────────────────────────", step_num)
        ok = run_step(script, step_args)
        if not ok:
            log.error("Pipeline stopped at step %d.", step_num)
            log.error("Fix the issue and resume with: --start_step %d", step_num)
            sys.exit(1)

    log.info("═══════════════════════════════════════════")
    log.info("  ✓ ALL 6 STEPS COMPLETE")
    log.info("  Final dataset → %s", args.final_out)
    log.info("  Now run: python train.py --dataset_root \"%s\"", args.final_out)
    log.info("═══════════════════════════════════════════")


if __name__ == "__main__":
    main()
