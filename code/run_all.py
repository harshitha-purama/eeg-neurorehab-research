"""
Master runner — executes the full pipeline end-to-end.

Usage (from repo root):
    python code/run_all.py
"""

import subprocess
import sys
import time
import os

STEPS = [
    ("code/01_load_data.py",  "Download datasets"),
    ("code/02_preprocess.py", "Bandpass filter, epoch, artifact rejection"),
    ("code/03_features.py",   "PSD + CSP feature extraction"),
    ("code/04_classify.py",   "SVM / RF / LDA  —  10-fold CV"),
    ("code/05_visualize.py",  "Figures and publication tables"),
]


def run(script, description, step_num, total):
    print(f"\n{'='*60}")
    print(f"[{step_num}/{total}] {description}")
    print(f"      {script}")
    print(f"{'='*60}")

    t0 = time.time()
    result = subprocess.run([sys.executable, script])
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n!! Step failed (exit {result.returncode}). Stopping.")
        sys.exit(result.returncode)

    print(f"\n   Done in {elapsed:.1f}s")


if __name__ == "__main__":
    os.makedirs("data",    exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("=" * 60)
    print("  EEG Motor Imagery Classification Pipeline")
    print("  Healthy Subjects vs Stroke Patients")
    print("=" * 60)
    print("  Datasets : PhysioNet EEGBCI  +  Liu et al. 2024 (stroke)")
    print("  Features : PSD (Welch)  +  CSP (6 components)")
    print("  Models   : SVM, Random Forest, LDA")
    print("  CV       : 10-fold stratified")
    print("=" * 60)

    wall = time.time()
    for i, (script, desc) in enumerate(STEPS, start=1):
        run(script, desc, i, len(STEPS))

    total = time.time() - wall
    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE  ({total/60:.1f} min total)")
    print(f"  Results → data/results_summary.csv")
    print(f"  Figures → results/fig1_*.png  fig2_*.png  fig3_*.png")
    print(f"  Tables  → results/table_publication.csv")
    print(f"{'='*60}")
