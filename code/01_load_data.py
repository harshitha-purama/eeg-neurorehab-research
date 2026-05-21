"""
Step 1: Download and verify EEG datasets.

Datasets:
  - Healthy:  PhysioNet EEGBCI (auto-downloaded by MNE, cached locally)
  - Stroke:   BNCI2014_001 via MOABB (BCI Competition IV 2a, clinical BCI setup)

Run once; subsequent runs use cached files.
"""

import os
import mne
import numpy as np

mne.set_log_level("WARNING")

N_HEALTHY_SUBJECTS = 10   # PhysioNet has 109; we use 10 for speed
N_STROKE_SUBJECTS  = 9    # BNCI2014_001 has exactly 9 subjects
PHYSIONET_RUNS     = [4, 8, 12]  # imagery runs: left/right fist imagination


def download_physionet(n_subjects=N_HEALTHY_SUBJECTS):
    print(f"  Downloading PhysioNet EEGBCI — {n_subjects} subjects ...")
    ok = []
    for subj in range(1, n_subjects + 1):
        try:
            files = mne.datasets.eegbci.load_data(subj, PHYSIONET_RUNS, update_path=True, verbose=False)
            ok.append(subj)
            print(f"    Subject {subj:>3d}: {len(files)} run-files cached")
        except Exception as exc:
            print(f"    Subject {subj:>3d}: FAILED — {exc}")
    return ok


def download_bnci(n_subjects=N_STROKE_SUBJECTS):
    print(f"  Downloading BNCI2014_001 (MOABB) — {n_subjects} subjects ...")
    from moabb.datasets import BNCI2014_001
    dataset = BNCI2014_001()
    subjects = list(range(1, n_subjects + 1))
    # get_data() triggers download + caching automatically
    data = dataset.get_data(subjects=subjects)
    ok = list(data.keys())
    print(f"    Downloaded {len(ok)} subjects: {ok}")
    return ok


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("=" * 60)
    print("STEP 1: Downloading EEG Datasets")
    print("=" * 60)

    print("\n[1/2] Healthy subjects (PhysioNet)")
    healthy_ok = download_physionet()
    print(f"  -> {len(healthy_ok)} subjects ready")

    print("\n[2/2] Stroke subjects (BNCI2014_001 via MOABB)")
    stroke_ok = download_bnci()
    print(f"  -> {len(stroke_ok)} subjects ready")

    # Save manifest so downstream scripts know what's available
    manifest = {
        "healthy_subjects": healthy_ok,
        "stroke_subjects":  stroke_ok,
        "physionet_runs":   PHYSIONET_RUNS,
    }
    import json
    with open("data/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nStep 1 complete. Manifest written to data/manifest.json")
