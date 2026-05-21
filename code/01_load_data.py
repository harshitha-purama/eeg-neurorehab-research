"""
Step 1: Download and verify EEG datasets.

Datasets:
  - Healthy: PhysioNet EEGBCI (MNE auto-download, 109 subjects)
  - Stroke:  Liu et al. 2024 — "An EEG motor imagery dataset for BCI in
             acute stroke patients", Scientific Data 11:131 (2024)
             doi: 10.1038/s41597-023-02787-8
             data: https://doi.org/10.6084/m9.figshare.21679035.v5
             50 confirmed acute stroke patients, left/right hand MI, EDF+

Run once; subsequent runs use cached files.
"""

import os
import json
import zipfile
import requests
import mne

mne.set_log_level("WARNING")

N_HEALTHY_SUBJECTS   = 10            # PhysioNet has 109; 10 used here
PHYSIONET_RUNS       = [4, 8, 12]   # Motor imagery runs
LIU2024_ARTICLE_ID   = "21679035"   # Figshare article ID
LIU2024_DIR          = "data/liu2024_stroke"


# ── PhysioNet ─────────────────────────────────────────────────────────────────

def download_physionet(n_subjects=N_HEALTHY_SUBJECTS):
    print(f"  Downloading PhysioNet EEGBCI — {n_subjects} subjects ...")
    ok = []
    for subj in range(1, n_subjects + 1):
        try:
            files = mne.datasets.eegbci.load_data(
                subj, PHYSIONET_RUNS, update_path=True, verbose=False)
            ok.append(subj)
            print(f"    Subject {subj:>3d}: {len(files)} run-files cached")
        except Exception as exc:
            print(f"    Subject {subj:>3d}: FAILED — {exc}")
    return ok


# ── Liu et al. 2024 stroke dataset ───────────────────────────────────────────

def _figshare_files(article_id):
    """Query Figshare API and return list of file metadata dicts."""
    url  = f"https://api.figshare.com/v2/articles/{article_id}/files"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def download_liu2024_stroke(save_dir=LIU2024_DIR):
    """
    Download Liu et al. 2024 stroke EEG from Figshare.

    50 acute ischemic stroke patients (39M/11F, mean age 56.7y).
    Task: left-hand vs right-hand motor imagery.
    Hardware: 29 EEG + 2 EOG channels, 500 Hz, 10-20 system.
    Format: EDF+ (preprocessed, artifact-removed).
    Reference: Liu H. et al., Scientific Data 2024, doi:10.1038/s41597-023-02787-8
    """
    os.makedirs(save_dir, exist_ok=True)

    print(f"  Querying Figshare article {LIU2024_ARTICLE_ID} ...")
    try:
        file_list = _figshare_files(LIU2024_ARTICLE_ID)
    except Exception as exc:
        print(f"  ERROR: Figshare API unreachable — {exc}")
        return []

    print(f"  Found {len(file_list)} file(s) in dataset")

    # Only download files we actually need:
    #   edffile.zip  → preprocessed EDF files (what we use)
    #   *.json       → small metadata
    # Skip sourcedata.zip (raw .mat files, 1.9 GB, not needed for this pipeline)
    SKIP_KEYWORDS = ("sourcedata", "rawdata", "source_data", "raw_data")

    for fi in file_list:
        fname     = fi["name"]
        fname_low = fname.lower()
        fpath     = os.path.join(save_dir, fname)
        size_mb   = fi.get("size", 0) / 1e6
        dl_url    = fi["download_url"]

        if any(kw in fname_low for kw in SKIP_KEYWORDS):
            print(f"    SKIP {fname} ({size_mb:.0f} MB) — raw source data not needed")
            continue

        if os.path.exists(fpath):
            print(f"    {fname}: already cached ({size_mb:.0f} MB)")
            continue

        print(f"    Downloading {fname} ({size_mb:.0f} MB) ...")
        try:
            r = requests.get(dl_url, stream=True, timeout=300)
            r.raise_for_status()
            with open(fpath, "wb") as fh:
                for chunk in r.iter_content(chunk_size=65536):
                    fh.write(chunk)

            # Unpack any ZIP archives automatically
            if fname.lower().endswith(".zip"):
                print(f"    Extracting {fname} ...")
                with zipfile.ZipFile(fpath, "r") as zf:
                    zf.extractall(save_dir)

        except Exception as exc:
            print(f"    ERROR downloading {fname}: {exc}")

    # Collect all EDF files (recursive, case-insensitive)
    edf_files = []
    for root, _, files in os.walk(save_dir):
        for f in sorted(files):
            if f.lower().endswith(".edf"):
                edf_files.append(os.path.join(root, f))

    print(f"  Found {len(edf_files)} EDF file(s) in {save_dir}")
    return edf_files


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("=" * 60)
    print("STEP 1: Downloading EEG Datasets")
    print("=" * 60)

    print("\n[1/2] Healthy subjects (PhysioNet EEGBCI)")
    healthy_ok = download_physionet()
    print(f"  -> {len(healthy_ok)} subjects ready")

    print("\n[2/2] Stroke patients (Liu et al. 2024, Figshare)")
    edf_files = download_liu2024_stroke()
    print(f"  -> {len(edf_files)} EDF files ready in {LIU2024_DIR}/")

    manifest = {
        "healthy_subjects": healthy_ok,
        "physionet_runs":   PHYSIONET_RUNS,
        "liu2024_dir":      LIU2024_DIR,
        "liu2024_edf_count": len(edf_files),
    }
    with open("data/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nStep 1 complete. Manifest written to data/manifest.json")
