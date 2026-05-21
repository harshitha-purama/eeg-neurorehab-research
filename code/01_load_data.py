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

N_HEALTHY_SUBJECTS   = 109           # use all available PhysioNet subjects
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


def _extract_events_tsv_from_zip(zip_path, dest_dir):
    """
    Extract only *_events.tsv files from a ZIP archive.
    Used to pull per-subject event files from sourcedata.zip without
    unpacking gigabytes of raw .mat files.
    Returns the number of TSV files extracted, or -1 if not a valid ZIP.
    """
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            tsv_members = [m for m in zf.namelist()
                           if m.lower().endswith("_events.tsv")]
            if not tsv_members:
                return 0
            print(f"    Extracting {len(tsv_members)} *_events.tsv files ...")
            for m in tsv_members:
                zf.extract(m, dest_dir)
            return len(tsv_members)
    except zipfile.BadZipFile:
        # File may be corrupt or a non-ZIP archive (e.g. tar disguised as .zip)
        magic = open(zip_path, "rb").read(6)
        print(f"    WARNING: {os.path.basename(zip_path)} is not a valid ZIP "
              f"(magic bytes: {magic.hex()}) — skipping extraction")
        return -1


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
        print(f"  Found {len(file_list)} file(s) in dataset")
    except Exception as exc:
        print(f"  WARNING: Figshare API unreachable ({exc})")
        print(f"  Falling back to cached files in {save_dir}/")
        file_list = []  # skip download loop, still inventory disk below

    for fi in file_list:
        fname   = fi["name"]
        fpath   = os.path.join(save_dir, fname)
        size_mb = fi.get("size", 0) / 1e6
        dl_url  = fi["download_url"]
        is_zip  = fname.lower().endswith(".zip")

        if not os.path.exists(fpath):
            print(f"    Downloading {fname} ({size_mb:.0f} MB) ...")
            try:
                r = requests.get(dl_url, stream=True, timeout=600)
                r.raise_for_status()
                with open(fpath, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=65536):
                        fh.write(chunk)
            except Exception as exc:
                print(f"    ERROR downloading {fname}: {exc}")
                continue
        else:
            print(f"    {fname}: already cached ({size_mb:.0f} MB)")

        # Extract ZIP files.
        # sourcedata.zip → only pull out *_events.tsv (skip 1.9 GB of .mat)
        # all other ZIPs → full extraction (idempotent via file-existence check)
        if is_zip and os.path.exists(fpath):
            fname_low = fname.lower()
            if any(kw in fname_low for kw in ("sourcedata", "rawdata", "source_data")):
                n = _extract_events_tsv_from_zip(fpath, save_dir)
                if n == 0:
                    print(f"    (no *_events.tsv inside {fname})")
            else:
                # Only extract if we haven't already (check for any extracted content)
                with zipfile.ZipFile(fpath, "r") as zf:
                    first = next((m for m in zf.namelist()
                                  if not m.endswith("/")), None)
                    already = first and os.path.exists(os.path.join(save_dir, first))
                if already:
                    print(f"    {fname}: already extracted")
                else:
                    print(f"    Extracting {fname} ...")
                    with zipfile.ZipFile(fpath, "r") as zf:
                        zf.extractall(save_dir)

    # Inventory
    edf_files, tsv_files = [], []
    for root, _, files in os.walk(save_dir):
        for f in sorted(files):
            fp = os.path.join(root, f)
            if f.lower().endswith(".edf"):
                edf_files.append(fp)
            elif f.lower().endswith("_events.tsv"):
                tsv_files.append(fp)

    print(f"  Found {len(edf_files)} EDF file(s)")
    print(f"  Found {len(tsv_files)} *_events.tsv file(s)")
    if tsv_files:
        print(f"    Example: {tsv_files[0]}")
    else:
        print("  WARNING: No _events.tsv files found — event extraction will rely on EDF annotations")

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
