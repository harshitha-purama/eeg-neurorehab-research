"""
Step 2: Preprocessing.

Healthy (PhysioNet):
  - Bandpass 8–30 Hz, epoching 0–4 s, 150 µV artifact rejection

Stroke (Liu et al. 2024, actual acute stroke patients):
  - Load EDF+ files, drop EOG channels
  - Resample 500 Hz → 250 Hz
  - Bandpass 8–30 Hz, epoching 0–4 s
  - 200 µV artifact rejection (more lenient: stroke EEG is noisier)
  - Robust event extraction with multiple fallback strategies

Output:
  data/healthy_epochs.pkl  — {X, y, sfreq, ch_names, subject_ids}
  data/stroke_epochs.pkl   — {X, y, sfreq, ch_names, subject_ids}
"""

import os
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import mne
from sklearn.preprocessing import LabelEncoder

mne.set_log_level("WARNING")

# ── parameters ────────────────────────────────────────────────────────────────
FMIN, FMAX          = 8.0, 30.0
TMIN, TMAX          = 0.0, 4.0
BASELINE            = (None, 0)
REJECT_HEALTHY      = 150e-6     # 150 µV — standard for healthy EEG
REJECT_STROKE       = 200e-6     # 200 µV — more lenient for noisy stroke EEG
TARGET_SFREQ        = 250.0      # resample Liu2024 (500 Hz) to this
LIU2024_DIR         = "data/liu2024_stroke"

PHYSIONET_EVENT_ID  = {"T1": 2, "T2": 3}
PHYSIONET_RUNS      = [4, 8, 12]


# ── shared helpers ────────────────────────────────────────────────────────────

def reject_epochs_by_amplitude(X, threshold):
    """
    Return boolean mask (True = clean).
    Auto-detects Volts vs µV: if median amplitude > 10 mV, data is in µV.
    """
    ptp     = np.max(np.abs(X), axis=-1)
    max_ptp = np.max(ptp, axis=-1)
    eff_thr = threshold * 1e6 if np.median(max_ptp) > 1e-2 else threshold
    print(f"    Artifact threshold: {eff_thr * 1e6:.0f} µV  "
          f"(data scale ~ {np.median(max_ptp):.2e})")
    return max_ptp < eff_thr


# ── Healthy: PhysioNet ────────────────────────────────────────────────────────

def preprocess_physionet(subjects):
    all_X, all_y, all_ids = [], [], []
    sfreq = ch_names = None

    for subj in subjects:
        try:
            files = mne.datasets.eegbci.load_data(subj, PHYSIONET_RUNS, verbose=False)
            raws  = [mne.io.read_raw_edf(f, preload=True, verbose=False) for f in files]
            raw   = mne.concatenate_raws(raws)
            mne.datasets.eegbci.standardize(raw)

            # Some PhysioNet subjects are at 128 Hz; resample all to 160 Hz
            if abs(raw.info["sfreq"] - TARGET_SFREQ) > 1:
                raw.resample(TARGET_SFREQ, verbose=False)

            raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)
            raw.set_eeg_reference("average", projection=True, verbose=False)
            raw.apply_proj(verbose=False)

            events, _ = mne.events_from_annotations(raw, verbose=False)
            epochs = mne.Epochs(raw, events, event_id=PHYSIONET_EVENT_ID,
                                tmin=TMIN, tmax=TMAX, baseline=BASELINE,
                                preload=True, verbose=False)

            X = epochs.get_data()
            y = epochs.events[:, -1] - 2    # 0=left, 1=right

            mask = reject_epochs_by_amplitude(X, REJECT_HEALTHY)
            X, y = X[mask], y[mask]

            if len(X) == 0:
                print(f"    Subject {subj}: all epochs rejected, skipping")
                continue

            all_X.append(X); all_y.append(y)
            all_ids.extend([subj] * len(y))
            sfreq    = TARGET_SFREQ
            ch_names = list(epochs.ch_names)
            print(f"    Subject {subj:>3d}: {len(y)} epochs  shape={X.shape}")

        except Exception as exc:
            print(f"    Subject {subj:>3d}: ERROR — {exc}")

    return {"X": np.concatenate(all_X), "y": np.concatenate(all_y),
            "sfreq": sfreq, "subject_ids": np.array(all_ids), "ch_names": ch_names}


# ── Stroke: Liu et al. 2024 ───────────────────────────────────────────────────

def _events_from_bids_tsv(tsv_path, sfreq):
    """
    Load events from a BIDS *_events.tsv file.
    Columns used: onset (seconds), trial_type (or value/type).
    Returns (events_array [n,3], event_id_dict) or (None, None).
    """
    df = pd.read_csv(tsv_path, sep="\t")

    # Find the column that names the condition
    trial_col = next(
        (c for c in ("trial_type", "value", "type", "event_type", "condition")
         if c in df.columns),
        None,
    )
    if trial_col is None or "onset" not in df.columns:
        return None, None

    unique_types = [str(t) for t in df[trial_col].dropna().unique()]

    # Map condition names → left / right
    left_vals  = [t for t in unique_types
                  if any(x in t.lower() for x in ("left", "lh", "769", "mi_l"))]
    right_vals = [t for t in unique_types
                  if any(x in t.lower() for x in ("right", "rh", "770", "mi_r"))]

    if not left_vals or not right_vals:
        # Fall back: first two unique values
        if len(unique_types) >= 2:
            left_vals, right_vals = [unique_types[0]], [unique_types[1]]
        else:
            return None, None

    event_id = {"left_hand": 1, "right_hand": 2}
    rows = []
    for _, row in df.iterrows():
        tt = str(row[trial_col])
        if tt in left_vals:
            code = 1
        elif tt in right_vals:
            code = 2
        else:
            continue
        sample = int(round(float(row["onset"]) * sfreq))
        rows.append([sample, 0, code])

    if not rows:
        return None, None
    return np.array(rows, dtype=int), event_id


def _extract_liu2024_events(raw, edf_path):
    """
    Extract MI events for a Liu2024 subject.

    Priority:
      1. BIDS *_events.tsv companion file  (Liu2024 is a BIDS dataset)
      2. EDF annotations (fallback)
    """
    # ── Strategy 1: BIDS TSV ──────────────────────────────────────────────
    tsv_path = Path(str(edf_path)).with_name(
        Path(edf_path).stem.replace("_eeg", "") + "_events.tsv"
    )
    if tsv_path.exists():
        events, event_id = _events_from_bids_tsv(str(tsv_path), raw.info["sfreq"])
        if events is not None and len(events) >= 4:
            return events, event_id

    # ── Strategy 2: unnamed trigger channel (Liu2024-specific) ───────────
    # Liu2024 EDF files have no annotations. Events are stored in an
    # unnamed channel (index 32) as integer µV steps: 1=left, 2=right, 3=other.
    try:
        data = raw.get_data()
        for i in range(data.shape[0]):
            codes = np.round(data[i] * 1e6).astype(int)
            uniq  = np.unique(codes)
            if 0 in uniq and 2 <= len(uniq) <= 10:
                changes  = np.diff(codes, prepend=codes[0])
                onsets   = np.where(changes > 0)[0]
                ev_codes = codes[onsets]
                mask     = np.isin(ev_codes, [1, 2])
                if mask.sum() >= 4:
                    ev = np.column_stack([onsets[mask],
                                          np.zeros(mask.sum(), dtype=int),
                                          ev_codes[mask]])
                    return ev.astype(int), {"left_hand": 1, "right_hand": 2}
    except Exception:
        pass

    # ── Strategy 3: EDF annotations ──────────────────────────────────────
    try:
        events, ann_id = mne.events_from_annotations(raw, verbose=False)
        if len(events) == 0:
            return None, None

        left_codes  = [v for k, v in ann_id.items()
                       if any(x in str(k).lower() for x in ("left", "769", "1"))]
        right_codes = [v for k, v in ann_id.items()
                       if any(x in str(k).lower() for x in ("right", "770", "2"))]

        if left_codes and right_codes:
            mi_id = {"left_hand": left_codes[0], "right_hand": right_codes[0]}
            mask  = np.isin(events[:, 2], left_codes + right_codes)
            return events[mask], mi_id

        unique = sorted(set(events[:, 2]))
        if len(unique) >= 2:
            mi_id = {"left_hand": unique[0], "right_hand": unique[1]}
            return events[np.isin(events[:, 2], unique[:2])], mi_id
    except Exception:
        pass

    return None, None


def preprocess_liu2024(edf_dir=LIU2024_DIR):
    """
    Load and preprocess Liu et al. 2024 stroke patient EEG.

    Dataset: 50 acute stroke patients, 29 EEG + 2 EOG channels, 500 Hz.
    Reference: Liu H. et al., Scientific Data 2024.
               doi:10.1038/s41597-023-02787-8
    """
    edf_files = sorted(Path(edf_dir).rglob("*.edf")) + \
                sorted(Path(edf_dir).rglob("*.EDF"))
    edf_files = sorted(set(edf_files))

    if not edf_files:
        raise FileNotFoundError(
            f"No EDF files in '{edf_dir}'. "
            "Run code/01_load_data.py first."
        )

    print(f"  Found {len(edf_files)} EDF file(s) — Liu et al. 2024 stroke dataset")

    all_X, all_y, all_ids = [], [], []
    sfreq = ch_names = None
    n_skipped = 0

    for i, edf_path in enumerate(edf_files, start=1):
        subj_id = edf_path.stem
        try:
            raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)

            # Extract events BEFORE channel selection (trigger ch would be dropped)
            events, mi_event_id = _extract_liu2024_events(raw, edf_path)
            if events is None or len(events) < 4:
                print(f"    [{i}/{len(edf_files)}] {subj_id}: "
                      f"insufficient MI events ({0 if events is None else len(events)}), skipping")
                n_skipped += 1
                continue

            # Drop EOG and trigger channels explicitly.
            # MNE reads all Liu2024 channels as EEG type, so pick_types alone
            # would keep HEOL/HEOR (EOG) and the unnamed trigger channel (ch 32).
            # The trigger channel encodes the class label → must be removed to
            # prevent data leakage into PSD/CSP features.
            to_drop = [ch for ch in raw.ch_names
                       if ch.upper() in ("HEOL", "HEOR") or ch.strip() == ""]
            if to_drop:
                raw.drop_channels(to_drop)

            # Belt-and-suspenders: also drop any remaining non-EEG picks
            eeg_idx = mne.pick_types(raw.info, eeg=True, eog=False,
                                     stim=False, exclude="bads")
            raw.pick(eeg_idx)

            if raw.info["nchan"] == 0:
                print(f"    [{i}/{len(edf_files)}] {subj_id}: no EEG channels found")
                n_skipped += 1
                continue

            # Resample to standard rate (Liu2024 is 500 Hz)
            if abs(raw.info["sfreq"] - TARGET_SFREQ) > 1:
                raw.resample(TARGET_SFREQ, verbose=False)

            # Bandpass
            raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)

            # Average reference
            raw.set_eeg_reference("average", projection=True, verbose=False)
            raw.apply_proj(verbose=False)

            epochs = mne.Epochs(raw, events, event_id=mi_event_id,
                                tmin=TMIN, tmax=TMAX, baseline=BASELINE,
                                preload=True, verbose=False)

            X    = epochs.get_data()
            codes = list(mi_event_id.values())
            y    = (epochs.events[:, -1] == codes[1]).astype(int)  # 0=left, 1=right

            mask = reject_epochs_by_amplitude(X, REJECT_STROKE)
            X, y = X[mask], y[mask]

            if len(X) < 4:
                print(f"    [{i}/{len(edf_files)}] {subj_id}: "
                      f"only {len(X)} epochs after rejection, skipping")
                n_skipped += 1
                continue

            all_X.append(X); all_y.append(y)
            all_ids.extend([subj_id] * len(y))

            if sfreq is None:
                sfreq    = TARGET_SFREQ
                ch_names = list(epochs.ch_names)

            balance = np.bincount(y.astype(int))
            print(f"    [{i}/{len(edf_files)}] {subj_id}: "
                  f"{len(y)} epochs  L={balance[0]} R={balance[1]}  shape={X.shape}")

        except Exception as exc:
            print(f"    [{i}/{len(edf_files)}] {subj_id}: ERROR — {exc}")
            n_skipped += 1

    if not all_X:
        raise RuntimeError(
            "No epochs extracted from Liu2024 dataset.\n"
            "Possible causes:\n"
            "  1. EDF files not yet downloaded — run 01_load_data.py\n"
            "  2. Event annotation format differs from expected — inspect\n"
            "     one file manually: mne.io.read_raw_edf('path.edf').annotations"
        )

    print(f"\n  Total: {len(all_ids)} epochs from "
          f"{len(edf_files) - n_skipped}/{len(edf_files)} subjects")

    return {
        "X":           np.concatenate(all_X),
        "y":           np.concatenate(all_y),
        "sfreq":       sfreq,
        "subject_ids": np.array(all_ids),
        "ch_names":    ch_names,
        "source":      "Liu2024_stroke_patients",
    }


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    with open("data/manifest.json") as f:
        manifest = json.load(f)

    print("=" * 60)
    print("STEP 2: Preprocessing")
    print("=" * 60)

    print("\n[1/2] Healthy subjects (PhysioNet) ...")
    healthy = preprocess_physionet(manifest["healthy_subjects"])
    with open("data/healthy_epochs.pkl", "wb") as f:
        pickle.dump(healthy, f)
    print(f"  -> Saved: X={healthy['X'].shape}, sfreq={healthy['sfreq']} Hz")

    print("\n[2/2] Stroke patients (Liu et al. 2024) ...")
    stroke = preprocess_liu2024(manifest.get("liu2024_dir", LIU2024_DIR))
    with open("data/stroke_epochs.pkl", "wb") as f:
        pickle.dump(stroke, f)
    print(f"  -> Saved: X={stroke['X'].shape}, sfreq={stroke['sfreq']:.0f} Hz")

    print("\nStep 2 complete.")
