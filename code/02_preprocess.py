"""
Step 2: Preprocessing.

Applies to both datasets:
  - Bandpass filter: 8–30 Hz  (mu + beta motor imagery bands)
  - Epoching: [TMIN, TMAX] seconds relative to event onset
  - Artifact rejection: epochs with peak-to-peak amplitude > 150 µV discarded

Output:
  data/healthy_epochs.pkl  — dict with X, y, sfreq, subject_ids
  data/stroke_epochs.pkl   — dict with X, y, sfreq, subject_ids
"""

import os
import json
import pickle
import numpy as np
import mne
from sklearn.preprocessing import LabelEncoder

mne.set_log_level("WARNING")

# ── preprocessing parameters ──────────────────────────────────────────────────
FMIN, FMAX       = 8.0, 30.0       # bandpass Hz
TMIN, TMAX       = 0.0, 4.0        # epoch window relative to event onset (s)
BASELINE         = (None, 0)        # baseline correction window
REJECT_PEAK_PEAK = 150e-6           # 150 µV peak-to-peak amplitude threshold

PHYSIONET_EVENT_ID = {"T1": 2, "T2": 3}   # T1=left fist, T2=right fist
PHYSIONET_RUNS     = [4, 8, 12]


# ── helpers ───────────────────────────────────────────────────────────────────

def reject_epochs_by_amplitude(X, threshold=REJECT_PEAK_PEAK):
    """
    Return boolean mask: True where epoch is clean.

    Auto-detects data unit convention:
      - MNE / PhysioNet: Volts  → threshold = 150e-6 V
      - MOABB output:    µV     → threshold = 150.0  µV
    Detection: if median peak-to-peak > 1e-2 (10 mV), data must be in µV.
    """
    ptp     = np.max(np.abs(X), axis=-1)   # (n_epochs, n_channels)
    max_ptp = np.max(ptp, axis=-1)         # (n_epochs,)

    effective_threshold = threshold * 1e6 if np.median(max_ptp) > 1e-2 else threshold
    print(f"    Artifact threshold: {effective_threshold:.2f}  "
          f"(data scale ~ {np.median(max_ptp):.2e})")

    return max_ptp < effective_threshold


def preprocess_physionet(subjects):
    """Load and preprocess PhysioNet healthy subjects."""
    all_X, all_y, all_ids = [], [], []
    sfreq    = None
    ch_names = None

    for subj in subjects:
        try:
            files = mne.datasets.eegbci.load_data(subj, PHYSIONET_RUNS, verbose=False)
            raws  = [mne.io.read_raw_edf(f, preload=True, verbose=False) for f in files]
            raw   = mne.concatenate_raws(raws)
            mne.datasets.eegbci.standardize(raw)

            # Bandpass
            raw.filter(FMIN, FMAX, fir_design="firwin", verbose=False)

            # Common average reference
            raw.set_eeg_reference("average", projection=True, verbose=False)
            raw.apply_proj(verbose=False)

            # Events from annotations
            events, _ = mne.events_from_annotations(raw, verbose=False)

            epochs = mne.Epochs(
                raw, events, event_id=PHYSIONET_EVENT_ID,
                tmin=TMIN, tmax=TMAX,
                baseline=BASELINE,
                preload=True, verbose=False
            )

            X = epochs.get_data()              # (n_epochs, n_ch, n_times)
            y = epochs.events[:, -1] - 2       # 0=left, 1=right

            mask = reject_epochs_by_amplitude(X)
            X, y = X[mask], y[mask]

            if len(X) == 0:
                print(f"    Subject {subj}: all epochs rejected, skipping")
                continue

            all_X.append(X)
            all_y.append(y)
            all_ids.extend([subj] * len(y))
            sfreq    = epochs.info["sfreq"]
            ch_names = list(epochs.ch_names)
            print(f"    Subject {subj:>3d}: {len(y)} epochs kept  shape={X.shape}")

        except Exception as exc:
            print(f"    Subject {subj:>3d}: ERROR — {exc}")

    return {
        "X":           np.concatenate(all_X),
        "y":           np.concatenate(all_y),
        "sfreq":       sfreq,
        "subject_ids": np.array(all_ids),
        "ch_names":    ch_names,
    }


def preprocess_bnci(subjects):
    """Load and preprocess BNCI2014_001 stroke subjects via MOABB paradigm."""
    from moabb.datasets  import BNCI2014_001
    from moabb.paradigms import MotorImagery

    # MotorImagery paradigm applies bandpass + epoching internally
    paradigm = MotorImagery(
        events=["left_hand", "right_hand"],
        n_classes=2,
        fmin=FMIN,
        fmax=FMAX,
        tmin=TMIN,
        tmax=TMAX,
        baseline=BASELINE,
    )

    # BNCI2014_001 always has these 22 channels (BCI Competition IV 2a standard)
    BNCI_CH_NAMES = [
        "Fz",  "FC3", "FC1", "FCz", "FC2", "FC4",
        "C5",  "C3",  "C1",  "Cz",  "C2",  "C4",  "C6",
        "CP3", "CP1", "CPz", "CP2", "CP4",
        "P1",  "Pz",  "P2",  "POz",
    ]

    dataset = BNCI2014_001()
    X, y_str, metadata = paradigm.get_data(dataset, subjects=subjects, return_epochs=False)

    # Encode string labels → 0 / 1
    le = LabelEncoder()
    y  = le.fit_transform(y_str)

    # Artifact rejection
    mask = reject_epochs_by_amplitude(X)
    X, y = X[mask], y[mask]

    subject_ids = metadata["subject"].values[mask]

    # Log per-subject stats
    for subj in subjects:
        subj_mask = subject_ids == str(subj)
        n = subj_mask.sum()
        if n:
            print(f"    Subject {subj:>3d}: {n} epochs kept")

    # Infer sfreq from paradigm output
    sfreq = (X.shape[-1] - 1) / (TMAX - TMIN)   # approximate

    return {
        "X":           X,
        "y":           y,
        "sfreq":       sfreq,
        "subject_ids": subject_ids,
        "label_map":   {i: cls for i, cls in enumerate(le.classes_)},
        "ch_names":    BNCI_CH_NAMES,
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

    print("\n[2/2] Stroke subjects (BNCI2014_001) ...")
    stroke = preprocess_bnci(manifest["stroke_subjects"])
    with open("data/stroke_epochs.pkl", "wb") as f:
        pickle.dump(stroke, f)
    print(f"  -> Saved: X={stroke['X'].shape}, sfreq={stroke['sfreq']:.1f} Hz")

    print("\nStep 2 complete.")
