"""
Step 3: Feature extraction.

Two complementary feature sets are extracted from each epoch:

  1. PSD (Power Spectral Density) — Welch method, 8–30 Hz band,
     log-transformed, flattened across channels × frequency bins.
     No data leakage: each epoch is processed independently.

  2. CSP (Common Spatial Patterns) — 6 spatial filters learned on
     the full dataset, log-variance features.
     NOTE: CSP is fit on all data here for exploratory analysis.
     In a final model use mne.decoding.CSP inside an sklearn Pipeline
     fitted per CV fold to prevent leakage.

Output:
  data/healthy_features.pkl  — dict with X_psd, X_csp, X, y, subject_ids
  data/stroke_features.pkl   — dict with X_psd, X_csp, X, y, subject_ids
"""

import os
import pickle
import numpy as np
from scipy import signal


# ── PSD ───────────────────────────────────────────────────────────────────────

def compute_psd(X, sfreq, fmin=8.0, fmax=30.0):
    """
    X: (n_epochs, n_channels, n_times)
    Returns: (n_epochs, n_channels * n_freq_bins)  — log10 PSD
    """
    n_times  = X.shape[-1]
    nperseg  = min(256, n_times)

    freqs, psd = signal.welch(X, fs=sfreq, nperseg=nperseg, axis=-1)
    freq_mask  = (freqs >= fmin) & (freqs <= fmax)

    psd_band = psd[:, :, freq_mask]                   # (epochs, ch, freqs)
    psd_log  = np.log10(psd_band + 1e-10)
    return psd_log.reshape(len(X), -1)                 # flatten


# ── CSP ───────────────────────────────────────────────────────────────────────

def compute_csp(X, y, n_components=6):
    """
    Fit CSP on (X, y) and return log-variance features.
    X: (n_epochs, n_channels, n_times)
    """
    from mne.decoding import CSP

    n_components = min(n_components, X.shape[1] - 1)
    csp = CSP(n_components=n_components, reg="ledoit_wolf", log=True, norm_trace=False)
    X_csp = csp.fit_transform(X, y)      # (n_epochs, n_components)
    return csp, X_csp


# ── main ──────────────────────────────────────────────────────────────────────

def extract(pkl_path, group_name):
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    X, y, sfreq = data["X"], data["y"], data["sfreq"]
    print(f"  Epochs: {X.shape}, sfreq={sfreq:.1f} Hz")

    print("  Computing PSD features ...")
    X_psd = compute_psd(X, sfreq=sfreq)
    print(f"    PSD shape: {X_psd.shape}")

    print("  Computing CSP features ...")
    _, X_csp = compute_csp(X, y)
    print(f"    CSP shape: {X_csp.shape}")

    X_combined = np.hstack([X_psd, X_csp])
    print(f"  Combined feature matrix: {X_combined.shape}")

    return {
        "X":           X_combined,
        "X_psd":       X_psd,
        "X_csp":       X_csp,
        "y":           y,
        "subject_ids": data["subject_ids"],
    }


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("=" * 60)
    print("STEP 3: Feature Extraction (PSD + CSP)")
    print("=" * 60)

    for i, group in enumerate(["healthy", "stroke"], start=1):
        print(f"\n[{i}/2] {group.capitalize()} ...")
        features = extract(f"data/{group}_epochs.pkl", group)
        with open(f"data/{group}_features.pkl", "wb") as f:
            pickle.dump(features, f)
        n0, n1 = np.bincount(features["y"].astype(int))
        print(f"  -> Class balance — class 0: {n0}, class 1: {n1}")

    print("\nStep 3 complete.")
