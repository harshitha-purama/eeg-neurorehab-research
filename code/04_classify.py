"""
Step 4: Classification.

Part A — Within-dataset (10-fold stratified CV):
  Classifiers: SVM, Random Forest, LDA
  Metrics: Accuracy + F1 macro (mean ± std across folds)

Part B — Cross-dataset transfer learning:
  H→S: train on ALL healthy epochs, test on ALL stroke epochs
  S→H: train on ALL stroke epochs, test on ALL healthy epochs

  Features for cross-dataset:
    - Band power per common channel (log mean PSD 8–30 Hz) — dimension-invariant
    - CSP (6 components) fit on train set, applied to test set
    CSP is fit on common channels only so spatial filters are compatible.

Output:
  data/classification_results.pkl  — within + cross-dataset results
  data/results_summary.csv         — formatted table
"""

import os
import pickle
import numpy as np
import pandas as pd
from scipy import signal

from sklearn.svm                     import SVC
from sklearn.ensemble                import RandomForestClassifier
from sklearn.discriminant_analysis   import LinearDiscriminantAnalysis
from sklearn.model_selection         import StratifiedKFold, cross_validate
from sklearn.preprocessing           import StandardScaler
from sklearn.pipeline                import Pipeline
from sklearn.metrics                 import make_scorer, f1_score, accuracy_score
from mne.decoding                    import CSP


N_FOLDS = 10
FMIN, FMAX = 8.0, 30.0


# ── shared helpers ────────────────────────────────────────────────────────────

def build_pipelines():
    return {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ]),
        "LDA": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]),
    }


def band_power(X, sfreq, fmin=FMIN, fmax=FMAX):
    """
    Log mean band power per channel.
    Returns (n_epochs, n_channels) — same shape regardless of sfreq or n_times.
    """
    freqs, psd = signal.welch(X, fs=sfreq, nperseg=min(256, X.shape[-1]), axis=-1)
    mask = (freqs >= fmin) & (freqs <= fmax)
    return np.log10(np.mean(psd[:, :, mask], axis=-1) + 1e-10)


# ── Part A: within-dataset CV ─────────────────────────────────────────────────

def run_cv(X, y, n_folds=N_FOLDS):
    pipelines = build_pipelines()
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    }

    results = {}
    for name, pipe in pipelines.items():
        scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        acc = scores["test_accuracy"]
        f1  = scores["test_f1_macro"]
        results[name] = {
            "accuracy_mean":  float(acc.mean()),
            "accuracy_std":   float(acc.std()),
            "f1_mean":        float(f1.mean()),
            "f1_std":         float(f1.std()),
            "accuracy_folds": acc.tolist(),
            "f1_folds":       f1.tolist(),
        }
        print(
            f"    {name:<16} Acc={acc.mean():.3f}±{acc.std():.3f}  "
            f"F1={f1.mean():.3f}±{f1.std():.3f}"
        )
    return results


# ── Part B: cross-dataset transfer ───────────────────────────────────────────

def _common_channel_indices(ch_a, ch_b):
    """Return indices into ch_a and ch_b for their shared channels (case-insensitive)."""
    a_lower = [c.lower() for c in ch_a]
    b_lower = [c.lower() for c in ch_b]
    common  = sorted(set(a_lower) & set(b_lower))
    idx_a   = [a_lower.index(c) for c in common]
    idx_b   = [b_lower.index(c) for c in common]
    return idx_a, idx_b, common


def _make_transfer_features(X_train, y_train, sfreq_train,
                             X_test,  sfreq_test):
    """
    Build features for one transfer direction.
    CSP is fit on train data only (no leakage into test).
    """
    bp_tr = band_power(X_train, sfreq_train)
    bp_te = band_power(X_test,  sfreq_test)

    csp = CSP(n_components=6, reg="ledoit_wolf", log=True)
    csp.fit(X_train, y_train)
    csp_tr = csp.transform(X_train)
    csp_te = csp.transform(X_test)

    return np.hstack([bp_tr, csp_tr]), np.hstack([bp_te, csp_te])


def run_cross_dataset(healthy_pkl="data/healthy_epochs.pkl",
                      stroke_pkl="data/stroke_epochs.pkl"):
    """
    True transfer learning experiment using raw epoch arrays.
    H→S: model trained on all healthy epochs, evaluated on all stroke epochs.
    S→H: model trained on all stroke epochs, evaluated on all healthy epochs.
    """
    with open(healthy_pkl, "rb") as f:
        h = pickle.load(f)
    with open(stroke_pkl, "rb") as f:
        s = pickle.load(f)

    h_idx, s_idx, common = _common_channel_indices(h["ch_names"], s["ch_names"])
    print(f"\n  Common EEG channels: {len(common)}")
    print(f"  (of {len(h['ch_names'])} healthy, {len(s['ch_names'])} stroke)")

    X_h = h["X"][:, h_idx, :]
    X_s = s["X"][:, s_idx, :]
    y_h = h["y"].astype(int)
    y_s = s["y"].astype(int)

    directions = {
        "H→S": (X_h, y_h, h["sfreq"], X_s, y_s, s["sfreq"]),
        "S→H": (X_s, y_s, s["sfreq"], X_h, y_h, h["sfreq"]),
    }

    cross_results = {}
    for direction, (X_tr, y_tr, sf_tr, X_te, y_te, sf_te) in directions.items():
        print(f"\n  [{direction}]  train={X_tr.shape[0]} epochs  →  test={X_te.shape[0]} epochs")
        feat_tr, feat_te = _make_transfer_features(X_tr, y_tr, sf_tr, X_te, sf_te)

        cross_results[direction] = {}
        for name, pipe in build_pipelines().items():
            pipe.fit(feat_tr, y_tr)
            y_pred = pipe.predict(feat_te)
            acc = float(accuracy_score(y_te, y_pred))
            f1  = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
            cross_results[direction][name] = {"accuracy": acc, "f1": f1}
            print(f"    {name:<16} Acc={acc:.3f}  F1={f1:.3f}")

    return cross_results


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    # ── Part A ────────────────────────────────────────────────────────────────
    print("=" * 60)
    print(f"STEP 4A: Within-Dataset Classification ({N_FOLDS}-Fold CV)")
    print("=" * 60)

    all_results = {}
    for i, group in enumerate(["healthy", "stroke"], start=1):
        print(f"\n[{i}/2] {group.capitalize()} ...")
        with open(f"data/{group}_features.pkl", "rb") as f:
            data = pickle.load(f)
        X, y = data["X"], data["y"]
        print(f"  Samples={X.shape[0]}, Features={X.shape[1]}, Classes={np.unique(y)}")
        all_results[group] = run_cv(X, y)

    # Within-dataset gap summary
    print("\n" + "─" * 60)
    print("Within-dataset gap  (Healthy CV − Stroke CV accuracy)")
    print("─" * 60)
    for clf in ["SVM", "Random Forest", "LDA"]:
        h = all_results["healthy"][clf]["accuracy_mean"]
        s = all_results["stroke"][clf]["accuracy_mean"]
        print(f"  {clf:<16} H={h:.3f}  S={s:.3f}  gap={h - s:+.3f}")

    # ── Part B ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4B: Cross-Dataset Transfer Learning")
    print("=" * 60)

    cross_results = run_cross_dataset()
    all_results["cross_dataset"] = cross_results

    # Cross-dataset gap summary
    print("\n" + "─" * 60)
    print("True transfer gap  (Within-CV accuracy − Cross-dataset accuracy)")
    print("─" * 60)
    for clf in ["SVM", "Random Forest", "LDA"]:
        h_cv  = all_results["healthy"][clf]["accuracy_mean"]
        s_cv  = all_results["stroke"][clf]["accuracy_mean"]
        hs    = cross_results["H→S"][clf]["accuracy"]
        sh    = cross_results["S→H"][clf]["accuracy"]
        print(f"  {clf:<16} WithinH={h_cv:.3f}  H→S={hs:.3f}  gap={h_cv - hs:+.3f}"
              f"  |  WithinS={s_cv:.3f}  S→H={sh:.3f}  gap={s_cv - sh:+.3f}")

    # Save everything
    with open("data/classification_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    # Publication table (within-dataset)
    rows = []
    for group in ["healthy", "stroke"]:
        for clf in ["SVM", "Random Forest", "LDA"]:
            m = all_results[group][clf]
            rows.append({
                "Group":      group.capitalize(),
                "Classifier": clf,
                "Accuracy":   f"{m['accuracy_mean']:.3f} ± {m['accuracy_std']:.3f}",
                "F1 Score":   f"{m['f1_mean']:.3f} ± {m['f1_std']:.3f}",
            })

    # Cross-dataset rows
    for direction in ["H→S", "S→H"]:
        for clf in ["SVM", "Random Forest", "LDA"]:
            m = cross_results[direction][clf]
            rows.append({
                "Group":      direction,
                "Classifier": clf,
                "Accuracy":   f"{m['accuracy']:.3f}",
                "F1 Score":   f"{m['f1']:.3f}",
            })

    df = pd.DataFrame(rows)
    df.to_csv("data/results_summary.csv", index=False)
    print("\n" + df.to_string(index=False))
    print("\nStep 4 complete. Results in data/results_summary.csv")
