"""
Step 4: Classification.

Part A — Within-dataset (10-fold stratified CV):
  Traditional (PSD+CSP features): SVM, Random Forest, LDA, XGBoost
  Riemannian  (raw epoch covs):   MDM, TS+LDA

Part B — Cross-dataset transfer learning:
  Baseline:  train on source, test on target  (no adaptation)
  +CORAL:    CORrelation ALignment of source features → target
  +RA+MDM:   Riemannian Alignment (re-centering) then MDM

Part C — Permutation tests (10 000 label permutations on test set):
  p-value for each direction × method; confirms whether transfer
  is significantly above chance.

Output:
  data/classification_results.pkl  — full results dict
  data/results_summary.csv         — formatted table
"""

import os
import pickle
import numpy as np
import pandas as pd
from scipy import signal
from scipy.linalg import sqrtm as scipy_sqrtm

from sklearn.svm                   import SVC
from sklearn.ensemble              import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection       import StratifiedKFold, cross_validate
from sklearn.preprocessing         import StandardScaler
from sklearn.pipeline              import Pipeline
from sklearn.metrics               import make_scorer, f1_score, accuracy_score
from mne.decoding                  import CSP

# ── optional dependencies ─────────────────────────────────────────────────────

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("  [info] xgboost not installed — XGBoost classifier skipped")

try:
    from pyriemann.estimation    import Covariances
    from pyriemann.classification import MDM
    from pyriemann.tangentspace  import TangentSpace
    from pyriemann.utils.mean    import mean_covariance
    from pyriemann.utils.base    import invsqrtm
    HAS_RIEM = True
except ImportError:
    HAS_RIEM = False
    print("  [info] pyriemann not installed — Riemannian classifiers skipped")

# ── constants ─────────────────────────────────────────────────────────────────

N_FOLDS  = 10
FMIN, FMAX = 8.0, 30.0
N_PERMS  = 10_000


# ── feature helpers ───────────────────────────────────────────────────────────

def band_power(X, sfreq, fmin=FMIN, fmax=FMAX):
    """Log mean band power per channel — dimension-invariant across sfreq."""
    freqs, psd = signal.welch(X, fs=sfreq, nperseg=min(256, X.shape[-1]), axis=-1)
    mask = (freqs >= fmin) & (freqs <= fmax)
    return np.log10(np.mean(psd[:, :, mask], axis=-1) + 1e-10)


# ── pipeline builders ─────────────────────────────────────────────────────────

def build_trad_pipelines():
    """Traditional classifiers operating on flat (n_epochs, n_features) arrays."""
    pipes = {
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    RandomForestClassifier(
                n_estimators=200, max_features="sqrt",
                random_state=42, n_jobs=-1)),
        ]),
        "LDA": Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]),
    }
    if HAS_XGB:
        pipes["XGBoost"] = Pipeline([
            ("scaler", StandardScaler()),
            ("clf",    XGBClassifier(
                n_estimators=200, learning_rate=0.05, max_depth=4,
                subsample=0.8, colsample_bytree=0.8,
                eval_metric="logloss", random_state=42, n_jobs=-1,
                verbosity=0)),
        ])
    return pipes


def build_riem_pipelines():
    """Riemannian classifiers operating on raw (n_epochs, n_ch, n_times) arrays."""
    if not HAS_RIEM:
        return {}
    return {
        "MDM": Pipeline([
            ("cov", Covariances("lwf")),
            ("clf", MDM(metric="riemann", n_jobs=-1)),
        ]),
        "TS+LDA": Pipeline([
            ("cov", Covariances("lwf")),
            ("ts",  TangentSpace(metric="riemann")),
            ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]),
    }


# ── within-dataset CV ─────────────────────────────────────────────────────────

def _run_one(name, pipe, X, y, cv, scoring):
    scores = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1,
                            error_score="raise")
    acc = scores["test_accuracy"]
    f1  = scores["test_f1_macro"]
    print(f"    {name:<18} Acc={acc.mean():.3f}±{acc.std():.3f}  "
          f"F1={f1.mean():.3f}±{f1.std():.3f}")
    return {
        "accuracy_mean":  float(acc.mean()),
        "accuracy_std":   float(acc.std()),
        "f1_mean":        float(f1.mean()),
        "f1_std":         float(f1.std()),
        "accuracy_folds": acc.tolist(),
        "f1_folds":       f1.tolist(),
    }


def run_cv(X_feat, X_raw, y, n_folds=N_FOLDS):
    """Run all within-dataset classifiers; X_raw may be None if pyriemann absent."""
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    }
    results = {}

    print("  Traditional (PSD+CSP features):")
    for name, pipe in build_trad_pipelines().items():
        results[name] = _run_one(name, pipe, X_feat, y, cv, scoring)

    if X_raw is not None and HAS_RIEM:
        print("  Riemannian (covariance matrices):")
        for name, pipe in build_riem_pipelines().items():
            results[name] = _run_one(name, pipe, X_raw, y, cv, scoring)

    return results


# ── CORAL alignment ───────────────────────────────────────────────────────────

def coral_align(X_src, X_tgt, reg=1e-4):
    """
    CORrelation ALignment: transform X_src so its covariance matches X_tgt.
    Sun & Saenko, ECCV 2016.
    """
    d = X_src.shape[1]
    Cs = np.cov(X_src.T) + reg * np.eye(d)
    Ct = np.cov(X_tgt.T) + reg * np.eye(d)
    Cs_inv_sq = np.real(np.linalg.inv(scipy_sqrtm(Cs)))
    Ct_sq     = np.real(scipy_sqrtm(Ct))
    return X_src @ (Cs_inv_sq @ Ct_sq)


# ── Riemannian Alignment ──────────────────────────────────────────────────────

def riemannian_align(X_src, X_tgt):
    """
    Euclidean Alignment on SPD manifold: re-center each domain to identity mean.
    He et al., IEEE TNSRE 2020.
    X_src / X_tgt: (n, n_ch, n_times)
    """
    cov_src = Covariances("lwf").fit_transform(X_src)
    cov_tgt = Covariances("lwf").fit_transform(X_tgt)
    M_src = mean_covariance(cov_src, metric="riemann")
    M_tgt = mean_covariance(cov_tgt, metric="riemann")
    W_src = invsqrtm(M_src)   # (n_ch, n_ch) whitening matrix
    W_tgt = invsqrtm(M_tgt)
    X_src_al = np.array([W_src @ ep for ep in X_src])
    X_tgt_al = np.array([W_tgt @ ep for ep in X_tgt])
    return X_src_al, X_tgt_al


# ── permutation test ──────────────────────────────────────────────────────────

def permutation_test(y_true, y_pred, n_perm=N_PERMS, seed=42):
    """
    Test H0: classifier predictions are independent of true labels.
    Permutes y_true (keeping y_pred fixed) — no retraining needed.
    Returns (observed_acc, p_value, null_distribution).
    """
    rng = np.random.default_rng(seed)
    obs  = accuracy_score(y_true, y_pred)
    null = np.array([accuracy_score(rng.permutation(y_true), y_pred)
                     for _ in range(n_perm)])
    p_val = float(np.mean(null >= obs))
    return obs, p_val, null


# ── common channel utilities ──────────────────────────────────────────────────

def _common_ch(ch_a, ch_b):
    a_l = [c.lower() for c in ch_a]
    b_l = [c.lower() for c in ch_b]
    common = sorted(set(a_l) & set(b_l))
    return [a_l.index(c) for c in common], [b_l.index(c) for c in common], common


# ── cross-dataset transfer ────────────────────────────────────────────────────

def _transfer_features(X_tr, y_tr, sf_tr, X_te, sf_te):
    bp_tr = band_power(X_tr, sf_tr)
    bp_te = band_power(X_te, sf_te)
    csp = CSP(n_components=6, reg="ledoit_wolf", log=True)
    csp.fit(X_tr, y_tr)
    return (np.hstack([bp_tr, csp.transform(X_tr)]),
            np.hstack([bp_te, csp.transform(X_te)]))


def run_cross_dataset(healthy_pkl="data/healthy_epochs.pkl",
                      stroke_pkl="data/stroke_epochs.pkl"):
    with open(healthy_pkl, "rb") as f: h = pickle.load(f)
    with open(stroke_pkl,  "rb") as f: s = pickle.load(f)

    h_idx, s_idx, common = _common_ch(h["ch_names"], s["ch_names"])
    print(f"\n  Common EEG channels: {len(common)}")
    print(f"  (of {len(h['ch_names'])} healthy, {len(s['ch_names'])} stroke)")

    X_h = h["X"][:, h_idx, :]; y_h = h["y"].astype(int)
    X_s = s["X"][:, s_idx, :]; y_s = s["y"].astype(int)
    sf_h, sf_s = h["sfreq"], s["sfreq"]

    directions = {
        "H→S": (X_h, y_h, sf_h, X_s, y_s, sf_s),
        "S→H": (X_s, y_s, sf_s, X_h, y_h, sf_h),
    }

    cross, perms = {}, {}

    for direc, (X_tr, y_tr, sf_tr, X_te, y_te, sf_te) in directions.items():
        print(f"\n  [{direc}]  train={X_tr.shape[0]} → test={X_te.shape[0]}")
        cross[direc] = {}
        perms[direc] = {}

        feat_tr, feat_te = _transfer_features(X_tr, y_tr, sf_tr, X_te, sf_te)

        # ── Baseline ─────────────────────────────────────────────────────
        print("    — Baseline —")
        for name, pipe in build_trad_pipelines().items():
            pipe.fit(feat_tr, y_tr)
            y_pred = pipe.predict(feat_te)
            acc = float(accuracy_score(y_te, y_pred))
            f1  = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
            _, p, _ = permutation_test(y_te, y_pred)
            cross[direc][name] = {"accuracy": acc, "f1": f1}
            perms[direc][name] = {"p_value": p}
            print(f"      {name:<18} Acc={acc:.3f}  F1={f1:.3f}  p={p:.4f}")

        # ── CORAL ────────────────────────────────────────────────────────
        print("    — CORAL alignment —")
        feat_tr_c = coral_align(feat_tr, feat_te)
        for name, pipe in build_trad_pipelines().items():
            pipe.fit(feat_tr_c, y_tr)
            y_pred = pipe.predict(feat_te)
            acc = float(accuracy_score(y_te, y_pred))
            f1  = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
            key = name + "+CORAL"
            _, p, _ = permutation_test(y_te, y_pred)
            cross[direc][key] = {"accuracy": acc, "f1": f1}
            perms[direc][key] = {"p_value": p}
            print(f"      {name:<18} Acc={acc:.3f}  F1={f1:.3f}  p={p:.4f}")

        # ── Riemannian Alignment + MDM ───────────────────────────────────
        if HAS_RIEM:
            print("    — Riemannian Alignment + MDM —")
            X_tr_al, X_te_al = riemannian_align(X_tr, X_te)
            mdm_pipe = Pipeline([
                ("cov", Covariances("lwf")),
                ("clf", MDM(metric="riemann", n_jobs=-1)),
            ])
            mdm_pipe.fit(X_tr_al, y_tr)
            y_pred = mdm_pipe.predict(X_te_al)
            acc = float(accuracy_score(y_te, y_pred))
            f1  = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
            _, p, _ = permutation_test(y_te, y_pred)
            cross[direc]["MDM+RA"] = {"accuracy": acc, "f1": f1}
            perms[direc]["MDM+RA"] = {"p_value": p}
            print(f"      MDM+RA             Acc={acc:.3f}  F1={f1:.3f}  p={p:.4f}")

    return cross, perms


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    # ── Part A: within-dataset CV ─────────────────────────────────────────────
    print("=" * 60)
    print(f"STEP 4A: Within-Dataset Classification ({N_FOLDS}-Fold CV)")
    print("=" * 60)

    all_results = {}
    for i, group in enumerate(["healthy", "stroke"], start=1):
        print(f"\n[{i}/2] {group.capitalize()} ...")

        with open(f"data/{group}_features.pkl", "rb") as f:
            feat = pickle.load(f)
        X_feat, y = feat["X"], feat["y"].astype(int)
        print(f"  Trad features: {X_feat.shape}  Classes: {np.unique(y)}")

        X_raw = None
        if HAS_RIEM:
            with open(f"data/{group}_epochs.pkl", "rb") as f:
                ep = pickle.load(f)
            X_raw = ep["X"]
            print(f"  Raw epochs:    {X_raw.shape}")

        all_results[group] = run_cv(X_feat, X_raw, y)

    # Within-dataset gap summary
    trad_clfs = list(build_trad_pipelines().keys())
    riem_clfs = list(build_riem_pipelines().keys())
    all_clfs  = trad_clfs + riem_clfs

    print("\n" + "─" * 60)
    print("Within-dataset accuracy  (Healthy vs Stroke)")
    print("─" * 60)
    for clf in all_clfs:
        if clf in all_results["healthy"] and clf in all_results["stroke"]:
            h = all_results["healthy"][clf]["accuracy_mean"]
            s = all_results["stroke"][clf]["accuracy_mean"]
            print(f"  {clf:<18} H={h:.3f}  S={s:.3f}  gap={h-s:+.3f}")

    # ── Part B: cross-dataset transfer ────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4B: Cross-Dataset Transfer + Domain Adaptation")
    print("=" * 60)

    cross_results, perm_results = run_cross_dataset()
    all_results["cross_dataset"]      = cross_results
    all_results["permutation_tests"]  = perm_results

    # Transfer gap summary
    print("\n" + "─" * 60)
    print("Transfer accuracy & p-values")
    print("─" * 60)
    for direc in ["H→S", "S→H"]:
        print(f"\n  {direc}:")
        for key, val in cross_results[direc].items():
            p = perm_results[direc].get(key, {}).get("p_value", float("nan"))
            print(f"    {key:<24} Acc={val['accuracy']:.3f}  p={p:.4f}"
                  f"{'  *' if p < 0.05 else ''}")

    # Save
    with open("data/classification_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    # Publication summary table
    rows = []
    for group in ["healthy", "stroke"]:
        for clf in all_clfs:
            if clf not in all_results[group]:
                continue
            m = all_results[group][clf]
            rows.append({
                "Group":      group.capitalize(),
                "Classifier": clf,
                "Accuracy":   f"{m['accuracy_mean']:.3f} ± {m['accuracy_std']:.3f}",
                "F1 Score":   f"{m['f1_mean']:.3f} ± {m['f1_std']:.3f}",
            })

    for direc in ["H→S", "S→H"]:
        for key, val in cross_results[direc].items():
            p = perm_results[direc].get(key, {}).get("p_value", float("nan"))
            rows.append({
                "Group":      direc,
                "Classifier": key,
                "Accuracy":   f"{val['accuracy']:.3f}",
                "F1 Score":   f"{val['f1']:.3f}",
                "p-value":    f"{p:.4f}",
            })

    df = pd.DataFrame(rows)
    df.to_csv("data/results_summary.csv", index=False)
    print("\n" + df.to_string(index=False))
    print("\nStep 4 complete. Results in data/results_summary.csv")
