"""
Step 4: Classification with 10-fold stratified cross-validation.

Classifiers:
  - SVM  (RBF kernel, C=1.0, gamma=scale)
  - Random Forest (100 trees)
  - LDA  (LSQR solver, automatic shrinkage)

Metrics per fold:
  - Accuracy
  - F1 score (macro-averaged, class-imbalance robust)

Output:
  data/classification_results.pkl  — nested dict [group][classifier]
  data/results_summary.csv         — formatted table for quick inspection
"""

import os
import pickle
import numpy as np
import pandas as pd

from sklearn.svm                     import SVC
from sklearn.ensemble                import RandomForestClassifier
from sklearn.discriminant_analysis   import LinearDiscriminantAnalysis
from sklearn.model_selection         import StratifiedKFold, cross_validate
from sklearn.preprocessing           import StandardScaler
from sklearn.pipeline                import Pipeline
from sklearn.metrics                 import make_scorer, f1_score


N_FOLDS = 10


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
        acc  = scores["test_accuracy"]
        f1   = scores["test_f1_macro"]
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


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("=" * 60)
    print(f"STEP 4: Classification ({N_FOLDS}-Fold Stratified CV)")
    print("=" * 60)

    all_results = {}

    for i, group in enumerate(["healthy", "stroke"], start=1):
        print(f"\n[{i}/2] {group.capitalize()} ...")
        with open(f"data/{group}_features.pkl", "rb") as f:
            data = pickle.load(f)

        X, y = data["X"], data["y"]
        print(f"  Samples={X.shape[0]}, Features={X.shape[1]}, Classes={np.unique(y)}")
        all_results[group] = run_cv(X, y)

    # Save full results
    with open("data/classification_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    # Build summary DataFrame
    rows = []
    for group, clf_results in all_results.items():
        for clf, m in clf_results.items():
            rows.append({
                "Group":      group.capitalize(),
                "Classifier": clf,
                "Accuracy":   f"{m['accuracy_mean']:.3f} ± {m['accuracy_std']:.3f}",
                "F1 Score":   f"{m['f1_mean']:.3f} ± {m['f1_std']:.3f}",
                "_acc":       m["accuracy_mean"],
                "_f1":        m["f1_mean"],
            })

    df = pd.DataFrame(rows)

    # Transfer learning gap
    print("\n" + "=" * 60)
    print("TRANSFER LEARNING GAP  (Healthy accuracy − Stroke accuracy)")
    print("=" * 60)
    for clf in ["SVM", "Random Forest", "LDA"]:
        h = all_results["healthy"][clf]["accuracy_mean"]
        s = all_results["stroke"][clf]["accuracy_mean"]
        print(f"  {clf:<16} Healthy={h:.3f}  Stroke={s:.3f}  Gap={h - s:+.3f}")

    # Print publication table
    pub = df[["Group", "Classifier", "Accuracy", "F1 Score"]]
    print("\n" + pub.to_string(index=False))
    df.to_csv("data/results_summary.csv", index=False)
    print("\nStep 4 complete. Results in data/results_summary.csv")
