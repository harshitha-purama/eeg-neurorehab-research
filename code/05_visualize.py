"""
Step 5: Visualization and publication-ready output.

Figures produced (300 dpi PNG):
  results/fig1_accuracy_f1_bars.png    — grouped bar chart (accuracy + F1)
  results/fig2_fold_distributions.png  — box plots per classifier × group
  results/fig3_transfer_gap.png        — transfer learning gap bar chart

Tables:
  results/table_publication.csv        — LaTeX-ready comparison table
  results/table_transfer_gap.csv       — gap per classifier
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                          # headless in Codespaces
import matplotlib.pyplot as plt
import seaborn as sns

COLORS     = {"Healthy": "#2196F3", "Stroke": "#F44336"}
CLASSIFIERS = ["SVM", "Random Forest", "LDA"]
OUTPUT_DIR  = "results"


# ── figure helpers ────────────────────────────────────────────────────────────

def fig_accuracy_f1_bars(results):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x     = np.arange(len(CLASSIFIERS))
    width = 0.35

    for ax, (metric_key, std_key, ylabel) in zip(
        axes,
        [
            ("accuracy_mean", "accuracy_std", "Accuracy"),
            ("f1_mean",       "f1_std",       "F1 Score (Macro)"),
        ],
    ):
        for offset, group in zip([-width / 2, width / 2], ["healthy", "stroke"]):
            label = group.capitalize()
            means = [results[group][c][metric_key] for c in CLASSIFIERS]
            stds  = [results[group][c][std_key]    for c in CLASSIFIERS]
            ax.bar(
                x + offset, means, width,
                yerr=stds, capsize=5,
                label=label, color=COLORS[label],
                alpha=0.85, edgecolor="black", linewidth=0.5,
            )

        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Chance (50 %)")
        ax.set_xticks(x)
        ax.set_xticklabels(CLASSIFIERS, fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xlabel("Classifier", fontsize=12)
        ax.set_title(f"{ylabel}: Healthy vs Stroke", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "EEG Motor Imagery Classification — PhysioNet (Healthy) vs BNCI2014_001 (Stroke)\n"
        "10-fold stratified CV, mean ± std",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig1_accuracy_f1_bars.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def fig_fold_distributions(results):
    rows = []
    for group in ["healthy", "stroke"]:
        for clf in CLASSIFIERS:
            for val in results[group][clf]["accuracy_folds"]:
                rows.append({"Group": group.capitalize(), "Classifier": clf, "Accuracy": val})

    df  = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(
        data=df, x="Classifier", y="Accuracy", hue="Group",
        palette=COLORS, width=0.6, ax=ax,
        flierprops=dict(marker="o", markersize=4, alpha=0.5),
    )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy per Fold", fontsize=12)
    ax.set_xlabel("Classifier", fontsize=12)
    ax.set_title("Per-Fold Accuracy Distribution (10-Fold CV)", fontsize=13, fontweight="bold")
    ax.legend(title="Group", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig2_fold_distributions.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def fig_transfer_gap(results):
    gaps = [
        results["healthy"][c]["accuracy_mean"] - results["stroke"][c]["accuracy_mean"]
        for c in CLASSIFIERS
    ]
    colors = ["#4CAF50" if g >= 0 else "#F44336" for g in gaps]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(CLASSIFIERS, gaps, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    for bar, gap in zip(bars, gaps):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (0.003 if gap >= 0 else -0.015),
            f"{gap:+.3f}",
            ha="center", va="bottom", fontweight="bold", fontsize=12,
        )
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Accuracy Gap  (Healthy − Stroke)", fontsize=12)
    ax.set_xlabel("Classifier", fontsize=12)
    ax.set_title(
        "Transfer Learning Gap\n(Positive = Healthy outperforms Stroke)",
        fontsize=13, fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig3_transfer_gap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


def write_tables(results):
    rows = []
    for group in ["healthy", "stroke"]:
        for clf in CLASSIFIERS:
            m = results[group][clf]
            rows.append({
                "Group":                group.capitalize(),
                "Classifier":           clf,
                "Accuracy (mean ± std)": f"{m['accuracy_mean']:.3f} ± {m['accuracy_std']:.3f}",
                "F1 Score (mean ± std)": f"{m['f1_mean']:.3f} ± {m['f1_std']:.3f}",
            })

    pub = pd.DataFrame(rows)
    pub.to_csv(f"{OUTPUT_DIR}/table_publication.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR}/table_publication.csv")

    gap_rows = []
    for clf in CLASSIFIERS:
        h = results["healthy"][clf]["accuracy_mean"]
        s = results["stroke"][clf]["accuracy_mean"]
        gap_rows.append({"Classifier": clf, "Healthy": h, "Stroke": s, "Gap (H−S)": h - s})
    gap_df = pd.DataFrame(gap_rows)
    gap_df.to_csv(f"{OUTPUT_DIR}/table_transfer_gap.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR}/table_transfer_gap.csv")

    print("\n── Publication Table ──────────────────────────────────")
    print(pub.to_string(index=False))
    print("\n── Transfer Learning Gap ─────────────────────────────")
    print(gap_df.to_string(index=False))


# ── main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("STEP 5: Visualization & Tables")
    print("=" * 60)

    with open("data/classification_results.pkl", "rb") as f:
        results = pickle.load(f)

    print("\nGenerating figures ...")
    fig_accuracy_f1_bars(results)
    fig_fold_distributions(results)
    fig_transfer_gap(results)

    print("\nWriting tables ...")
    write_tables(results)

    print(f"\nStep 5 complete. All outputs in '{OUTPUT_DIR}/'")
