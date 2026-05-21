"""
Step 5: Visualization and publication-ready output.

Figures (300 dpi PNG):
  fig1_accuracy_f1_bars.png       — within-dataset grouped bar chart
  fig2_fold_distributions.png     — per-fold box plots
  fig3_transfer_gap.png           — within-dataset accuracy gap
  fig4_cross_dataset_transfer.png — THE KEY FIGURE: within vs cross-dataset accuracy
                                    showing the true transfer learning gap

Tables:
  table_publication.csv    — within-dataset results (LaTeX-ready)
  table_cross_dataset.csv  — cross-dataset transfer results
  table_transfer_gap.csv   — complete gap analysis
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

COLORS      = {"Healthy": "#2196F3", "Stroke": "#F44336"}
CLASSIFIERS = ["SVM", "Random Forest", "LDA"]
OUTPUT_DIR  = "results"


# ── existing figures (unchanged) ──────────────────────────────────────────────

def fig_accuracy_f1_bars(results):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x, width = np.arange(len(CLASSIFIERS)), 0.35

    for ax, (metric_key, std_key, ylabel) in zip(
        axes,
        [("accuracy_mean", "accuracy_std", "Accuracy"),
         ("f1_mean",       "f1_std",       "F1 Score (Macro)")],
    ):
        for offset, group in zip([-width / 2, width / 2], ["healthy", "stroke"]):
            label = group.capitalize()
            means = [results[group][c][metric_key] for c in CLASSIFIERS]
            stds  = [results[group][c][std_key]    for c in CLASSIFIERS]
            ax.bar(x + offset, means, width, yerr=stds, capsize=5,
                   label=label, color=COLORS[label],
                   alpha=0.85, edgecolor="black", linewidth=0.5)

        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="Chance (50 %)")
        ax.set_xticks(x); ax.set_xticklabels(CLASSIFIERS, fontsize=11)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(ylabel, fontsize=12); ax.set_xlabel("Classifier", fontsize=12)
        ax.set_title(f"{ylabel}: Healthy vs Stroke", fontsize=13, fontweight="bold")
        ax.legend(fontsize=10); ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "EEG Motor Imagery — PhysioNet (Healthy) vs Liu et al. 2024 (Acute Stroke)\n"
        "10-fold stratified CV, mean ± std",
        fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig1_accuracy_f1_bars.png"
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {out}")


def fig_fold_distributions(results):
    rows = []
    for group in ["healthy", "stroke"]:
        for clf in CLASSIFIERS:
            for val in results[group][clf]["accuracy_folds"]:
                rows.append({"Group": group.capitalize(), "Classifier": clf, "Accuracy": val})

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.boxplot(data=df, x="Classifier", y="Accuracy", hue="Group",
                palette=COLORS, width=0.6, ax=ax,
                flierprops=dict(marker="o", markersize=4, alpha=0.5))
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy per Fold", fontsize=12); ax.set_xlabel("Classifier", fontsize=12)
    ax.set_title("Per-Fold Accuracy Distribution (10-Fold CV)", fontsize=13, fontweight="bold")
    ax.legend(title="Group", fontsize=10); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig2_fold_distributions.png"
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {out}")


def fig_transfer_gap(results):
    gaps   = [results["healthy"][c]["accuracy_mean"] - results["stroke"][c]["accuracy_mean"]
              for c in CLASSIFIERS]
    colors = ["#4CAF50" if g >= 0 else "#F44336" for g in gaps]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(CLASSIFIERS, gaps, color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    for bar, gap in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.003 if gap >= 0 else -0.015),
                f"{gap:+.3f}", ha="center", va="bottom", fontweight="bold", fontsize=12)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Accuracy Gap  (Healthy − Stroke)", fontsize=12)
    ax.set_xlabel("Classifier", fontsize=12)
    ax.set_title("Within-Dataset Gap\n(Healthy CV − Stroke CV)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig3_transfer_gap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {out}")


# ── NEW: cross-dataset figure ─────────────────────────────────────────────────

def fig_cross_dataset_transfer(results):
    """
    The key paper figure: compares within-dataset CV accuracy against
    cross-dataset transfer accuracy for each classifier.

    Four bars per classifier:
      Within-H   — healthy 10-fold CV (upper bound, same-domain)
      H→S        — train healthy, test stroke
      Within-S   — stroke  10-fold CV (upper bound, same-domain)
      S→H        — train stroke,  test healthy
    """
    cross = results["cross_dataset"]

    CMAP = {
        "Within-H": "#2196F3",   # blue  — healthy within
        "H→S":      "#90CAF9",   # light blue  — healthy→stroke transfer
        "Within-S": "#F44336",   # red   — stroke  within
        "S→H":      "#EF9A9A",   # light red   — stroke→healthy transfer
    }
    bar_keys = ["Within-H", "H→S", "Within-S", "S→H"]

    def acc(key, clf):
        if key == "Within-H":
            return results["healthy"][clf]["accuracy_mean"], results["healthy"][clf]["accuracy_std"]
        if key == "Within-S":
            return results["stroke"][clf]["accuracy_mean"],  results["stroke"][clf]["accuracy_std"]
        return cross[key][clf]["accuracy"], None

    x     = np.arange(len(CLASSIFIERS))
    width = 0.2
    offsets = np.linspace(-1.5 * width, 1.5 * width, 4)

    fig, ax = plt.subplots(figsize=(13, 6))

    for offset, key in zip(offsets, bar_keys):
        means, stds = zip(*[acc(key, c) for c in CLASSIFIERS])
        err = [s if s is not None else 0 for s in stds]
        ax.bar(x + offset, means, width,
               yerr=err, capsize=4,
               label=key, color=CMAP[key],
               alpha=0.9, edgecolor="black", linewidth=0.5)

        # Annotate bar values
        for xi, (m, e) in zip(x + offset, zip(means, err)):
            ax.text(xi, m + (e or 0) + 0.008, f"{m:.2f}",
                    ha="center", va="bottom", fontsize=7.5, rotation=90)

    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, label="Chance level (50 %)")
    ax.set_xticks(x); ax.set_xticklabels(CLASSIFIERS, fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_xlabel("Classifier", fontsize=12)
    ax.set_title(
        "True Transfer Learning Gap\n"
        "Within-domain CV vs Cross-domain Transfer (H→S and S→H)",
        fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, ncol=2, loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    # Annotate drop arrows for H→S
    for xi, clf in zip(x, CLASSIFIERS):
        within = results["healthy"][clf]["accuracy_mean"]
        xfer   = cross["H→S"][clf]["accuracy"]
        drop   = within - xfer
        if abs(drop) > 0.01:
            mid_x = xi + offsets[0] + (offsets[1] - offsets[0]) / 2
            ax.annotate("", xy=(xi + offsets[1], xfer + 0.01),
                        xytext=(xi + offsets[0], within - 0.01),
                        arrowprops=dict(arrowstyle="->", color="navy", lw=1.5))
            ax.text(mid_x - 0.06, (within + xfer) / 2, f"Δ{drop:+.2f}",
                    fontsize=8, color="navy", ha="center", fontweight="bold")

    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig4_cross_dataset_transfer.png"
    fig.savefig(out, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved: {out}")


# ── tables ────────────────────────────────────────────────────────────────────

def write_tables(results):
    cross = results.get("cross_dataset", {})

    # Within-dataset publication table
    within_rows = []
    for group in ["healthy", "stroke"]:
        for clf in CLASSIFIERS:
            m = results[group][clf]
            within_rows.append({
                "Group":      group.capitalize(),
                "Classifier": clf,
                "Accuracy (mean ± std)": f"{m['accuracy_mean']:.3f} ± {m['accuracy_std']:.3f}",
                "F1 Score (mean ± std)": f"{m['f1_mean']:.3f} ± {m['f1_std']:.3f}",
            })
    pub = pd.DataFrame(within_rows)
    pub.to_csv(f"{OUTPUT_DIR}/table_publication.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR}/table_publication.csv")

    # Cross-dataset table
    if cross:
        xfer_rows = []
        for direction in ["H→S", "S→H"]:
            for clf in CLASSIFIERS:
                m = cross[direction][clf]
                xfer_rows.append({
                    "Direction":  direction,
                    "Classifier": clf,
                    "Accuracy":   f"{m['accuracy']:.3f}",
                    "F1 Score":   f"{m['f1']:.3f}",
                })
        xfer_df = pd.DataFrame(xfer_rows)
        xfer_df.to_csv(f"{OUTPUT_DIR}/table_cross_dataset.csv", index=False)
        print(f"  Saved: {OUTPUT_DIR}/table_cross_dataset.csv")

        # Full gap table
        gap_rows = []
        for clf in CLASSIFIERS:
            h_cv = results["healthy"][clf]["accuracy_mean"]
            s_cv = results["stroke"][clf]["accuracy_mean"]
            hs   = cross["H→S"][clf]["accuracy"]
            sh   = cross["S→H"][clf]["accuracy"]
            gap_rows.append({
                "Classifier": clf,
                "Within-H (CV)": f"{h_cv:.3f}",
                "H→S Transfer":  f"{hs:.3f}",
                "Drop (H→S)":    f"{h_cv - hs:+.3f}",
                "Within-S (CV)": f"{s_cv:.3f}",
                "S→H Transfer":  f"{sh:.3f}",
                "Drop (S→H)":    f"{s_cv - sh:+.3f}",
            })
        gap_df = pd.DataFrame(gap_rows)
        gap_df.to_csv(f"{OUTPUT_DIR}/table_transfer_gap.csv", index=False)
        print(f"  Saved: {OUTPUT_DIR}/table_transfer_gap.csv")

    print("\n── Within-Dataset Results ─────────────────────────────")
    print(pub.to_string(index=False))
    if cross:
        print("\n── Cross-Dataset Transfer ─────────────────────────────")
        print(xfer_df.to_string(index=False))
        print("\n── Full Transfer Gap Analysis ─────────────────────────")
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

    if "cross_dataset" in results:
        fig_cross_dataset_transfer(results)
    else:
        print("  (Skipping fig4 — cross_dataset results not found in pkl)")

    print("\nWriting tables ...")
    write_tables(results)

    print(f"\nStep 5 complete. All outputs in '{OUTPUT_DIR}/'")
