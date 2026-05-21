"""
Step 5: Visualization and publication-ready output.

Figures (300 dpi PNG):
  fig1  — within-dataset accuracy & F1 (all classifiers)
  fig2  — per-fold box plots
  fig3  — within-dataset accuracy gap
  fig4  — cross-dataset: baseline vs CORAL vs RA+MDM
  fig5  — permutation test p-values (significance heatmap)

Tables (CSV):
  table_publication.csv    — within-dataset results
  table_transfer.csv       — transfer accuracy + p-values
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

OUTPUT_DIR = "results"

# ── colour palette ────────────────────────────────────────────────────────────
GRP_COLORS = {"Healthy": "#2196F3", "Stroke": "#F44336"}

TRAD_CLFS  = ["SVM", "Random Forest", "LDA", "XGBoost"]
RIEM_CLFS  = ["MDM", "TS+LDA"]


def _present_clfs(results, group):
    """Return classifiers actually present in results for a group."""
    order = TRAD_CLFS + RIEM_CLFS
    return [c for c in order if c in results.get(group, {})]


# ── fig 1: within-dataset accuracy & F1 ──────────────────────────────────────

def fig_accuracy_f1_bars(results):
    clfs   = _present_clfs(results, "healthy")
    n      = len(clfs)
    x      = np.arange(n)
    width  = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(max(14, n * 2.2), 5.5))

    for ax, (mk, sk, ylabel) in zip(
        axes,
        [("accuracy_mean", "accuracy_std", "Accuracy"),
         ("f1_mean",       "f1_std",       "F1 Score (Macro)")],
    ):
        for offset, group in zip([-width / 2, width / 2], ["healthy", "stroke"]):
            label = group.capitalize()
            means = [results[group].get(c, {}).get(mk, 0) for c in clfs]
            stds  = [results[group].get(c, {}).get(sk, 0) for c in clfs]
            ax.bar(x + offset, means, width, yerr=stds, capsize=4,
                   label=label, color=GRP_COLORS[label],
                   alpha=0.85, edgecolor="black", linewidth=0.5)

        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8,
                   label="Chance (50 %)")
        ax.set_xticks(x)
        ax.set_xticklabels(clfs, fontsize=9, rotation=25, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xlabel("Classifier", fontsize=12)
        ax.set_title(f"{ylabel}: Healthy vs Stroke", fontsize=12,
                     fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        # Divider between traditional and Riemannian
        n_trad = sum(1 for c in clfs if c in TRAD_CLFS)
        if n_trad < n:
            ax.axvline(n_trad - 0.5, color="black", linewidth=1,
                       linestyle=":", alpha=0.5)
            ax.text(n_trad - 0.5 + 0.05, 1.04, "Riemannian →",
                    fontsize=7.5, color="gray", va="top")

    fig.suptitle(
        "EEG Motor Imagery — PhysioNet (Healthy) vs Liu et al. 2024 (Acute Stroke)\n"
        "10-fold stratified CV, mean ± std",
        fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig1_accuracy_f1_bars.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── fig 2: per-fold box plots ─────────────────────────────────────────────────

def fig_fold_distributions(results):
    clfs = _present_clfs(results, "healthy")
    rows = []
    for group in ["healthy", "stroke"]:
        for clf in clfs:
            if clf not in results[group]:
                continue
            for val in results[group][clf]["accuracy_folds"]:
                rows.append({"Group": group.capitalize(),
                             "Classifier": clf, "Accuracy": val})

    df  = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(max(12, len(clfs) * 1.8), 5.5))
    sns.boxplot(data=df, x="Classifier", y="Accuracy", hue="Group",
                palette=GRP_COLORS, width=0.55, ax=ax,
                flierprops=dict(marker="o", markersize=3, alpha=0.4))
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy per Fold", fontsize=12)
    ax.set_xlabel("Classifier", fontsize=12)
    ax.set_title("Per-Fold Accuracy Distribution (10-Fold CV)",
                 fontsize=13, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.legend(title="Group", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig2_fold_distributions.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── fig 3: within-dataset gap ─────────────────────────────────────────────────

def fig_within_gap(results):
    clfs  = _present_clfs(results, "healthy")
    gaps  = [results["healthy"][c]["accuracy_mean"] -
             results["stroke"][c]["accuracy_mean"] for c in clfs]
    colors = ["#4CAF50" if g >= 0 else "#F44336" for g in gaps]

    fig, ax = plt.subplots(figsize=(max(9, len(clfs) * 1.5), 5))
    bars = ax.bar(clfs, gaps, color=colors, edgecolor="black",
                  linewidth=0.5, alpha=0.85)
    for bar, g in zip(bars, gaps):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.003 if g >= 0 else -0.018),
                f"{g:+.3f}", ha="center", va="bottom",
                fontweight="bold", fontsize=10)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("Accuracy Gap  (Healthy − Stroke)", fontsize=12)
    ax.set_xlabel("Classifier", fontsize=12)
    ax.set_title("Within-Dataset Accuracy Gap\n(positive = healthy easier to classify)",
                 fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig3_transfer_gap.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── fig 4: cross-dataset transfer (baseline vs CORAL vs RA+MDM) ───────────────

def fig_transfer_comparison(results):
    cross = results.get("cross_dataset", {})
    perms = results.get("permutation_tests", {})
    if not cross:
        print("  (Skipping fig4 — no cross_dataset results)")
        return

    trad_clfs = [c for c in TRAD_CLFS
                 if c in cross.get("H→S", {})]
    methods   = (
        trad_clfs +
        [c + "+CORAL" for c in trad_clfs] +
        (["MDM+RA"] if "MDM+RA" in cross.get("H→S", {}) else [])
    )

    CMAP = {}
    blues = plt.cm.Blues(np.linspace(0.45, 0.85, len(trad_clfs)))
    greens = plt.cm.Greens(np.linspace(0.45, 0.85, len(trad_clfs)))
    for clf, b, g in zip(trad_clfs, blues, greens):
        CMAP[clf]          = b
        CMAP[clf + "+CORAL"] = g
    CMAP["MDM+RA"] = "#FF9800"

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    for ax, direc in zip(axes, ["H→S", "S→H"]):
        if direc not in cross:
            continue
        x = np.arange(len(methods))
        accs = [cross[direc].get(m, {}).get("accuracy", 0) for m in methods]
        bars = ax.bar(x, accs, color=[CMAP.get(m, "gray") for m in methods],
                      edgecolor="black", linewidth=0.5, alpha=0.88)

        for xi, (m, acc) in enumerate(zip(methods, accs)):
            p = perms.get(direc, {}).get(m, {}).get("p_value", 1.0)
            star = "***" if p < 0.001 else ("**" if p < 0.01 else
                   ("*" if p < 0.05 else ""))
            label = f"{acc:.2f}{star}"
            ax.text(xi, acc + 0.008, label, ha="center", va="bottom",
                    fontsize=7.5, fontweight="bold" if star else "normal",
                    rotation=90)

        ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.9,
                   label="Chance (50 %)")
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=40, ha="right", fontsize=8)
        ax.set_ylim(0, 1.18)
        ax.set_title(f"{direc} Transfer", fontsize=13, fontweight="bold")
        ax.set_xlabel("Method", fontsize=11)
        ax.grid(axis="y", alpha=0.3)

        # Dividers between method groups
        n_t = len(trad_clfs)
        ax.axvline(n_t - 0.5,         color="navy",  linewidth=1, linestyle=":")
        if "MDM+RA" in methods:
            ax.axvline(2 * n_t - 0.5, color="darkorange", linewidth=1, linestyle=":")
        ax.text(n_t / 2 - 0.5,       1.13, "Baseline",    ha="center",
                fontsize=9, color="navy")
        ax.text(n_t + n_t / 2 - 0.5, 1.13, "+CORAL",      ha="center",
                fontsize=9, color="green")
        if "MDM+RA" in methods:
            ax.text(2 * n_t + 0.1,   1.13, "RA+MDM",      ha="center",
                    fontsize=9, color="darkorange")

    axes[0].set_ylabel("Accuracy", fontsize=12)
    axes[0].legend(fontsize=9, loc="upper right")

    fig.suptitle(
        "Cross-Dataset Transfer: Baseline vs CORAL vs Riemannian Alignment\n"
        "* p<0.05   ** p<0.01   *** p<0.001  (permutation test, n=10 000)",
        fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig4_transfer_comparison.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── fig 5: permutation p-value heatmap ───────────────────────────────────────

def fig_permutation_heatmap(results):
    perms = results.get("permutation_tests", {})
    if not perms:
        print("  (Skipping fig5 — no permutation test results)")
        return

    directions = list(perms.keys())
    methods    = sorted(set(k for d in directions for k in perms[d]))

    data = np.array([[perms[d].get(m, {}).get("p_value", 1.0)
                      for d in directions]
                     for m in methods])

    fig, ax = plt.subplots(figsize=(5, max(4, len(methods) * 0.55)))
    im = ax.imshow(data, cmap="RdYlGn_r", vmin=0, vmax=0.1, aspect="auto")

    ax.set_xticks(range(len(directions)))
    ax.set_xticklabels(directions, fontsize=11)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=9)

    for i, m in enumerate(methods):
        for j, d in enumerate(directions):
            p = perms[d].get(m, {}).get("p_value", 1.0)
            star = ("***" if p < 0.001 else
                    "**"  if p < 0.01  else
                    "*"   if p < 0.05  else "n.s.")
            ax.text(j, i, f"{p:.3f}\n{star}", ha="center", va="center",
                    fontsize=8, color="black" if p > 0.02 else "white")

    plt.colorbar(im, ax=ax, label="p-value", fraction=0.046, pad=0.04)
    ax.set_title("Transfer Learning Significance\n(permutation test, H₀: at chance)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    out = f"{OUTPUT_DIR}/fig5_permutation_pvalues.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out}")


# ── tables ────────────────────────────────────────────────────────────────────

def write_tables(results):
    cross = results.get("cross_dataset", {})
    perms = results.get("permutation_tests", {})

    # Within-dataset
    clfs  = _present_clfs(results, "healthy")
    rows  = []
    for group in ["healthy", "stroke"]:
        for clf in clfs:
            if clf not in results[group]:
                continue
            m = results[group][clf]
            rows.append({
                "Group":      group.capitalize(),
                "Classifier": clf,
                "Type":       "Riemannian" if clf in RIEM_CLFS else "Traditional",
                "Accuracy (mean ± std)": f"{m['accuracy_mean']:.3f} ± {m['accuracy_std']:.3f}",
                "F1 Score (mean ± std)": f"{m['f1_mean']:.3f} ± {m['f1_std']:.3f}",
            })
    pub = pd.DataFrame(rows)
    pub.to_csv(f"{OUTPUT_DIR}/table_publication.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR}/table_publication.csv")

    # Transfer
    if cross:
        xfer_rows = []
        for direc in ["H→S", "S→H"]:
            for key, val in cross[direc].items():
                p = perms.get(direc, {}).get(key, {}).get("p_value", float("nan"))
                sig = ("***" if p < 0.001 else "**" if p < 0.01
                       else "*" if p < 0.05 else "n.s.")
                xfer_rows.append({
                    "Direction":  direc,
                    "Method":     key,
                    "Accuracy":   f"{val['accuracy']:.3f}",
                    "F1":         f"{val['f1']:.3f}",
                    "p-value":    f"{p:.4f}",
                    "Sig.":       sig,
                })
        xfer = pd.DataFrame(xfer_rows)
        xfer.to_csv(f"{OUTPUT_DIR}/table_transfer.csv", index=False)
        print(f"  Saved: {OUTPUT_DIR}/table_transfer.csv")

    print("\n── Within-Dataset Results ─────────────────────────────")
    print(pub.to_string(index=False))
    if cross:
        print("\n── Transfer Learning Results ──────────────────────────")
        print(xfer.to_string(index=False))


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
    fig_within_gap(results)
    fig_transfer_comparison(results)
    fig_permutation_heatmap(results)

    print("\nWriting tables ...")
    write_tables(results)

    print(f"\nStep 5 complete. All outputs in '{OUTPUT_DIR}/'")
