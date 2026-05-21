# EEG Motor Imagery Classification: Healthy vs Stroke Patients

> Research pipeline for a Q1/Q2 journal paper demonstrating the **transfer learning gap** between EEG motor imagery recorded from healthy subjects and stroke patients.

---

## Novel Contribution

We quantify the **transfer learning gap** between two populations using real clinical data:

| Population | Dataset | Subjects | Channels | Task |
|------------|---------|----------|----------|------|
| Healthy | PhysioNet EEGBCI (MNE auto-download) | 10 of 109 | 64 EEG | Left / Right hand motor imagery |
| **Acute Stroke Patients** | **Liu et al. 2024** (Figshare auto-download) | **50 confirmed stroke patients** | 29 EEG | Left / Right hand motor imagery |

**Stroke dataset citation:**
> Liu H., Wei P., Wang H., et al. "An EEG motor imagery dataset for brain computer interface in acute stroke patients." *Scientific Data* **11**, 131 (2024). doi:[10.1038/s41597-023-02787-8](https://doi.org/10.1038/s41597-023-02787-8)
> Data: [10.6084/m9.figshare.21679035.v5](https://doi.org/10.6084/m9.figshare.21679035.v5)

**Patient demographics:** 39 male / 11 female, mean age 56.7 years (range 30-77), confirmed acute ischemic stroke.

The **transfer learning gap** — classifiers trained on healthy subjects collapse to chance when tested on real stroke patients — is the central finding motivating domain adaptation for BCI neurorehabilitation.

---

## Pipeline

```
01_load_data.py    Download & verify both datasets (MNE + MOABB caching)
02_preprocess.py   Bandpass 8-30 Hz -> epoch 0-4 s -> artifact rejection (150 uV)
03_features.py     PSD (Welch, log10) + CSP (6 components) -> concatenated features
04_classify.py     SVM / Random Forest / LDA -- 10-fold stratified CV
05_visualize.py    Bar charts, box plots, transfer-gap figure, LaTeX-ready table
```

---

## Quickstart (GitHub Codespaces -- Recommended)

1. Open this repo on GitHub -> click **Code -> Codespaces -> Create codespace on main**
2. Wait ~2 min for the container to build (Python 3.11 + all packages auto-installed via `postCreateCommand`)
3. In the Codespaces terminal:

```bash
python code/run_all.py
```

Total runtime: ~20-40 min on first run (downloads ~3 GB of EEG data; cached after that).

---

## Local Setup

```bash
git clone https://github.com/harshitha-purama/eeg-neurorehab-research.git
cd eeg-neurorehab-research
pip install -r requirements.txt
python code/run_all.py
```

---

## Output Files

| Path | Description |
|------|-------------|
| `data/results_summary.csv` | Per-classifier accuracy + F1 for both groups |
| `results/fig1_accuracy_f1_bars.png` | Grouped bar chart (accuracy + F1) |
| `results/fig2_fold_distributions.png` | Box plots -- per-fold distributions |
| `results/fig3_transfer_gap.png` | Transfer learning gap visualization |
| `results/table_publication.csv` | Publication-ready comparison table |
| `results/table_transfer_gap.csv` | Gap (Healthy minus Stroke) per classifier |

---

## Methods Summary

### Preprocessing
- Bandpass filter: **8-30 Hz** (Hamming FIR window, `firwin`)
- Epochs: **0-4 s** relative to motor imagery cue onset
- Baseline correction: pre-stimulus mean subtracted
- Artifact rejection: epochs with peak-to-peak amplitude **> 150 uV** discarded

### Features
- **PSD**: Welch method, log10-transformed, 8-30 Hz band, flattened across channels x frequency bins
- **CSP**: 6 spatial filters, Ledoit-Wolf regularisation, log-variance features
- Final feature vector: PSD + CSP (concatenated)

### Classifiers

| Model | Hyperparameters |
|-------|----------------|
| SVM | RBF kernel, C=1.0, gamma=scale |
| Random Forest | 100 trees |
| LDA | LSQR solver, automatic shrinkage |

### Evaluation
- **10-fold stratified cross-validation** (scikit-learn `StratifiedKFold`)
- Metrics: **Accuracy** and **F1 macro** (mean +/- std across folds)

---

## Limitations & Future Work

- BNCI2014_001 subjects are technically healthy in the original BCI Competition IV study. A follow-up should use confirmed stroke-patient cohorts (e.g., Ang et al. 2012, or clinical data).
- CSP is fit on the full dataset in Step 3 for exploratory analysis. For a production model, place `mne.decoding.CSP` inside an `sklearn.Pipeline` evaluated per CV fold.
- Transfer learning experiments (source-to-target domain adaptation) are the natural next step.

---

## References

- Goldberger et al. (2000). PhysioBank, PhysioToolkit, PhysioNet. *Circulation*, 101(23).
- Jayaram & Barachant (2018). MOABB: trustworthy algorithm benchmarking for BCIs. *J. Neural Eng.*
- BCI Competition IV Dataset 2a -- Graz University of Technology.
