# Does a decoder trained on healthy people work after stroke?

Motor-imagery brain-computer interfaces are often developed on healthy volunteers. This project trains a left/right-hand decoder on healthy people and tests it on acute stroke patients, using two public EEG datasets.

## Main result

Every test is on people the decoder has never seen. Chance is 50%.

| Trained on | Tested on | People tested | No adaptation | With per-person adaptation (95% CI) |
|---|---|---|---|---|
| Healthy | Unseen healthy | 100 | 63.2% | **70.8%** (68.0 to 73.6) |
| Healthy | Stroke | 46 | 52.8% | **53.1%** (50.4 to 56.0) |
| Stroke | Unseen stroke | 46 | 51.0% | **50.8%** (48.3 to 53.3) |

The healthy-trained decoder stayed close to chance on stroke patients. Training on other stroke patients did not help.

![Accuracy for each person in each test](results/transfer.png)

## What this does and does not show

- **The gap cannot be put down to stroke alone.** The two datasets also differ in equipment, instructions and number of trials.
- **Training on stroke patients was not a fix.** It scored no better than chance here, with fewer people to learn from (46 instead of 100).
- **Results vary widely.** Individual healthy people range from below chance to about 98%.
- **The healthy-to-stroke score is only slightly above chance** (p = 0.012 without adaptation, 0.045 with it, not corrected for multiple tests).
- Only one simple decoder was tested. A different method may do better.
- Adaptation uses all of a person's unlabelled trials at once, so it is not a live simulation.

## Data

| Group | Dataset | Used | Task |
|---|---|---|---|
| Healthy | [PhysioNet EEGBCI](https://physionet.org/content/eegmmidb/1.0.0/), runs 4, 8, 12 | 100 of 109 | Imagined left/right fist |
| Acute stroke | [Liu et al. 2024](https://doi.org/10.1038/s41597-023-02787-8) | 46 of 50 | Imagined left/right grasp, 40 trials |

**Left out:** healthy participants 88, 92, 100 and 104 (different timing or sampling rate) and 13, 24, 48, 99 and 109 (too few clean trials); stroke patients 13, 18, 20 and 43 (recordings did not give exactly 40 imagery cues, so trials could not be matched to hands). Counts for everyone are in [`results/trials.csv`](results/trials.csv).

## Method

1. Keep the EEG channels both datasets share, filter 8 to 30 Hz, and take 0 to 4 s after each imagery cue.
2. Re-reference to the average and drop trials above 150 µV.
3. Compute each trial's covariance, scaled so that recording units do not matter.
4. Decode with common spatial patterns (6 filters) and linear discriminant analysis.
5. **Within a group,** use 10-fold cross-validation split by person. **Across groups,** train on all healthy people and test on each stroke patient.
6. **Adaptation:** re-centre each person's trials using their own EEG, without labels.

Scores are balanced accuracy, averaged over people. Confidence intervals come from resampling people.

## Correction to the earlier version

Earlier code read the stroke trigger codes 1 and 2 as left and right hand. They mark the **stage** of each trial (1 = instruction, 2 = imagery, 3 = break), so the "left/right" test was really comparing two stages. The hand is now read from the dataset's events file. No results from the earlier version should be used.

## Run it

Open [`notebooks/stroke_transfer.ipynb`](notebooks/stroke_transfer.ipynb) in Google Colab and choose **Runtime > Run all**. It downloads both datasets and reproduces the results above.

## Repository layout

```
notebooks/stroke_transfer.ipynb   main analysis
results/summary.csv               group results
results/per_person.csv            accuracy for each person
results/trials.csv                trials kept, and who was left out
results/transfer.png              figure
code/                             earlier exploratory pipeline
```

The scripts in `code/` now use the corrected labels but have not been rerun. Their within-group scores would also be too high: spatial filters are fitted on all trials, and the same person can appear in both training and testing. Use the notebook for results.

## Next steps

- Test stronger decoders, and a small amount of calibration data from each patient.
- Repeat on a second stroke dataset.
- Check whether accuracy relates to the affected side or severity.

## References

- Liu H, Wei P, Wang H, et al. (2024). An EEG motor imagery dataset for brain computer interface in acute stroke patients. *Scientific Data* 11, 131. [doi:10.1038/s41597-023-02787-8](https://doi.org/10.1038/s41597-023-02787-8)
- Schalk G, et al. (2004). BCI2000: a general-purpose brain-computer interface (BCI) system. *IEEE Trans. Biomed. Eng.* 51(6), 1034-1043.
- Goldberger AL, et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23), e215-e220.
