# Parkinson's Voice Variability Classification

**Research status:** Predefined experiments completed. Scientific reporting and full independent reproducibility verification remain separate activities.

**Disclaimer:** This is an exploratory machine-learning research project, not a clinically validated diagnostic system.

## Research Question

Does adding within-participant acoustic standard deviation (SD) to participant-level mean acoustic features improve Parkinson's disease (PD) classification for previously unseen participants?

The predefined primary comparison is **Mean+SD versus Mean-only**, using balanced accuracy and a PCA-20 Logistic Regression pipeline.

## Dataset

**Source:** [UCI Parkinson's Disease Classification — Dataset #470](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification)

- 252 participants: 188 PD and 64 healthy controls
- 756 sustained /a/ voice recordings
- Three recordings per participant
- 752 acoustic features per recording
- Target: PD status classification (0 = healthy, 1 = PD)

### Participant-Level Representations

| Representation | Dimensions | Description |
|---|---|---|
| Mean-only | 252 × 752 | Mean across each participant's three recordings |
| SD-only | 252 × 752 | Sample standard deviation (`ddof=1`) |
| Mean+SD | 252 × 1,504 | Concatenation of mean and SD features |

Each participant contributes one observation to model evaluation.

Participant identifiers, gender and labels are excluded from acoustic predictors.

## Experimental Methodology

The original protocol was frozen on **8 December 2026** and is available in `docs/experimental_protocol_v1.md`.

**Validation strategy**

- Stratified five-fold outer cross-validation
- Three repetitions using seeds 42, 1729 and 2026
- Three-fold inner cross-validation for hyperparameter selection
- Participant-independent training and testing
- Identical outer splits across representations
- Training-only preprocessing and model fitting

**Primary classifier**

`StandardScaler → PCA(20) → Logistic Regression`

Hyperparameter grid: `C = [0.01, 0.1, 1, 10]`

**Secondary classifier**

`StandardScaler → PCA(20) → RBF-SVM`

Hyperparameters: `C = [0.1, 10]` and `gamma = ["scale", "auto"]`

**Primary evaluation metric:** Balanced Accuracy

**Secondary evaluation:** AUROC, sensitivity analyses and approximate paired participant-bootstrap uncertainty.

## Primary Experimental Results

Mean balanced accuracy across 15 outer folds:

| Classifier | Mean-only | Mean+SD | SD-only |
|---|---:|---:|---:|
| Logistic Regression | 0.7422 | 0.7410 | 0.7597 |
| RBF-SVM | 0.6975 | 0.6973 | 0.6906 |

### Primary Incremental Comparison

**Logistic Regression**

- Participant/repeat-averaged BA difference: −0.000776
- Approximate 95% bootstrap interval: [−0.033189, +0.029591]

**RBF-SVM**

- Participant/repeat-averaged BA difference: +0.000166
- Approximate 95% bootstrap interval: [−0.030642, +0.030474]

The fold-mean and participant/repeat-averaged differences are distinct statistics and should not be interchanged.

### Sensitivity Analysis

| Configuration | Mean+SD − Mean-only BA |
|---|---:|
| PCA-10 | −0.0029 |
| PCA-40 | +0.0019 |
| SelectKBest-10 | +0.0028 |
| SelectKBest-20 | −0.0100 |
| SelectKBest-40 | −0.0003 |
| Excluding participant ID 37 | −0.0136 |

Small positive results in individual sensitivity settings do not establish a reliable overall incremental improvement.

## Exploratory Experiments

Additional classifiers and feature-combination strategies were investigated after examining the predefined results.

These included Extra Trees, L1 Logistic Regression, feature-selected RBF-SVM, Random Forest, Histogram Gradient Boosting and Late Fusion.

**Fixed 50/50 Late Fusion**

- Mean-only BA: approximately 0.7425
- Late Fusion BA: approximately 0.7515
- Observed improvement: +0.0090
- Approximate 95% bootstrap interval: [−0.0181, +0.0336]

Training-only fusion-weight optimization did not outperform the fixed-weight approach.

**Interpretation:** Late Fusion showed a small exploratory positive signal, but the uncertainty interval included zero. These findings were not prespecified and are not confirmatory evidence.

## Scientific Conclusion

Under the predefined evaluation protocol, adding within-participant SD features to mean acoustic features did not demonstrate a reliable improvement in participant-independent Parkinson's disease classification.

This finding does not establish that variability features are universally uninformative, that the compared models are equivalent, or that the results generalize to independently collected clinical cohorts.

## Repository Structure

| Path | Purpose |
|---|---|
| `src/representations.py` | Participant-level feature aggregation |
| `notebooks/01_participant_representations.ipynb` | Dataset inspection and feature representations |
| `notebooks/02_participant_independent_evaluation.ipynb` | Primary Logistic Regression experiments |
| `notebooks/03_rbf_svm_evaluation.ipynb` | Secondary RBF-SVM experiments |
| `notebooks/04_sensitivity_analyses.ipynb` | Prespecified sensitivity experiments |
| `results/` | Experimental result files |
| `docs/experimental_protocol_v1.md` | Frozen experimental protocol |
| `docs/scientific_research_report.md` | Scientific research report |
| `docs/reproducibility_and_deviations.md` | Reproducibility and protocol deviations |
| `requirements-reproduction.txt` | Audit-time dependency versions |

## Reproducibility

1. Download the original UCI #470 dataset.
2. Place `pd_speech_features.csv` in the `data/` directory.
3. Install the required Python dependencies.
4. Execute notebooks 01–04 in numerical order in a separate project copy.
5. Verify participant counts, folds, hyperparameters, out-of-fold predictions and evaluation metrics against the saved results.

A local audit recorded Python 3.13.9, NumPy 2.3.5, pandas 2.3.3, SciPy 1.16.3 and scikit-learn 1.7.2. These versions were recorded during the audit, not conclusively established as the original training environment.

Complete clean-environment reproduction has not yet been independently verified.

## Limitations

- Single-source cohort without external validation
- Three recordings per participant
- Class imbalance
- Limited sample size
- Sensitivity to dimensionality-reduction choices
- Approximate bootstrap uncertainty conditional on saved predictions
- Potential optimism from post-hoc exploratory model selection
- No established clinical diagnostic utility

## Research Integrity

The predefined primary results remain unchanged. Exploratory results are reported separately.

The frozen protocol specified `DummyClassifier(strategy="most_frequent")`, whereas the implemented baseline used `strategy="prior"`. This deviation is documented rather than retrospectively modifying the protocol.

This project investigates PD **classification**, not UPDRS severity regression.

## Dataset Reference

UCI Machine Learning Repository — [Parkinson's Disease Classification](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification).