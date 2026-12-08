# Experimental Protocol v1 — Parkinson's Voice Variability Classification (UCI #470)

**Protocol date:** 8 December 2026  
**Status:** Pre-specified exploratory protocol; not yet implemented or executed  
**Repository:** `WaqasGurmani/parkinsons-voice-variability-classification`

## 1. Research question and objective

**Research question:** For UCI #470, does adding across-recording acoustic standard deviation (SD) to participant-level mean features improve Parkinson's disease classification under participant-independent validation and dimensionality control?

**Objective:** Quantify the incremental predictive utility of within-participant, across-recording acoustic variability for classifying Parkinson's disease (PD) versus healthy controls in previously unseen participants in the same dataset.

Define the primary performance contrast for a specified model-selection procedure:

\[
\Delta_{BA} = BA_{\mathrm{Mean+SD}} - BA_{\mathrm{Mean\ only}},
\]

where `BA` is balanced accuracy, calculated from participant-level predictions.

- **Null hypothesis (H0):** The population-level contrast is not positive (\(\Delta_{BA}\leq0\)).
- **Alternative hypothesis (H1):** The population-level contrast is positive (\(\Delta_{BA}>0\)).

The study is exploratory; the proposed bootstrap interval is not a fully confirmatory hypothesis test. SD-only performance will be reported as a secondary analysis, not substituted for the primary comparison.

## 2. Dataset and unit of analysis

The dataset-closure decision preceding this protocol identifies **252 participants** (188 PD and 64 healthy controls), each with **three sustained /a/ recordings** and **752 acoustic features per recording**. These counts are inherited from the completed dataset audit; this protocol does not constitute a new dataset audit.

The independent evaluation unit is **one participant**, not an individual recording. Labels are PD versus healthy-control status. Participant identifiers and labels must be excluded from predictor columns. Original feature order and names should be retained and documented.

### Participant-level representations

For participant \(i\), acoustic feature \(j\), and recording \(r\in\{1,2,3\}\), define:

\[
\mu_{ij}=\frac{1}{3}\sum_{r=1}^{3}x_{ijr},\qquad
s_{ij}=\sqrt{\frac{1}{2}\sum_{r=1}^{3}(x_{ijr}-\mu_{ij})^2}.
\]

Use sample SD (`ddof=1`). Each representation has one row per participant:

| Representation | Features per participant | Interpretation |
|---|---:|---|
| Mean-only | 752 | Mean level of each acoustic measurement |
| SD-only | 752 | Across-recording variability of each measurement |
| Mean+SD | 1,504 | Concatenated mean and SD measurements |

Mean and SD are calculated only from the individual's own three recordings; this fixed, label-free aggregation does not use information from other participants. SD does not increase the number of independent participants.

## 3. Reference and candidate classifiers

- **Descriptive reference:** `DummyClassifier(strategy="most_frequent")`, fitted separately within each outer training set.
- **Primary classifier:** L2-penalized Logistic Regression with `class_weight="balanced"` and a fixed compatible solver (e.g., `lbfgs`). Use a predeclared convergence tolerance and sufficiently large `max_iter`; record any convergence warnings.
- **Secondary classifier:** RBF-kernel Support Vector Classifier with `class_weight="balanced"`.

The **primary analysis** fixes the final input dimension at **20 PCA components** for Mean-only, SD-only, and Mean+SD.

**Equal candidate count and identical participant folds per representation:**

| Model | Hyperparameter candidates | Total configurations at fixed k=20 |
|---|---|---:|
| Logistic Regression | `C ∈ {0.01, 0.1, 1, 10}` | 4 |
| RBF-SVM | `C ∈ {0.1, 10}` × `gamma ∈ {"scale", "auto"}` | 4 |

All representations use the same candidate grid within each model family, same validation splits, same tuning objective, and same candidate budget. Candidate-count equality does not imply identical computational cost. Inner cross-validation selects settings maximizing balanced accuracy. Break exact ties deterministically, favoring stronger regularization (smaller `C`), then a fixed lexicographic order where needed. Do not select based on outer-test performance.

## 4. Participant-independent nested validation

**Outer evaluation:** Five stratified folds repeated with **three fixed seeds: 42, 1729, 2026**. All representations and classifiers use exactly the same fold assignments within each repeat. Each participant is tested once per repeat, yielding three out-of-fold predictions per participant across repeats.

**Inner model selection:** Three-fold stratified cross-validation on each outer training partition, with fixed documented seed **31415**. Use the same inner partition assignments across representations and classifiers for a given outer fold.

For every outer fold:

1. Separate outer-training and outer-test participants before any data-adaptive preprocessing.
2. Within each inner fold, fit `StandardScaler` and `PCA(n_components=20)` on inner-training participants **only**. Fit the classifier; apply the fitted pipeline to inner-validation participants.
3. Select model hyperparameters using mean inner-fold balanced accuracy. No outer-test information enters the selection.
4. Refit the entire selected preprocessing/classifier pipeline on all outer-training participants.
5. Predict the corresponding outer-test participants once and save participant IDs, true labels, predictions, decision scores (where available), selected parameters, seed and fold identifiers.

Because data are aggregated to exactly one row per participant, stratified K-fold on participant rows is participant-independent. If code operates at the recording level for any reason, it must instead explicitly enforce grouping by participant identifier. Fit imputation or other data-dependent transformations within training folds only if implementation establishes that they are necessary; document any amendment before seeing outcome results. Do not perform global scaling, feature selection, PCA, class resampling, or supervised threshold tuning before splitting.

Never treat the 15 outer-fold scores as independent observations for a naive t-test; folds and repeated partitions overlap.

## 5. Dimensionality and candidate-pool controls

**Primary:** Match the model-input dimension across representations using **exactly 20 PCA components**, not a representation-specific choice among 10, 20 and 40. PCA is fit independently within the corresponding training fold for each representation.

**Prespecified dimensionality sensitivity:** Repeat the same matched comparison with fixed **k=10** and **k=40** PCA components, evaluated and reported separately. Do **not** choose a new primary k after inspecting outcomes.

**Prespecified feature-reduction sensitivity:** Replace PCA with training-fold-only `SelectKBest(f_classif)` selecting **k=10, 20 or 40** original features, using the primary Logistic Regression model and the same C grid. Compare representations at matched k, without promoting the best-looking sensitivity result to the primary finding.

**Interpretive limitation:** Equal reduced dimension and equal tuning budget control downstream model complexity imperfectly. Mean+SD starts with twice as many original variables, may yield different PCA directions, and retains a larger candidate pool. A positive comparison therefore does not isolate a causal physiological effect of SD.

## 6. Evaluation metrics and paired comparison

**Primary outcome:** Participant-level **balanced accuracy**, with PD as the positive class.

**Secondary outcomes:** ROC-AUC, PD sensitivity (recall), healthy-control specificity, and macro-F1. Ordinary accuracy may be included descriptively. Predetermined classifier decision thresholds are used; no test-set threshold optimization. Report any undefined metric rather than silently coercing it to a number. For ROC-AUC prefer within-outer-fold held-out decision scores aggregated as fold-level AUC summaries because separately fitted folds can have different score calibrations.

For **each outer repeat**, collect the out-of-fold classifications for all participants and compute:

\[
\Delta_{BA}^{(r)} = BA_{Mean+SD}^{(r)} - BA_{Mean-only}^{(r)}.
\]

The primary point estimate is the average of the three predeclared repeat-level contrasts. Also report each repeat's estimates and all three representation-specific balanced accuracies. Use matched participants and folds for every paired comparison. The primary inferential contrast is Mean+SD against Mean-only with the **primary Logistic Regression** procedure; RBF-SVM and SD-only are secondary.

### Uncertainty assessment

Calculate an **approximate paired, class-stratified participant bootstrap interval**, with **2,000 resamples**, using the saved out-of-fold predictions:

- Independently resample PD participant IDs and healthy-control participant IDs with replacement, retaining each group's original sample count.
- Use the **same resampled IDs** for Mean-only and Mean+SD.
- Keep all three repeat-level out-of-fold predictions for each sampled participant together.
- Recalculate balanced accuracy and repeat-averaged \(\Delta_{BA}\) per bootstrap draw.
- Report the 2.5th and 97.5th percentiles as the **approximate 95% bootstrap interval**.

This bootstrap conditions on the fitted cross-validation predictions and does **not** fully capture variation due to retraining, hyperparameter selection, or drawing a wholly independent cohort. Do not present it as a definitive confirmatory significance test or external-generalization guarantee. An interval overlapping zero is **inconclusive**, not evidence of equivalence; establishing equivalence requires a prespecified equivalence margin and different statistical design. Avoid uncorrected multiple-comparison significance claims for secondary and sensitivity analyses.

## 7. Sensitivity: participant ID 37

The completed prior data audit flagged two identical acoustic feature vectors for participant **ID 37**. The cause is unknown; do not presume a data-integrity violation.

Prespecified sensitivity:

1. Remove **all three recordings/entire participant** ID 37, not only a duplicate row.
2. Build all participant-level representations for the remaining participants.
3. Preserve the original outer-repeat fold assignments of remaining participants; exclude ID 37 from its prior fold.
4. Rerun training, inner tuning and held-out prediction without this participant, keeping the remaining protocol fixed.
5. Compare repeat-level \(\Delta_{BA}\), paired uncertainty and all primary metrics with the full-sample analysis.

Report class membership and any fold-size consequences from this removal during implementation. Changing conclusions after one participant's exclusion indicates sample sensitivity, not proof of data corruption.

## 8. Limitations from three recordings per participant

With **n=3** recordings, each sample SD has **n−1=2 degrees of freedom**. Estimates can be unstable and highly sensitive to one unusual recording. Across-recording variation may reflect phonation differences, device/session conditions, measurement artifacts, transient physiology, or noise. Three repetitions do not demonstrate reliability of a variance-based biomarker, longitudinal progression, disease severity, or causal PD-specific physiology. The study must explicitly avoid these interpretations.

## 9. Interpretation and claims

- **Positive primary result:** A positive Mean+SD minus Mean-only balanced-accuracy difference, with an approximate paired interval fully above zero and reasonably consistent sensitivity results, supports **incremental within-dataset unseen-participant predictive utility under this particular experimental procedure**. It does not establish clinical use or robust independent-cohort performance.
- **Null/inconclusive primary result:** A small effect, mixed direction, or an interval spanning zero does not establish improvement and does not demonstrate equivalence or the universal uselessness of SD.
- **Negative primary result:** Consistent deterioration supports the conclusion that adding SD is not beneficial **under the tested models and reductions**, not that SD can never help.
- A positive result found only in a secondary classifier or post hoc setting is exploratory/model-dependent; it must not be substituted for the designated primary result.

**Cannot claim:** external-cohort validation, independent clinical diagnostic validity, Motor-UPDRS or Total-UPDRS prediction, longitudinal disease tracking, physiological causality, universally superior acoustic biomarkers, guaranteed novelty or publication.

## 10. Reproducibility and execution guardrails

Before running experiments:

- Preserve this pre-specified protocol in version control and make any justified amendment as a dated, clearly identified revision.
- Record participant fold IDs, seeds, package versions, preprocessing settings, grid candidates, decision thresholds, training warnings, fitted parameter choices, held-out predictions and analysis scripts.
- Document negative and inconclusive results; do not optimize toward favorable findings after inspecting outer-test predictions.
- Do not commit raw data without checking its licensing and redistribution terms. Store any dataset provenance and cryptographic checksum appropriately.
- Use the already established dataset-closure findings as the starting point; do not restart the earlier exploratory audit.

**Current completion state:** Documentation only. No UCI #470 model training, inference, bootstrap analysis or dataset re-inspection has been performed as part of this protocol.
