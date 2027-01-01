# Chapter 1 - Classification Report Formulas

## Confusion Matrix

Actual values are shown on the y-axis (rows); predicted values are shown on the x-axis (columns).

| **Actual (y-axis) \\ Prediction (x-axis)** | **No** | **Yes** |
|---|---:|---:|
| **No** | True Negative (TN) | False Positive (FP) |
| **Yes** | False Negative (FN) | True Positive (TP) |

## Metrics

**Accuracy**

<div align="center">
<table><tr><td align="center">TN + TP</td></tr><tr><td align="center" style="border-top: 1px solid;">TN + TP + FN + FP</td></tr></table>
</div>

**Precision**

<div align="center">
<table><tr><td align="center">TP</td></tr><tr><td align="center" style="border-top: 1px solid;">TP + FP</td></tr></table>
</div>

**Recall**

<div align="center">
<table><tr><td align="center">TP</td></tr><tr><td align="center" style="border-top: 1px solid;">TP + FN</td></tr></table>
</div>

**F1 score**

<div align="center">
<table><tr><td align="center">2</td></tr><tr><td align="center" style="border-top: 1px solid;">1 / Precision + 1 / Recall</td></tr></table>
</div>

# Chapter 2 - Sensitivity

## Definition

Sensitivity measures the proportion of actual positive cases that a classifier correctly identifies. It is also called **recall** or the **true positive rate**.

For a heart disease classifier, treat “has heart disease” as the positive class:

**Sensitivity (Recall / True Positive Rate)**

<div align="center">
<table><tr><td align="center">True Positives (TP)</td></tr><tr><td align="center" style="border-top: 1px solid;">True Positives (TP) + False Negatives (FN)</td></tr></table>
</div>

- **True positive (TP):** The model predicts heart disease, and the patient has it.
- **False negative (FN):** The model predicts no heart disease, but the patient has it.

## Example

Suppose a test set contains 100 patients who have heart disease. The model correctly flags 85 and misses 15:

<div align="center">
<table><tr><td align="center">85</td></tr><tr><td align="center" style="border-top: 1px solid;">85 + 15</td></tr></table>
</div>

Sensitivity = 0.85 = **85%**. In this test set, the model detected 85% of the patients who truly had heart disease.

## Relevance to Machine Learning

Sensitivity is useful when missing a real positive case is costly. In a screening setting, a false negative could mean that a patient who needs follow-up is overlooked. A model or decision threshold may therefore be chosen to catch more positive cases, while accepting that this can also produce more false alarms.

Sensitivity depends on the model’s **decision threshold**. Lowering the threshold usually causes more cases to be predicted as positive, which often increases sensitivity and also increases false positives. Consider sensitivity alongside **specificity** and **precision** to understand this tradeoff.

Sensitivity answers: **“Of the patients who truly have heart disease, what fraction did the model detect?”** Precision answers a different question: **“Of the patients the model flagged, what fraction truly have heart disease?”**

## Statistical Interpretation

The reported sensitivity is an estimate from a particular test set, not a guarantee about future patients. Its uncertainty can be substantial when the test set contains few positive cases. For a careful performance report, include the number of actual positive cases and a confidence interval alongside the sensitivity estimate.

# Chapter 3 - Precision vs. Recall

## The Difference

Both metrics use true positives, but they ask different questions. For a heart disease classifier, “positive” means the model predicts heart disease.

**Recall (Sensitivity)** asks: “Of the patients who truly have heart disease, how many did the model catch?”

<div align="center">
<table><tr><td align="center">True Positives (TP)</td></tr><tr><td align="center" style="border-top: 1px solid;">True Positives (TP) + False Negatives (FN)</td></tr></table>
</div>

**Precision** asks: “Of the patients the model flagged, how many truly have heart disease?”

<div align="center">
<table><tr><td align="center">True Positives (TP)</td></tr><tr><td align="center" style="border-top: 1px solid;">True Positives (TP) + False Positives (FP)</td></tr></table>
</div>

Recall is about missed cases (false negatives); precision is about false alarms (false positives).

## Example

Suppose the model correctly flags 85 patients with heart disease, misses 15, and incorrectly flags 35 patients who do not have heart disease:

- **True positives (TP):** 85
- **False negatives (FN):** 15
- **False positives (FP):** 35

**Recall**

<div align="center">
<table><tr><td align="center">85</td></tr><tr><td align="center" style="border-top: 1px solid;">85 + 15</td></tr></table>
</div>

Recall = **85%**. The model caught 85% of the patients who had heart disease.

**Precision**

<div align="center">
<table><tr><td align="center">85</td></tr><tr><td align="center" style="border-top: 1px solid;">85 + 35</td></tr></table>
</div>

Precision ≈ **70.8%**. About 71% of the patients flagged by the model actually had heart disease.

## Relevance to Machine Learning

If missing disease is especially costly, a model evaluation may prioritize higher recall. If follow-up tests are costly or stressful, precision also matters because it reflects how many flagged patients are true cases. Lowering a classifier’s decision threshold often increases recall, but can reduce precision by creating more false positives.

Neither metric is automatically better. The right balance depends on how the model will be used and the costs of false negatives and false positives.

## Statistical Interpretation

Precision and recall are estimates computed from a test set. Include their underlying counts when reporting them, especially the number of actual positive cases, and consider uncertainty in the estimates. A metric value alone does not establish how the model will perform on future patients.

## Question: How Does the Threshold Affect Precision and Recall?

**Question:** If logistic regression uses a default threshold of 0.5, would raising it to 0.7 increase recall and decrease precision?

**Answer:** Usually, the direction is the reverse. Raising the threshold means fewer patients are predicted positive. This usually lowers recall because more actual cases can be missed, and raises precision because the patients still flagged tend to have higher predicted scores. Lowering the threshold usually raises recall and can lower precision by adding false positives. These are common trends, not guarantees for every dataset.

For example, if a heart disease model gives a patient a predicted probability of 0.62, a threshold of 0.5 classifies that patient as positive, while a threshold of 0.7 classifies them as negative.

## Applying Thresholds to Tree-Based Models

The same threshold approach works when a tree-based classifier provides a score or predicted probability:

- A **decision tree** can estimate the positive-class proportion among training examples in the leaf a patient reaches.
- A **random forest** typically combines estimates across its trees.
- **Gradient-boosted trees** produce scores that can often be converted to probabilities.

Use the model’s probability or score output, such as `predict_proba()` where available, and apply the selected threshold. A model’s default class prediction may use a built-in cutoff, often 0.5 for binary probabilities, but the cutoff can be changed for the evaluation goal.

Select the threshold using validation data. For example, you might require at least 90% recall and then choose the threshold with the best precision among those that meet the requirement. Keep the test set for final evaluation; choosing a threshold on the test set can make reported performance too optimistic.

Predicted scores are not always well-calibrated probabilities. Calibration matters when interpreting a score such as 0.7 as an estimated 70% chance. Precision and recall can still be evaluated from scores at a chosen threshold, but the evaluation should use data that was not used to select that threshold.
