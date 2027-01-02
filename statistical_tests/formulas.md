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

# Chapter 4 - Specificity

## Definition

Specificity measures the proportion of actual negative cases that the model correctly identifies. It is also called the **true negative rate**.

For a heart disease classifier, “negative” means the patient does not have heart disease.

**Specificity (True Negative Rate)**

<div align="center">
<table><tr><td align="center">True Negatives (TN)</td></tr><tr><td align="center" style="border-top: 1px solid;">True Negatives (TN) + False Positives (FP)</td></tr></table>
</div>

- **True negative (TN):** The model predicts no heart disease, and the patient does not have it.
- **False positive (FP):** The model predicts heart disease, but the patient does not have it.

## Example

Suppose among 200 patients without heart disease, the model correctly clears 165 and incorrectly flags 35:

<div align="center">
<table><tr><td align="center">165</td></tr><tr><td align="center" style="border-top: 1px solid;">165 + 35</td></tr></table>
</div>

Specificity = **82.5%**. The model correctly identifies 82.5% of the patients who do not have heart disease.

## Specificity vs. Precision

Specificity asks: **“Of the patients who truly do not have heart disease, how many did the model correctly leave unflagged?”**

Precision asks: **“Of the patients the model flagged, how many truly have heart disease?”**

Both metrics involve false positives, but their denominators differ:

- Specificity’s denominator is all actual negatives: **TN + FP**.
- Precision’s denominator is all predicted positives: **TP + FP**.

## Relevance to Machine Learning

Raising the classification threshold usually means fewer patients are flagged as positive. That often increases specificity because fewer healthy patients are incorrectly flagged, while decreasing sensitivity (recall) because more patients with disease may be missed. The exact tradeoff depends on the model and data.

## Statistical Interpretation

Specificity is an estimate computed from a test set. When reporting it, include the number of actual negative patients used to calculate it and consider uncertainty, especially when that group is small.

# Chapter 5 - ROC Curve and AUC

## ROC Curve

A **Receiver Operating Characteristic (ROC) curve** shows how a classifier’s true positive rate and false positive rate change as its decision threshold changes.

For a heart disease classifier:

- **True positive rate (TPR)** is sensitivity/recall: the share of patients with heart disease correctly flagged.
- **False positive rate (FPR)** is the share of patients without heart disease incorrectly flagged.

**True Positive Rate (TPR)**

<div align="center">
<table><tr><td align="center">True Positives (TP)</td></tr><tr><td align="center" style="border-top: 1px solid;">True Positives (TP) + False Negatives (FN)</td></tr></table>
</div>

**False Positive Rate (FPR)**

<div align="center">
<table><tr><td align="center">False Positives (FP)</td></tr><tr><td align="center" style="border-top: 1px solid;">False Positives (FP) + True Negatives (TN)</td></tr></table>
</div>

FPR = **1 - Specificity**.

The ROC plot places FPR on the x-axis and TPR on the y-axis. Each point represents a different decision threshold. Lowering the threshold usually flags more patients, so both rates tend to rise.

## Area Under the ROC Curve (AUC)

**AUC** is the area under the ROC curve. It summarizes how well the classifier ranks positive cases above negative cases across thresholds:

- **AUC = 1.0:** perfect ranking.
- **AUC = 0.5:** roughly random ranking.
- **AUC < 0.5:** the ranking is worse than random; reversing the scores would rank cases better.

An AUC of 0.80 can be interpreted as: for a randomly selected patient with heart disease and one without, the model assigns the patient with heart disease a higher score about 80% of the time.

## Relevance to Machine Learning

ROC AUC is useful for comparing models’ ranking performance without committing to one threshold. It can be used with logistic regression and tree-based models when they provide a score or probability for the positive class.

AUC does not tell you the precision, the best threshold, or whether predicted probabilities are well calibrated. It also does not show whether false alarms are acceptable for the intended use. For rare positive classes, a precision-recall curve can give a more informative view of precision and recall across thresholds.

Use ROC AUC to compare ranking ability, and use sensitivity, specificity, and precision at a chosen threshold to describe the model’s decisions. For a rigorous comparison, calculate uncertainty using held-out evaluation data and avoid choosing a model and reporting its performance on the same test set.

## Question: Can AUC Be Used for a Multiclass Target?

**Question:** Is AUC only used when the target is binary, with yes/no values? Can it still be valid when the target has multiple classes?

**Answer:** AUC is not limited to binary targets. For a target with three or more classes, multiclass AUC can be calculated by comparing classes in one-versus-rest or one-versus-one comparisons.

For example, if heart disease severity is **none**, **mild**, or **severe**, a one-versus-rest approach calculates an AUC for each class:

- **None vs. the rest**
- **Mild vs. the rest**
- **Severe vs. the rest**

These AUC values can be averaged in different ways:

- **Macro AUC:** gives each class equal weight.
- **Weighted AUC:** weights each class by its number of examples.
- **Micro AUC:** combines the class decisions before calculating an overall score.

A one-versus-one approach instead compares every pair of classes, then averages those pairwise AUC values.

Multiclass AUC can be valid when calculated from the appropriate class scores or probabilities, but the averaging method changes what the summary means. Report the method and consider including per-class results, especially when classes are imbalanced.

For an ordered target such as **none < mild < severe**, ordinary multiclass AUC does not use the ordering. Also consider metrics that reflect the distance between severity levels, such as the confusion matrix or ordinal metrics.

# Chapter 6 - Macro, Weighted, and Micro Averaging

## Question: How Do Macro, Weighted, and Micro Averaging Work?

**Question:** How do macro, weighted, and micro averaging differ for multiclass metrics?

**Answer:** These methods combine per-class metric results into one overall score, but they give classes different amounts of influence.

Use a three-class heart disease severity example: **none**, **mild**, or **severe**. Rows below are actual classes and columns are predicted classes.

| **Actual \\ Predicted** | **None** | **Mild** | **Severe** | **Actual total** |
|---|---:|---:|---:|---:|
| **None** | 85 | 4 | 1 | 90 |
| **Mild** | 2 | 5 | 1 | 8 |
| **Severe** | 1 | 1 | 0 | 2 |

The model correctly predicts 90 of 100 patients. However, it misses both severe cases, so the overall accuracy hides an important weakness.

## Macro Averaging

Macro averaging calculates the metric for each class separately, treating that class as positive and all other classes as negative, then gives each class equal weight.

For recall in this example:

**None Recall**

<div align="center">
<table><tr><td align="center">85</td></tr><tr><td align="center" style="border-top: 1px solid;">90</td></tr></table>
</div>

None recall = **94.4%**.

**Mild Recall**

<div align="center">
<table><tr><td align="center">5</td></tr><tr><td align="center" style="border-top: 1px solid;">8</td></tr></table>
</div>

Mild recall = **62.5%**.

**Severe Recall**

<div align="center">
<table><tr><td align="center">0</td></tr><tr><td align="center" style="border-top: 1px solid;">2</td></tr></table>
</div>

Severe recall = **0%**.

**Macro Recall**

<div align="center">
<table><tr><td align="center">94.4% + 62.5% + 0%</td></tr><tr><td align="center" style="border-top: 1px solid;">3</td></tr></table>
</div>

Macro recall = **52.3%**. The rare severe class counts just as much as the common none class.

## Weighted Averaging

Weighted averaging also calculates the metric separately for each class, but weights each result by the number of actual examples in that class. Here, the class supports are 90 none, 8 mild, and 2 severe.

**Weighted Recall**

<div align="center">
<table><tr><td align="center">(90 × 94.4%) + (8 × 62.5%) + (2 × 0%)</td></tr><tr><td align="center" style="border-top: 1px solid;">100</td></tr></table>
</div>

Weighted recall = **90%**. The large none class has much more influence, so the score looks much better than macro recall even though the model missed both severe cases.

## Micro Averaging

Micro averaging pools the decisions across classes first, then calculates the metric from the combined counts. In this single-label multiclass example, the total number of correct predictions is 85 + 5 + 0 = 90, out of 100 patients.

**Micro Recall**

<div align="center">
<table><tr><td align="center">85 + 5 + 0</td></tr><tr><td align="center" style="border-top: 1px solid;">100</td></tr></table>
</div>

Micro recall = **90%**. In single-label multiclass classification, micro precision, micro recall, and micro F1 equal accuracy.

## When to Use Each Average

- **Macro:** Use when performance on every class matters equally, including rare classes.
- **Weighted:** Use when you want the summary to reflect the class frequencies in the evaluation data. Also inspect per-class results because common classes can dominate.
- **Micro:** Use when you want one pooled summary across all class decisions.

## How Averaging Applies to Multiclass AUC

For multiclass AUC, macro and weighted averages combine the one-versus-rest AUC values calculated for each class. Macro gives each class equal weight; weighted uses each class’s support.

Micro AUC pools class scores and labels before calculating the area under the ROC curve. It cannot be calculated from a confusion matrix alone; it requires model scores or probabilities for the classes, not only the final predicted labels.
