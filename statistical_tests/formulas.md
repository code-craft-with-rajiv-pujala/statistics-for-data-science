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

## Chapter 6.1 - ROC Curves, Multiclass Evaluation, and Thresholds

### 1. Chapter 6.1 - Can you plot a simple ROC curve for binary class and one more plot for multi class?

Here are two **illustrative** plots. They show the idea; the curves are not calculated from a fitted model or real patient data.

#### Binary classification

Each point represents a different decision threshold. A curve that bends closer to the **top-left corner** has a better true-positive/false-positive tradeoff. This example’s AUC is about **0.82**.

![Illustrative ROC curve for binary classification](figures/roc-binary-illustrative.png)

#### Multiclass classification: one-vs-rest

For each class, the plot treats that class as positive and the other classes as negative. Here, the example AUCs are **0.87** for none, **0.80** for mild, and **0.64** for severe.

![Illustrative one-vs-rest ROC curves for multiclass classification](figures/roc-multiclass-one-vs-rest-illustrative.png)

The separate curves make it easier to see that a model can rank one class well and another less well.

### 2. Question: If i have 3000+ unique values in the target, is it a good idea to use ROC Curve?

Usually, **not as one ROC curve**. If your target has 3,000+ classes, a separate one-vs-rest ROC curve for every class would be hard to inspect, and a single averaged AUC could hide poor performance on important classes.

First check what those target values represent:

- **Distinct categories** (for example, thousands of product IDs): this is an extreme multiclass problem. ROC AUC may be technically computable from class scores, but is often unwieldy and may not answer the useful question.
- **Ordered or continuous values** (for example, a measured quantity): this may be regression or ordinal prediction, not ordinary multiclass classification. ROC AUC may not be the right metric.

For a genuine many-class classification task, start with a **top-k metric** if the model ranks candidates (such as whether the correct class is in its top 5), plus a confusion matrix or per-class precision/recall for the classes that matter. Macro or weighted summaries can help, but state which one and inspect class-level results. If you do use multiclass ROC AUC, specify the one-vs-rest or one-vs-one method, averaging method, and score inputs.

The number of unique target values alone doesn’t settle it. Are your 3,000+ values **categories**, **ordered levels**, or **numeric measurements**?

### 3. Question: Assume i have 3000+ string based target values. Now, how to validate the model predictions? Should we use Accuracy, Precision, Recall and F1 and ROC?

If each string is a **class label** and every example has exactly one label, this is a **single-label multiclass classification** problem. You can use accuracy, precision, recall, and F1, but for 3,000+ classes you’ll need to choose and report the averages carefully. **ROC AUC is possible, but usually isn’t the first metric I’d choose.**

#### A practical evaluation set

| Metric | What it tells you | Caveat with 3,000+ classes |
|---|---|---|
| **Top-1 accuracy** | How often the model’s first choice is exactly correct | Common classes can dominate when labels are imbalanced |
| **Top-k accuracy** | How often the correct class appears in the model’s top *k* choices | Useful when a person or later step can choose from a shortlist |
| **Macro F1** | Average F1 when every class gets equal weight | Rare classes with very few test examples can make the score noisy |
| **Weighted F1** | Average F1 weighted by each class’s number of test examples | Common classes can hide poor performance on rare classes |
| **Per-class precision and recall** | Which particular classes create false alarms or get missed | Inspect priority classes and classes with enough test examples |

For **single-label multiclass** predictions, micro precision, micro recall, and micro F1 are all equal to top-1 accuracy. So reporting all four usually adds no information.

A strong starting report would include **top-1 accuracy, top-5 accuracy, macro F1, weighted F1, and per-class precision/recall with each class’s support** (its number of test examples). Macro F1 helps expose failures on less common classes; weighted F1 describes performance under the test set’s class mix. Neither replaces checking the classes that matter most to your use case.

#### What about ROC AUC?

You *can* calculate multiclass ROC AUC using one-versus-rest or one-versus-one comparisons, but with 3,000 classes it can be difficult to summarize and interpret. It requires class scores or probabilities—not just the final predicted label—and one-vs-rest can create thousands of curves. A single averaged AUC may obscure classes the model handles poorly.

Consider ROC AUC when **ranking classes by score** is part of the task and you have a clear reason to assess that ranking. If your question is “Did the model choose the right label?” or “Was the right label in its shortlist?”, accuracy and top-k accuracy answer that more directly.

#### Two important checks

First, inspect how many examples each class has. If a class has only one or two examples, its test performance is too uncertain to treat as a reliable estimate. Use a split that respects groups or time when relevant, and make sure the evaluation set represents the predictions you care about.

Second, confirm that the strings really are distinct classes. Normalize spelling, capitalization, whitespace, and aliases where appropriate. If some labels are near-duplicates or belong to a hierarchy, exact-match accuracy may count a nearly correct prediction as fully wrong; a hierarchy-aware metric may be useful alongside it.

**Short answer:** start with top-1 and top-k accuracy, macro and weighted F1, and per-class results. Add ROC AUC only if class ranking is an important question and you can explain which multiclass AUC method you used.

### 4. Out of these, which one I should give more importance? Weighted vs micro vs macro. Explain me the use case and where it should be applied

There isn’t one universally best average. Choose based on **which mistakes matter** and **which classes need to count**.

| Average | Use it when… | Main risk |
|---|---|---|
| **Macro** | You want every class to matter equally, including rare classes | Rare classes with very few test examples can make the score noisy |
| **Weighted** | You want the score to reflect the class frequencies you expect in real use | Common classes can hide very poor results on rare classes |
| **Micro** | You want one pooled score over all individual predictions | Common classes dominate; in single-label multiclass tasks, micro F1 equals accuracy |

Using the example from before, the model had 90 “none,” 8 “mild,” and 2 “severe” cases—and it missed both severe cases. Its **macro recall was 52.3%**, because the severe class counted as much as the common “none” class. Its **weighted recall and micro recall were both 90%**, because the common class had much more influence and 90 of 100 predictions were correct.

For your **3,000+ class** problem, I’d choose like this:

- If rare labels are important, make **macro F1** a key metric, and inspect per-class results. Check each class’s support so you can see where the estimate is based on very few examples.
- If you mainly care about performance on the natural mix of future examples, use **weighted F1**—but also report macro F1 so weak rare-class performance doesn’t disappear.
- If you want a simple pooled summary, report **top-1 accuracy**. In single-label multiclass classification, that already equals micro F1.

**My default recommendation:** report top-1 accuracy, macro F1, weighted F1, and top-k accuracy. Choose one primary metric based on your goal: **macro F1 for equal importance across labels; weighted F1 for the expected real-world class mix.**

### 5. Question: Assume if the precision or recall, either one is more and one is less, lets say, precision is 79% and recall is 85%. Does it mean the model is imbalanced? Can you take an example of multiple values for all accuracy, precision, recall, f1, roc and explain me in detail?

No. **Precision of 79% and recall of 85% does not by itself mean the model or dataset is imbalanced.** They use different denominators:

- Precision asks: *Of the patients the model flagged, how many have heart disease?*
- Recall asks: *Of the patients who have heart disease, how many did the model flag?*

Their gap reflects the model’s false positives and false negatives, the decision threshold, and how common heart disease is in the evaluated data. Class imbalance means the **actual class counts** differ, such as many more patients without disease than with disease.

#### Example: heart disease classifier

Suppose the test set has **1,000 patients**: 200 with heart disease and 800 without it. At threshold 0.50, the model gets:

|  | Predicted disease | Predicted no disease | Total |
|---|---:|---:|---:|
| **Actually has disease** | TP = 170 | FN = 30 | 200 |
| **Actually no disease** | FP = 45 | TN = 755 | 800 |

That gives:

- **Accuracy:** 925 of 1,000 predictions are correct, so accuracy is **92.5%**.
- **Precision:** 170 of the 215 patients flagged have disease, so precision is **79.1%**.
- **Recall (sensitivity):** 170 of the 200 patients with disease are flagged, so recall is **85%**.
- **F1:** The harmonic mean of precision and recall is **81.9%**.
- **Specificity:** 755 of the 800 patients without disease are correctly left unflagged, so specificity is **94.4%**.

#### What changes when we move the threshold?

The same model produces scores, and we can classify patients using different cutoffs:

| Threshold | TP | FN | FP | TN | Accuracy | Precision | Recall | F1 | False positive rate |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 190 | 10 | 160 | 640 | 83.0% | 54.3% | 95.0% | 69.1% | 20.0% |
| 0.50 | 170 | 30 | 45 | 755 | 92.5% | 79.1% | 85.0% | 81.9% | 5.6% |
| 0.70 | 130 | 70 | 12 | 788 | 91.8% | 91.5% | 65.0% | 76.0% | 1.5% |

Raising the threshold from 0.30 to 0.70 makes the model more cautious about flagging patients. Here, **precision rises**, because fewer healthy patients are flagged, while **recall falls**, because more patients with disease are missed. Accuracy doesn’t have to move in the same direction: in this example it peaks at 0.50.

#### How ROC and AUC fit in

The ROC curve plots **true positive rate (recall)** against **false positive rate** at many thresholds. The table gives three illustrative points:

- Threshold 0.70: FPR 1.5%, TPR 65%
- Threshold 0.50: FPR 5.6%, TPR 85%
- Threshold 0.30: FPR 20%, TPR 95%

**AUC** summarizes the ranking performance across thresholds. With these illustrative score groups, the interpolated ROC AUC is about **0.95**. In real evaluation, AUC is calculated from the model scores across all thresholds; it cannot be determined from just one confusion matrix or one threshold.

AUC doesn’t tell you which threshold to deploy. For that, decide what matters more in your use case: catching more disease cases, reducing false alarms, or meeting a required minimum for one metric.

### 6. Question: How do we change the threshold? This is based on predict_proba, let's take a logistic regression model for example. model.fit(X, y), model.score(X, y). Here, how you can change the threshold?

Yes. In scikit-learn, `model.predict()` uses the model’s default decision rule. For binary logistic regression, that’s usually equivalent to predicting class 1 when its probability is at least 0.5. `model.score(X, y)` then calculates accuracy from those default predictions.

To use a different threshold, get the positive-class scores with `predict_proba()`, then compare them with your chosen cutoff:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

model = LogisticRegression()
model.fit(X_train, y_train)

# Probability/score for the positive class (assuming its label is 1)
positive_probability = model.predict_proba(X_valid)[:, 1]

threshold = 0.70
y_pred = (positive_probability >= threshold).astype(int)

print("Accuracy:", accuracy_score(y_valid, y_pred))
print("Precision:", precision_score(y_valid, y_pred))
print("Recall:", recall_score(y_valid, y_pred))
print("F1:", f1_score(y_valid, y_pred))
```

The threshold changes how you turn scores into class labels; it **doesn’t retrain** logistic regression. A threshold of `0.70` means the model predicts class 1 only when its score for class 1 is at least 0.70.

One important detail: `[:, 1]` assumes class 1 is the positive class. Check `model.classes_` if you use different labels, since that tells you the order of the probability columns.

Use validation data to choose the threshold. For example, choose one that reaches your required recall while giving the best precision you can get. Then evaluate that fixed threshold once on a separate test set. Calling `model.score(X, y)` on the same data you fitted on gives training accuracy and can make performance look better than it will be on new data.

### 7. Question: roc_auc_curve() will generate, fpr, tpr and threshold. What is the threshold means here?

In scikit-learn, the function is **`roc_curve()`**. It returns `fpr`, `tpr`, and `thresholds`. The separate function **`roc_auc_score()`** calculates the area under the ROC curve. [scikit-learn `roc_curve` documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html)

Each threshold is a cutoff applied to the model’s score for the positive class:

> Predict positive when score ≥ threshold; otherwise predict negative.

For logistic regression, that score is usually the positive-class probability from `predict_proba()`. The threshold determines one ROC point:

- **TPR** = recall at that threshold
- **FPR** = false positive rate at that threshold

For example, with patient probabilities `[0.82, 0.61, 0.34, 0.12]`, a threshold of `0.60` flags the first two patients as positive. A lower threshold would flag more patients; a higher one would flag fewer.

```python
from sklearn.metrics import roc_curve

positive_scores = model.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, positive_scores)

for false_positive_rate, recall, threshold in zip(fpr, tpr, thresholds):
    print(threshold, false_positive_rate, recall)
```

Each array lines up by index: `thresholds[i]` produces `fpr[i]` and `tpr[i]`. Scikit-learn returns thresholds from high to low; the first is infinity, representing a classifier that predicts no cases as positive. The default may omit some redundant collinear ROC points while preserving the curve’s shape.

One correction for your multiclass question: scikit-learn’s `roc_curve()` itself is for **binary classification**. For multiclass AUC, you need a one-versus-rest or one-versus-one approach and `roc_auc_score()` with the appropriate settings.

# Chapter 7 — False Positive Rate and True Positive Rate

These rates describe how a classifier behaves on the **actual** positive and negative cases.

For our heart disease example, **positive** means the patient has heart disease.

## True Positive Rate (TPR)

TPR is also called **sensitivity** or **recall**. It asks:

> Of the patients who truly have heart disease, what fraction did the model flag?

```text
TPR = TP / (TP + FN)
```

Using our example, the model caught 170 of the 200 patients with heart disease:

```text
TPR = 170 / (170 + 30) = 85%
```

## False Positive Rate (FPR)

FPR asks:

> Of the patients who do not have heart disease, what fraction did the model incorrectly flag?

```text
FPR = FP / (FP + TN)
```

The model incorrectly flagged 45 of the 800 patients without heart disease:

```text
FPR = 45 / (45 + 755) = 5.6%
```

FPR is the complement of specificity:

```text
FPR = 1 - Specificity
```

So, specificity of 94.4% corresponds to an FPR of 5.6%.

## How They Relate to the ROC Curve

An ROC curve plots **FPR on the x-axis** and **TPR on the y-axis**. Each point comes from applying a different decision threshold to the model’s scores.

A useful model aims for **high TPR while keeping FPR low**: it catches many patients who have heart disease without incorrectly flagging too many who don’t. Lowering the threshold usually raises both rates; raising it usually lowers both.

The denominators are the key difference:

- TPR considers all **actual positive** cases: TP + FN.
- FPR considers all **actual negative** cases: FP + TN.

# Chapter 8 — Positive Predictive Value and Negative Predictive Value

These metrics start from the model’s **predictions** and ask how often they’re correct.

For the heart disease example, **positive** means the model predicts heart disease.

## Positive Predictive Value (PPV)

**PPV** asks:

> Of the patients the model predicted have heart disease, what fraction actually have it?

```text
PPV = TP / (TP + FP)
```

Using our earlier example, the model flagged 215 patients: 170 truly had heart disease, and 45 did not.

```text
PPV = 170 / (170 + 45) = 79.1%
```

PPV is the same metric as **precision**.

## Negative Predictive Value (NPV)

**NPV** asks:

> Of the patients the model predicted do not have heart disease, what fraction actually do not have it?

```text
NPV = TN / (TN + FN)
```

The model predicted “no disease” for 785 patients: 755 truly did not have it, and 30 did.

```text
NPV = 755 / (755 + 30) = 96.2%
```

## How They Differ From Sensitivity and Specificity

PPV and NPV start with the model’s predictions:

- **PPV:** among predicted positives, how many are truly positive?
- **NPV:** among predicted negatives, how many are truly negative?

Sensitivity and specificity start with the patients’ actual conditions:

- **Sensitivity / TPR:** among actual positives, how many did the model catch?
- **Specificity / TNR:** among actual negatives, how many did the model correctly leave negative?

## Why Prevalence Matters

PPV and NPV depend on how common heart disease is in the population being evaluated. If disease is rare, a positive prediction may be less likely to be correct, even if the model’s sensitivity and specificity stay the same. This is why predictive values from one test population may not transfer directly to another.

In practice, PPV helps estimate how trustworthy a positive flag is, while NPV helps estimate how reassuring a negative prediction is. For medical decisions, these model metrics should be interpreted with the intended use and population in mind.
