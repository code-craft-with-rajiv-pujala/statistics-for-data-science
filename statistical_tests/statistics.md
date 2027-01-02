# Chapter 1 — Conditional Probability

Conditional probability is the probability of an event **after we know another event has happened**. We write it as `P(A | B)`, meaning “the probability of A, given B.”

```text
               P(A ∩ B)
P(A | B) = ---------------
                  P(B)
```

The denominator is `P(B)` because we’re looking only at cases where **B happened**. The formula requires `P(B) > 0`.

## Example: heart disease screening

Let:

- `D` = a patient has heart disease.
- `+` = the screening model flags heart disease.

Suppose heart disease prevalence is 10%, the model detects 90% of patients who have it, and it has 90% specificity.

Among **1,000 patients**:

- 100 have heart disease; the model flags 90 of them.
- 900 don’t have heart disease; with 90% specificity, it incorrectly flags 90 of them.

| Actual condition | Model flags disease | Model doesn’t flag | Total |
|---|---:|---:|---:|
| Has disease | 90 | 10 | 100 |
| No disease | 90 | 810 | 900 |
| **Total** | **180** | **820** | **1,000** |

Now compare two conditional probabilities:

```text
P(model flags positive | patient has disease) = 90 / 100 = 90%
```

This is the model’s **sensitivity**: of the patients with disease, how many were flagged?

```text
P(patient has disease | model flags positive) = 90 / 180 = 50%
```

This is the **positive predictive value (PPV)**, also called **precision**: of the patients flagged, how many have disease?

The order matters:

```text
P(positive | disease) is not generally equal to P(disease | positive)
```

That distinction comes up often in ML. Sensitivity conditions on the **actual class**; precision conditions on the **model’s prediction**.

## Bayes’ rule

Bayes’ rule lets us calculate a reversed conditional probability, such as the chance of disease after a positive result:

```text
P(D | +) =
    P(+ | D) × P(D)
    -----------------------------------------------
    P(+ | D) × P(D) + P(+ | not D) × P(not D)
```

For the example:

```text
P(D | +) = (0.90 × 0.10) /
           ((0.90 × 0.10) + (0.10 × 0.90))
         = 0.09 / 0.18
         = 0.50
```

Even though sensitivity and specificity are both 90%, the probability of disease after a positive flag is 50% here. The low disease prevalence matters.

## How conditional probability is used in ML

A classifier often estimates a probability like:

```text
P(target class = 1 | input features)
```

For example, a logistic regression model might estimate the probability of heart disease given a patient’s measurements. `predict_proba()` returns these per-row class probability estimates in scikit-learn:

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train, y_train)

# Find the column corresponding to positive class 1.
positive_index = list(model.classes_).index(1)
probability_of_disease = model.predict_proba(X_test)[:, positive_index]
```

Those probabilities can be used to rank patients or apply a decision threshold. They should be checked for **calibration** before interpreting a score like `0.80` as meaning that about 80% of comparable cases truly have the condition.

## Independence and conditioning

Events `A` and `B` are independent when knowing B happened does not change the probability of A:

```text
P(A | B) = P(A)
```

This assumption is used in **Naive Bayes**, which treats features as conditionally independent given the class. Real features often aren’t perfectly independent, but the model can still be useful.

**Interview summary:** Conditional probability narrows the reference group to cases where the given event happened. Always check what is on each side of the vertical bar: `P(positive | disease)` and `P(disease | positive)` answer different questions.
