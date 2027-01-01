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
