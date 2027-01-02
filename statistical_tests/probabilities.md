# Chapter 1 — Probability Formulas for Machine Learning

Probability measures how likely an event is. It ranges from **0** (impossible) to **1** (certain). For example, a probability of 0.8 is 80%.

## 1. Probability of an event

If all outcomes are equally likely:

```text
P(A) = number of outcomes where A happens
       ------------------------------------
             total possible outcomes
```

For example, a fair six-sided die has 6 possible outcomes, and 3 are even:

```text
P(even) = 3 / 6 = 0.5
```

The count-based formula only works when the outcomes are equally likely.

## 2. Complement rule

The complement of event A means “A does not happen.”

```text
P(not A) = 1 − P(A)
```

If the probability a patient has heart disease is 0.10, then the probability they do not have it is 0.90.

## 3. Addition rule

For events A and B, the probability that **A or B** happens is:

```text
P(A or B) = P(A) + P(B) − P(A and B)
```

We subtract `P(A and B)` because that overlap would otherwise be counted twice.

If A and B cannot both happen (they are **mutually exclusive**), then the overlap is zero:

```text
P(A or B) = P(A) + P(B)
```

## 4. Conditional probability

`P(A | B)` means the probability of A **given that B is known to have happened**.

```text
P(A | B) = P(A and B)
           -----------
               P(B)
```

For a classifier, this helps describe probabilities conditioned on features. A model’s probability output can be thought of as an estimate of:

```text
P(target class | input features)
```

For example, a model might estimate the probability of heart disease given a patient’s measurements.

## 5. Multiplication rule and independence

The probability that **A and B** both happen is:

```text
P(A and B) = P(A | B) × P(B)
```

If A and B are independent, knowing B happened doesn’t change A’s probability. Then:

```text
P(A and B) = P(A) × P(B)
```

Independence is a strong assumption. Naive Bayes classifiers, for example, assume features are conditionally independent given the class. That assumption is often imperfect, but the model can still work well in some applications.

## 6. Bayes’ rule

Bayes’ rule reverses a conditional probability. It can update a prior belief after seeing evidence:

```text
P(A | B) = P(B | A) × P(A)
           -----------------
                 P(B)
```

### Heart disease example

Suppose:

- 10% of patients have heart disease.
- The model flags 90% of patients who have it: sensitivity = 0.90.
- Specificity is 90%, so 10% of patients without disease are incorrectly flagged.

Among 1,000 patients, we’d expect about 100 to have disease and 900 not to:

| Actual condition | Flagged by model | Not flagged |
|---|---:|---:|
| Has disease | 90 | 10 |
| No disease | 90 | 810 |

There are 180 positive flags, but only 90 are true cases:

```text
P(disease | flagged) = 90 / 180 = 0.50
```

So the chance that a flagged patient truly has disease is **50%** in this example. This is why the class’s base rate matters, even when sensitivity and specificity are both 90%.

```python
prevalence = 0.10
sensitivity = 0.90
specificity = 0.90

ppv = (
    sensitivity * prevalence
    / (
        sensitivity * prevalence
        + (1 - specificity) * (1 - prevalence)
    )
)

print(ppv)  # 0.5
```

Here `ppv` is the **positive predictive value**, also called precision.

## 7. Expected value and variance

For a discrete random variable X, expected value is its probability-weighted average:

```text
E[X] = sum of (x × P(X = x))
```

Variance measures how spread out possible values are around the expected value:

```text
Var(X) = sum of ((x − E[X])² × P(X = x))
```

In ML, expected loss describes average model error over possible data. Variance is also used to describe how much an estimate or model prediction changes across different training samples.

## Python libraries

- **`scipy.stats`** provides probability distributions and probability calculations.
- **`numpy`** is useful for simulations and working with arrays of probabilities.
- **scikit-learn** classifiers can return estimated class probabilities with `predict_proba()`; check calibration before treating those estimates as reliable real-world probabilities.

For example, if each of 10 independent trials succeeds with probability 0.8, `scipy.stats.binom` can calculate the chance of at least 8 successes:

```python
from scipy.stats import binom

probability = binom.sf(7, n=10, p=0.8)
print(probability)  # about 0.678
```

The independence assumption matters here: if the trials affect one another, the binomial calculation may not fit.

# Chapter 2 — 70 Probability Formulas

Here are 70 formulas, grouped by topic. I’ll use plain-text code formatting so the formulas are easy to read.

Notation: `A` and `B` are events; `X` is a random variable; `P(A)` is the probability of A; `μ` is a mean; and `σ²` is a variance.

## A. Basic event formulas

1. **Probability bounds**
   ```text
   0 ≤ P(A) ≤ 1
   ```

2. **Certain event**
   ```text
   P(Ω) = 1
   ```

3. **Impossible event**
   ```text
   P(∅) = 0
   ```

4. **Complement**
   ```text
   P(Aᶜ) = 1 − P(A)
   ```

5. **Addition rule**
   ```text
   P(A ∪ B) = P(A) + P(B) − P(A ∩ B)
   ```

6. **Mutually exclusive events**
   ```text
   If A ∩ B = ∅, then P(A ∪ B) = P(A) + P(B)
   ```

7. **Conditional probability**
   ```text
   P(A | B) = P(A ∩ B) / P(B),  when P(B) > 0
   ```

8. **Multiplication rule**
   ```text
   P(A ∩ B) = P(A | B) × P(B)
   ```

9. **Independent events**
   ```text
   If A and B are independent, P(A ∩ B) = P(A) × P(B)
   ```

10. **Independence and conditional probability**
    ```text
    If A and B are independent, P(A | B) = P(A)
    ```

11. **Law of total probability**  
    If the `Bᵢ` events partition the possibilities:
    ```text
    P(A) = Σᵢ P(A | Bᵢ) × P(Bᵢ)
    ```

12. **Bayes’ rule**
    ```text
    P(A | B) = P(B | A) × P(A) / P(B)
    ```

13. **Odds of an event**
    ```text
    Odds(A) = P(A) / (1 − P(A))
    ```

14. **Bayes’ rule in odds form**
    ```text
    Posterior odds = prior odds × likelihood ratio
    ```

15. **Three-event chain rule**
    ```text
    P(A ∩ B ∩ C) = P(A) × P(B | A) × P(C | A ∩ B)
    ```

16. **Inclusion–exclusion for three events**
    ```text
    P(A ∪ B ∪ C)
    = P(A) + P(B) + P(C)
      − P(A ∩ B) − P(A ∩ C) − P(B ∩ C)
      + P(A ∩ B ∩ C)
    ```

## B. Discrete random-variable formulas

17. **Probability mass function (PMF) sums to one**
    ```text
    Σₓ P(X = x) = 1
    ```

18. **Probability that X belongs to a set**
    ```text
    P(X ∈ S) = Σₓ∈S P(X = x)
    ```

19. **Cumulative distribution function (CDF)**
    ```text
    F(x) = P(X ≤ x)
    ```

20. **Probability between two values using a CDF**
    ```text
    P(a < X ≤ b) = F(b) − F(a)
    ```

21. **Expected value of a discrete variable**
    ```text
    E[X] = Σₓ x × P(X = x)
    ```

22. **Expected value of a function of X**
    ```text
    E[g(X)] = Σₓ g(x) × P(X = x)
    ```

23. **Variance**
    ```text
    Var(X) = E[(X − μ)²]
    ```

24. **Computational variance formula**
    ```text
    Var(X) = E[X²] − (E[X])²
    ```

25. **Linearity of expectation**
    ```text
    E[aX + bY] = aE[X] + bE[Y]
    ```

26. **Variance after scaling and shifting**
    ```text
    Var(aX + b) = a² Var(X)
    ```

27. **Covariance**
    ```text
    Cov(X, Y) = E[(X − E[X])(Y − E[Y])]
    ```

28. **Correlation**
    ```text
    Corr(X, Y) = Cov(X, Y) / (σₓ × σᵧ)
    ```

29. **Variance of a sum**
    ```text
    Var(X + Y) = Var(X) + Var(Y) + 2Cov(X, Y)
    ```

30. **Variance of a sum of independent variables**
    ```text
    If X and Y are independent:
    Var(X + Y) = Var(X) + Var(Y)
    ```

31. **Law of total expectation**
    ```text
    E[X] = E[E[X | Y]]
    ```

32. **Law of total variance**
    ```text
    Var(X) = E[Var(X | Y)] + Var(E[X | Y])
    ```

33. **Indicator variable**
    ```text
    If I_A = 1 when A happens and 0 otherwise:
    E[I_A] = P(A)
    ```

## C. Continuous and joint-distribution formulas

34. **Probability density is nonnegative**
    ```text
    f(x) ≥ 0
    ```

35. **A probability density integrates to one**
    ```text
    ∫₋∞^∞ f(x) dx = 1
    ```

36. **Continuous CDF**
    ```text
    F(x) = P(X ≤ x) = ∫₋∞ˣ f(t) dt
    ```

37. **Probability over an interval**
    ```text
    P(a ≤ X ≤ b) = ∫ₐᵇ f(x) dx
    ```

38. **Expected value for a continuous variable**
    ```text
    E[X] = ∫₋∞^∞ x f(x) dx
    ```

39. **Variance for a continuous variable**
    ```text
    Var(X) = ∫₋∞^∞ (x − μ)² f(x) dx
    ```

40. **Joint density integrates to one**
    ```text
    ∫∫ fₓᵧ(x, y) dx dy = 1
    ```

41. **Marginal density**
    ```text
    fₓ(x) = ∫ fₓᵧ(x, y) dy
    ```

42. **Conditional density**
    ```text
    fₓ|ᵧ(x | y) = fₓᵧ(x, y) / fᵧ(y)
    ```

43. **Joint density for independent variables**
    ```text
    If X and Y are independent:
    fₓᵧ(x, y) = fₓ(x) × fᵧ(y)
    ```

44. **Density under a one-to-one transformation `Y = g(X)`**
    ```text
    fᵧ(y) = fₓ(g⁻¹(y)) × |d(g⁻¹(y))/dy|
    ```

## D. Common probability distributions

Let `q = 1 − p`.

45. **Bernoulli PMF** — one trial with success probability `p`
    ```text
    P(X = x) = pˣ × q^(1−x),  x ∈ {0, 1}
    ```

46. **Bernoulli mean**
    ```text
    E[X] = p
    ```

47. **Bernoulli variance**
    ```text
    Var(X) = p × q
    ```

48. **Binomial PMF** — number of successes in `n` independent trials
    ```text
    P(X = k) = C(n, k) × pᵏ × q^(n−k)
    ```

49. **Binomial mean**
    ```text
    E[X] = n × p
    ```

50. **Binomial variance**
    ```text
    Var(X) = n × p × q
    ```

51. **Poisson PMF** — event count with rate `λ`
    ```text
    P(X = k) = (e^(−λ) × λᵏ) / k!
    ```

52. **Poisson mean**
    ```text
    E[X] = λ
    ```

53. **Poisson variance**
    ```text
    Var(X) = λ
    ```

54. **Geometric PMF** — trial number of the first success
    ```text
    P(X = k) = q^(k−1) × p,  k = 1, 2, 3, ...
    ```

55. **Geometric mean**
    ```text
    E[X] = 1 / p
    ```

56. **Geometric variance**
    ```text
    Var(X) = q / p²
    ```

57. **Continuous uniform density** on `[a, b]`
    ```text
    f(x) = 1 / (b − a),  a ≤ x ≤ b
    ```

58. **Uniform mean**
    ```text
    E[X] = (a + b) / 2
    ```

59. **Uniform variance**
    ```text
    Var(X) = (b − a)² / 12
    ```

60. **Exponential density** for `x ≥ 0`
    ```text
    f(x) = λ × e^(−λx)
    ```

61. **Exponential mean**
    ```text
    E[X] = 1 / λ
    ```

62. **Exponential variance**
    ```text
    Var(X) = 1 / λ²
    ```

63. **Normal density**
    ```text
    f(x) = [1 / (σ√(2π))] × e^(−(x−μ)² / (2σ²))
    ```

64. **Standardization to a z-score**
    ```text
    Z = (X − μ) / σ
    ```

65. **Normal probability over an interval**
    ```text
    P(a ≤ X ≤ b) = Φ((b − μ)/σ) − Φ((a − μ)/σ)
    ```

66. **Hypergeometric PMF** — sampling without replacement
    ```text
    P(X = k) = [C(K, k) × C(N−K, n−k)] / C(N, n)
    ```

67. **Multinomial PMF** — counts across `m` categories
    ```text
    P(X₁=x₁, ..., Xₘ=xₘ)
    = n! / (x₁! ... xₘ!) × Πᵢ pᵢˣⁱ
    ```

## E. Probability formulas used in ML

68. **Entropy** — uncertainty in a categorical distribution
    ```text
    H(P) = −Σᵢ pᵢ log(pᵢ)
    ```

69. **Cross-entropy**
    ```text
    H(P, Q) = −Σᵢ pᵢ log(qᵢ)
    ```

70. **Binary log loss** for true label `y ∈ {0, 1}` and predicted probability `p`
    ```text
    Loss = −[y log(p) + (1−y) log(1−p)]
    ```

71. **Kullback–Leibler divergence**
    ```text
    D_KL(P || Q) = Σᵢ pᵢ log(pᵢ / qᵢ)
    ```

## A small Python example

`scipy.stats` can calculate probabilities from named distributions. For example, this finds the probability of at least 8 successes in 10 independent trials, each with success probability 0.8:

```python
from scipy.stats import binom

probability = binom.sf(7, n=10, p=0.8)
print(probability)  # about 0.678
```

In classification ML, a model’s `predict_proba()` output is an estimate of a conditional probability, such as `P(disease | patient features)`. The probability formulas above help interpret and evaluate those outputs. Probability scores should also be checked for calibration before treating them as trustworthy real-world probabilities.
