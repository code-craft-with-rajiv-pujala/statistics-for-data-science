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

# Chapter 2 — 71 Probability Formulas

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

# Chapter 3 — 50 Monte Carlo Coin Probability Questions with Answers

Assume each toss is independent. Unless a question says otherwise, the coin is fair: `P(heads) = 0.5`. The answers below are the **exact probabilities** that a Monte Carlo simulation should approach. A simulated estimate varies slightly because of randomness.

## Fair coin: basic events

1. **Question:** If you toss once, what is the probability of heads?  
   **Answer:** `1/2 = 0.5`.

2. **Question:** If you toss twice, what is the probability of exactly one head?  
   **Answer:** `2/4 = 1/2`.

3. **Question:** If you toss three times, what is the probability of three heads?  
   **Answer:** `1/8 = 0.125`.

4. **Question:** If you toss three times, what is the probability of at least one head?  
   **Answer:** `1 − P(no heads) = 1 − 1/8 = 7/8`.

5. **Question:** If you toss four times, what is the probability of exactly two heads?  
   **Answer:** `C(4, 2)/2⁴ = 6/16 = 3/8`.

6. **Question:** If you toss five times, what is the probability of exactly three heads?  
   **Answer:** `C(5, 3)/2⁵ = 10/32 = 5/16`.

7. **Question:** If you toss five times, what is the probability of at least one head?  
   **Answer:** `1 − 1/2⁵ = 31/32`.

8. **Question:** If you toss four times, what is the probability that all tosses show the same side?  
   **Answer:** `P(all heads) + P(all tails) = 2/16 = 1/8`.

9. **Question:** If you toss four times, what is the probability that the first toss is heads?  
   **Answer:** `1/2`. The other tosses do not change the first toss’s probability.

10. **Question:** If you toss three times, what is the probability that the first and last tosses match?  
    **Answer:** `1/2`.

11. **Question:** If you toss six times, what is the probability of no heads?  
    **Answer:** `(1/2)⁶ = 1/64`.

12. **Question:** If you toss six times, what is the probability of exactly one head?  
    **Answer:** `C(6, 1)/2⁶ = 6/64 = 3/32`.

13. **Question:** If you toss six times, what is the probability of exactly four heads?  
    **Answer:** `C(6, 4)/2⁶ = 15/64`.

14. **Question:** If you toss six times, what is the probability of at least four heads?  
    **Answer:** `(15 + 6 + 1)/64 = 22/64 = 11/32`.

15. **Question:** If you toss six times, what is the probability of at least three heads?  
    **Answer:** `(20 + 15 + 6 + 1)/64 = 42/64 = 21/32`.

16. **Question:** If you toss four times, what is the probability of exactly one tail?  
    **Answer:** `C(4, 1)/2⁴ = 4/16 = 1/4`.

## Patterns and runs

17. **Question:** If you toss five times, what is the probability there are no consecutive heads?  
    **Answer:** `13/32`.

18. **Question:** If you toss five times, what is the probability there is at least one pair of consecutive heads?  
    **Answer:** `1 − 13/32 = 19/32`.

19. **Question:** If you toss five times, what is the probability the first two tosses are heads?  
    **Answer:** `1/4`.

20. **Question:** If you toss five times, what is the probability the first three tosses are H-T-H?  
    **Answer:** `1/8`.

21. **Question:** If you toss four times, what is the probability of the exact sequence H-T-H-T?  
    **Answer:** `1/16`.

22. **Question:** If you toss four times, what is the probability of more heads than tails?  
    **Answer:** Three or four heads: `(4 + 1)/16 = 5/16`.

23. **Question:** If you toss four times, what is the probability of an equal number of heads and tails?  
    **Answer:** `C(4, 2)/2⁴ = 6/16 = 3/8`.

24. **Question:** If you toss eight times, what is the probability of exactly four heads?  
    **Answer:** `C(8, 4)/2⁸ = 70/256 = 35/128`.

25. **Question:** If you toss ten times, what is the probability of exactly five heads?  
    **Answer:** `C(10, 5)/2¹⁰ = 252/1024 = 63/256`.

26. **Question:** If you toss three times, what is the probability of at least one pair of consecutive heads?  
    **Answer:** The sequences HHT, THH, and HHH qualify, so `3/8`.

27. **Question:** If you toss four times, what is the probability of at least three consecutive heads?  
    **Answer:** HHHH, HHHT, and THHH qualify, so `3/16`.

28. **Question:** If you toss four times, what is the probability the other two tosses are tails and there is exactly one pair of consecutive heads?  
    **Answer:** HHTT, THHT, or TTHH qualify, so `3/16`.

29. **Question:** If you toss five times, what is the probability the sequence alternates sides every time?  
    **Answer:** HTHTH or THTHT, so `2/32 = 1/16`.

30. **Question:** If you toss five times, what is the probability of exactly one head?  
    **Answer:** `C(5, 1)/2⁵ = 5/32`.

31. **Question:** If you toss five times, what is the probability both the first and last tosses are heads?  
    **Answer:** `(1/2) × (1/2) = 1/4`.

32. **Question:** If you toss five times, what is the probability of at least one run of three consecutive heads?  
    **Answer:** `1/4`.

33. **Question:** If you toss six times, what is the probability of at least one pair of consecutive heads?  
    **Answer:** There are 21 sequences with no consecutive heads out of 64, so `1 − 21/64 = 43/64`.

## Conditional probability and expected counts

34. **Question:** Given the first of three tosses is heads, what is the probability all three are heads?  
    **Answer:** The remaining two must both be heads, so `(1/2)² = 1/4`.

35. **Question:** Given that at least one of two tosses is heads, what is the probability both are heads?  
    **Answer:** The possible outcomes are HH, HT, and TH. Only HH qualifies, so `1/3`.

36. **Question:** Given that at least one of three tosses is heads, what is the probability all three are tails?  
    **Answer:** `0`. That outcome contradicts the condition.

37. **Question:** Given exactly two heads in four tosses, what is the probability the first toss is heads?  
    **Answer:** `1/2`, by symmetry.

38. **Question:** Given the first toss is heads, what is the probability there are exactly two heads in four total tosses?  
    **Answer:** Exactly one of the remaining three tosses must be heads: `C(3, 1)/2³ = 3/8`.

39. **Question:** Given the first toss is heads, what is the probability there are exactly two heads in three total tosses?  
    **Answer:** Exactly one of the remaining two tosses must be heads: `2/4 = 1/2`.

40. **Question:** Given the last ten tosses were tails, what is the probability the next toss is heads?  
    **Answer:** `1/2`. Independent tosses do not become “due.”

41. **Question:** What is the expected number of heads in 20 fair tosses?  
    **Answer:** `n × p = 20 × 0.5 = 10`.

42. **Question:** In 20 fair tosses, what is the probability of at least one head?  
    **Answer:** `1 − (1/2)²⁰ = 1,048,575/1,048,576`, approximately `0.999999`.

43. **Question:** In 20 fair tosses, what is the probability of exactly 10 heads?  
    **Answer:** `C(20, 10)/2²⁰ = 184,756/1,048,576 ≈ 0.1762`.

44. **Question:** What is the probability the first head appears exactly on toss four?  
    **Answer:** T-T-T-H is required, so `(1/2)⁴ = 1/16`.

45. **Question:** What is the probability the first head appears within the first four tosses?  
    **Answer:** `1 − P(four tails) = 1 − 1/16 = 15/16`.

## Biased coin

For these questions, assume `P(heads) = 0.7` and `P(tails) = 0.3`.

46. **Question:** What is the probability of heads on one toss?  
    **Answer:** `0.7`.

47. **Question:** In two tosses, what is the probability of exactly one head?  
    **Answer:** `2 × 0.7 × 0.3 = 0.42`.

48. **Question:** In five tosses, what is the probability of exactly three heads?  
    **Answer:** `C(5, 3) × 0.7³ × 0.3² = 0.3087`.

49. **Question:** In four tosses, what is the probability all tosses are heads?  
    **Answer:** `0.7⁴ = 0.2401`.

50. **Question:** In four tosses, what is the probability of at least one head?  
    **Answer:** `1 − 0.3⁴ = 0.9919`.

## Monte Carlo example in Python

This simulates 100,000 sets of five fair tosses and estimates the probability of getting exactly three heads. The theoretical answer from Question 6 is `5/16 = 0.3125`; the simulated estimate should be close, but usually won’t match exactly.

```python
import numpy as np

rng = np.random.default_rng(42)
n_simulations = 100_000
n_tosses = 5

# True means heads; each toss has probability 0.5.
tosses = rng.random((n_simulations, n_tosses)) < 0.5
exactly_three_heads = tosses.sum(axis=1) == 3

estimated_probability = exactly_three_heads.mean()
print(estimated_probability)
```

With more simulations, the estimate generally gets closer to the theoretical probability, though random variation remains.

# Chapter 4 — 50 Monte Carlo Dice Probability Questions

Assume each die is a **fair six-sided die** and rolls are independent, unless stated otherwise. Each answer gives the exact probability a Monte Carlo simulation should approach; a simulated estimate will vary slightly.

Notation: `C(n, k)` means “n choose k,” the number of ways to choose `k` items from `n`.

## One die and two dice

1. **Question:** What is the probability of rolling an even number?  
   **Formula:** `P(even) = 3/6`  
   **Answer:** `1/2 = 0.5`

2. **Question:** What is the probability of rolling more than 4?  
   **Formula:** `P(5 or 6) = 2/6`  
   **Answer:** `1/3 ≈ 0.3333`

3. **Question:** What is the probability of rolling a 6?  
   **Formula:** `P(6) = 1/6`  
   **Answer:** `1/6 ≈ 0.1667`

4. **Question:** What is the probability of not rolling a 1?  
   **Formula:** `P(not 1) = 1 − 1/6 = 5/6`  
   **Answer:** `5/6 ≈ 0.8333`

5. **Question:** Roll two dice. What is the probability their sum is 7?  
   **Formula:** `P(sum = 7) = 6/36`  
   **Answer:** `1/6 ≈ 0.1667`

6. **Question:** Roll two dice. What is the probability their sum is 2?  
   **Formula:** `P(sum = 2) = 1/36`  
   **Answer:** `1/36 ≈ 0.0278`

7. **Question:** Roll two dice. What is the probability their sum is 12?  
   **Formula:** `P(sum = 12) = 1/36`  
   **Answer:** `1/36 ≈ 0.0278`

8. **Question:** Roll two dice. What is the probability their sum is at most 4?  
   **Formula:** `P(sum ≤ 4) = (1 + 2 + 3)/36`  
   **Answer:** `6/36 = 1/6 ≈ 0.1667`

9. **Question:** Roll two dice. What is the probability their sum is at least 10?  
   **Formula:** `P(sum ≥ 10) = (3 + 2 + 1)/36`  
   **Answer:** `6/36 = 1/6 ≈ 0.1667`

10. **Question:** Roll two dice. What is the probability they show the same number?  
    **Formula:** `P(doubles) = 6/36`  
    **Answer:** `1/6 ≈ 0.1667`

11. **Question:** Roll two dice. What is the probability of exactly one 6?  
    **Formula:** `C(2, 1) × (1/6) × (5/6)`  
    **Answer:** `10/36 = 5/18 ≈ 0.2778`

12. **Question:** Roll two dice. What is the probability of at least one 6?  
    **Formula:** `1 − (5/6)²`  
    **Answer:** `11/36 ≈ 0.3056`

13. **Question:** Roll two dice. What is the probability neither is a 6?  
    **Formula:** `(5/6)²`  
    **Answer:** `25/36 ≈ 0.6944`

14. **Question:** Roll two dice. What is the probability both numbers have the same parity (both odd or both even)?  
    **Formula:** `(3/6)² + (3/6)²`  
    **Answer:** `1/2 = 0.5`

15. **Question:** Roll two dice. What is the probability their sum is odd?  
    **Formula:** `P(odd, even) + P(even, odd) = (3/6)(3/6) + (3/6)(3/6)`  
    **Answer:** `1/2 = 0.5`

16. **Question:** Roll two dice. What is the probability their product is even?  
    **Formula:** `1 − P(both odd) = 1 − (3/6)²`  
    **Answer:** `3/4 = 0.75`

## Three dice and patterns

17. **Question:** Roll three dice. What is the probability all three show the same number?  
    **Formula:** `P(all same) = 6/6³`  
    **Answer:** `1/36 ≈ 0.0278`

18. **Question:** Roll three dice. What is the probability all three show different numbers?  
    **Formula:** `P(all different) = (6 × 5 × 4)/6³`  
    **Answer:** `5/9 ≈ 0.5556`

19. **Question:** Roll three dice. What is the probability at least one shows 6?  
    **Formula:** `1 − (5/6)³`  
    **Answer:** `91/216 ≈ 0.4213`

20. **Question:** Roll three dice. What is the probability exactly one shows 6?  
    **Formula:** `C(3, 1) × (1/6) × (5/6)²`  
    **Answer:** `25/72 ≈ 0.3472`

21. **Question:** Roll two dice. What is the probability their maximum is 6?  
    **Formula:** `1 − P(both are at most 5) = 1 − (5/6)²`  
    **Answer:** `11/36 ≈ 0.3056`

22. **Question:** Roll two dice. What is the probability their minimum is 1?  
    **Formula:** `1 − P(both are at least 2) = 1 − (5/6)²`  
    **Answer:** `11/36 ≈ 0.3056`

23. **Question:** Roll three dice. What is the probability their sum is 10?  
    **Formula:** `P(sum = 10) = 27/6³`  
    **Answer:** `1/8 = 0.125`

24. **Question:** Roll three dice. What is the probability their sum is 3?  
    **Formula:** `P(sum = 3) = 1/6³`  
    **Answer:** `1/216 ≈ 0.0046`

25. **Question:** Roll three dice. What is the probability their sum is 18?  
    **Formula:** `P(sum = 18) = 1/6³`  
    **Answer:** `1/216 ≈ 0.0046`

26. **Question:** Roll three dice. What is the probability their sum is at least 16?  
    **Formula:** `P(sum ≥ 16) = (6 + 3 + 1)/6³`  
    **Answer:** `10/216 = 5/108 ≈ 0.0463`

27. **Question:** Roll three dice. What is the probability exactly two show 6?  
    **Formula:** `C(3, 2) × (1/6)² × (5/6)`  
    **Answer:** `5/72 ≈ 0.0694`

28. **Question:** Roll three dice. What is the probability exactly two show even numbers?  
    **Formula:** `C(3, 2) × (3/6)² × (3/6)`  
    **Answer:** `3/8 = 0.375`

29. **Question:** Roll three dice. What is the probability at least two show 6?  
    **Formula:** `[C(3, 2) × (1/6)² × (5/6)] + (1/6)³`  
    **Answer:** `2/27 ≈ 0.0741`

30. **Question:** Roll three dice. What is the probability all three are even?  
    **Formula:** `(3/6)³`  
    **Answer:** `1/8 = 0.125`

31. **Question:** The first die is known to be 4. What is the probability the sum of two dice is 7?  
    **Formula:** `P(sum = 7 | first die = 4) = P(second die = 3) = 1/6`  
    **Answer:** `1/6 ≈ 0.1667`

32. **Question:** Given that two dice sum to 8, what is the probability at least one is a 6?  
    **Formula:** `2 qualifying outcomes / 5 outcomes that sum to 8`  
    **Answer:** `2/5 = 0.4`

33. **Question:** Given that two dice have an even sum, what is the probability both are odd?  
    **Formula:** `9 both-odd outcomes / 18 even-sum outcomes`  
    **Answer:** `1/2 = 0.5`

34. **Question:** Roll until the first 6 or stop after three rolls. What is the probability the first 6 appears on roll 3?  
    **Formula:** `(5/6)² × (1/6)`  
    **Answer:** `25/216 ≈ 0.1157`

35. **Question:** Roll four times. What is the probability of at least one 6?  
    **Formula:** `1 − (5/6)⁴`  
    **Answer:** `671/1296 ≈ 0.5177`

36. **Question:** What is the expected value of one fair die roll?  
    **Formula:** `E[X] = (1 + 2 + 3 + 4 + 5 + 6)/6`  
    **Answer:** `3.5`

37. **Question:** What is the expected number of 6s in 12 rolls?  
    **Formula:** `E[X] = n × p = 12 × (1/6)`  
    **Answer:** `2`

38. **Question:** Roll two dice. What is the probability their sum is 9?  
    **Formula:** `P(sum = 9) = 4/36`  
    **Answer:** `1/9 ≈ 0.1111`

39. **Question:** Roll two dice. What is the probability their sum is at most 5?  
    **Formula:** `P(sum ≤ 5) = (1 + 2 + 3 + 4)/36`  
    **Answer:** `10/36 = 5/18 ≈ 0.2778`

40. **Question:** Roll two dice. What is the probability their absolute difference is exactly 1?  
    **Formula:** `P(|die₁ − die₂| = 1) = 10/36`  
    **Answer:** `5/18 ≈ 0.2778`

41. **Question:** Roll two dice. What is the probability their absolute difference is at least 4?  
    **Formula:** `P(|die₁ − die₂| ≥ 4) = (4 + 2)/36`  
    **Answer:** `1/6 ≈ 0.1667`

42. **Question:** Roll three dice. What is the probability the maximum is exactly 6?  
    **Formula:** `1 − (5/6)³`  
    **Answer:** `91/216 ≈ 0.4213`

43. **Question:** Roll three dice. What is the probability exactly one pair matches and the third die differs?  
    **Formula:** `(6 choices for pair value × 5 choices for other value × 3 positions)/6³`  
    **Answer:** `90/216 = 5/12 ≈ 0.4167`

44. **Question:** Roll three dice. What is the probability at least two dice match?  
    **Formula:** `1 − P(all different) = 1 − 5/9`  
    **Answer:** `4/9 ≈ 0.4444`

45. **Question:** Roll five times. What is the probability exactly four results are even?  
    **Formula:** `C(5, 4) × (1/2)⁴ × (1/2)`  
    **Answer:** `5/32 = 0.15625`

46. **Question:** Roll five times. What is the probability at least three results are even?  
    **Formula:** `[C(5, 3) + C(5, 4) + C(5, 5)]/2⁵`  
    **Answer:** `16/32 = 1/2`

47. **Question:** Roll four times. What is the probability exactly two results are 6?  
    **Formula:** `C(4, 2) × (1/6)² × (5/6)²`  
    **Answer:** `25/216 ≈ 0.1157`

48. **Question:** Roll four times. What is the probability no result is 6?  
    **Formula:** `(5/6)⁴`  
    **Answer:** `625/1296 ≈ 0.4823`

## Biased die

For the next two questions, assume the die is loaded so `P(6) = 0.2`, and each of the other five faces has probability `0.16`.

49. **Question:** Roll twice. What is the probability at least one roll is 6?  
    **Formula:** `1 − P(no 6 twice) = 1 − 0.8²`  
    **Answer:** `0.36`

50. **Question:** On one roll, what is the probability of a 5 or a 6?  
    **Formula:** `P(5) + P(6) = 0.16 + 0.20`  
    **Answer:** `0.36`

## Monte Carlo Python example

This simulates 100,000 trials of rolling three fair dice and estimates the probability that their sum is 10. The exact answer from Question 23 is `1/8 = 0.125`.

```python
import numpy as np

rng = np.random.default_rng(42)
n_simulations = 100_000

# Each row is one trial containing three fair die rolls (values 1 to 6).
rolls = rng.integers(1, 7, size=(n_simulations, 3))
sum_is_10 = rolls.sum(axis=1) == 10

estimated_probability = sum_is_10.mean()
print(estimated_probability)
```

The simulation estimate should be close to `0.125`, but usually won’t match exactly because of random variation.
