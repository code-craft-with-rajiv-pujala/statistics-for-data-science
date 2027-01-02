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

# Chapter 2 — Independence

Two events are **independent** when knowing that one happened doesn’t change the probability of the other.

## The main formula

Events A and B are independent when:

```text
P(A and B) = P(A) × P(B)
```

If `P(B) > 0`, an equivalent test is:

```text
P(A | B) = P(A)
```

So, if A and B are independent, learning that B happened leaves the probability of A unchanged.

## Example: separate die rolls

Let:

- A = the first die shows an even number.
- B = the second die shows more than 4.

The first die has three even faces, so `P(A) = 3/6 = 1/2`. The second die has two faces above 4, so `P(B) = 2/6 = 1/3`.

Because the rolls are independent:

```text
P(A and B) = P(A) × P(B)
           = (1/2) × (1/3)
           = 1/6
```

The chance of both events happening is 1 in 6.

## Example: events from the same die roll

Now roll just one die:

- A = the result is even.
- B = the result is 6.

Then `P(A) = 1/2`, and `P(B) = 1/6`. But if B happened, A is guaranteed:

```text
P(A | B) = 1
```

That differs from `P(A) = 1/2`, so these events are **dependent**.

## Independence is different from mutually exclusive

**Mutually exclusive** events cannot happen at the same time:

```text
P(A and B) = 0
```

If both events have positive probabilities, they cannot also be independent, because independence would require `P(A and B) = P(A) × P(B)`, which is greater than zero.

For example, on one die roll, “roll a 2” and “roll a 5” are mutually exclusive, so they are dependent.

## Conditional independence in ML

Some ML models use **conditional independence**: features are assumed independent *after we condition on the target class*.

For example, a Naive Bayes heart disease classifier may assume that age group and a symptom are independent within each class:

```text
P(age group, symptom | disease)
≈ P(age group | disease) × P(symptom | disease)
```

The assumption often isn’t perfectly true. Naive Bayes can still work well when the approximation is useful for separating classes.

```python
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)

class_probabilities = model.predict_proba(X_test)
```

`GaussianNB` models continuous features with a Gaussian distribution and applies the Naive Bayes conditional-independence assumption. Other Naive Bayes variants suit other kinds of features.

## Checking independence with Python

This simulation compares two independent die rolls with two events based on the same roll:

```python
import numpy as np

rng = np.random.default_rng(42)
n = 1_000_000

# Events on separate die rolls
first_die = rng.integers(1, 7, size=n)
second_die = rng.integers(1, 7, size=n)

A = first_die % 2 == 0
B = second_die > 4

print("P(A):", A.mean())
print("P(B):", B.mean())
print("P(A and B):", (A & B).mean())
print("P(A) × P(B):", A.mean() * B.mean())
```

The last two estimates should be close, though random simulation won’t make them exactly equal.

One more statistical note: independence implies zero correlation when the relevant moments exist, but **zero correlation does not generally prove independence**. In real ML evaluation, duplicated people, households, or time series observations can also violate independence between rows; grouped or time-based data splits may be needed.

# Chapter 3 — Conditional Independence

Two events or variables are **conditionally independent** given C when, once we know C, knowing one tells us nothing more about the other.

We write:

```text
A ⟂ B | C
```

For each value of C, conditional independence means:

```text
P(A and B | C) = P(A | C) × P(B | C)
```

Equivalently, when the probabilities are defined:

```text
P(A | B, C) = P(A | C)
```

This differs from ordinary independence: A and B can be related overall, yet become independent after we condition on C.

## Example: symptoms and a disease class

Let:

- `D` = disease class (disease or no disease)
- `F` = patient has a fever
- `C` = patient has a cough

Suppose fever and cough are each more common among people with the disease. That shared relationship with the disease can make fever and cough associated in the overall population.

For a simple illustration, suppose:

| Disease class | P(fever | class) | P(cough | class) | P(fever and cough | class) |
|---|---:|---:|---:|---:|
| Disease | 0.8 | 0.8 | 0.64 |
| No disease | 0.2 | 0.2 | 0.04 |

Within the disease group, the joint probability matches the product:

```text
P(fever and cough | disease) = 0.64
P(fever | disease) × P(cough | disease) = 0.8 × 0.8 = 0.64
```

The same holds within the no-disease group:

```text
P(fever and cough | no disease) = 0.04
P(fever | no disease) × P(cough | no disease) = 0.2 × 0.2 = 0.04
```

So in this illustration, fever and cough are conditionally independent **within each disease class**.

But overall, each symptom has probability 0.5, while both occur together with probability 0.34:

```text
P(fever and cough) = 0.5 × 0.64 + 0.5 × 0.04 = 0.34
P(fever) × P(cough) = 0.5 × 0.5 = 0.25
```

Since those aren’t equal, fever and cough are **not independent overall**. The example is simplified; real symptoms can remain related even after conditioning on disease.

## How Naive Bayes uses this

Naive Bayes assumes that features are conditionally independent given the target class. It uses that assumption to estimate:

```text
P(class | features) ∝ P(class) × P(feature 1 | class)
                              × P(feature 2 | class) × ...
```

For example, a text spam classifier might treat words such as “offer” and “free” as conditionally independent given whether an email is spam. They may still be related in real emails. Naive Bayes is useful when this simplifying assumption produces good predictions; the assumption doesn’t have to be perfectly true.

`GaussianNB` uses the assumption for continuous features, alongside a Gaussian distribution assumption for each feature within each class:

```python
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)

class_probabilities = model.predict_proba(X_test)
```

You can inspect feature relationships within each class with pandas. This comparison is a diagnostic, not a formal proof of conditional independence:

```python
for class_value, group in df.groupby("disease"):
    p_fever = group["fever"].mean()
    p_cough = group["cough"].mean()
    p_both = (
        (group["fever"] == 1) &
        (group["cough"] == 1)
    ).mean()

    print(class_value, p_both, p_fever * p_cough)
```

If `p_both` is near `p_fever * p_cough` within each class, that’s consistent with conditional independence in those groups. Differences can come from a real relationship or from limited data.

**Interview summary:** A and B are conditionally independent given C if they become independent within each value of C. Naive Bayes makes this assumption about features given the target class to simplify probability calculations.

# Chapter 4 — Bayes’ Theorem

Bayes’ theorem updates the probability of a hypothesis after we observe evidence.

For example, we may want to update our belief that a patient has heart disease after a screening model flags them. Bayes combines:

- **Prior:** how likely the disease was before the result.
- **Likelihood:** how likely that result is if the patient has the disease.
- **Evidence:** how common that result is overall.
- **Posterior:** how likely the disease is after seeing the result.

## Bayes’ theorem

For events A and B:

```text
             P(B | A) × P(A)
P(A | B) = --------------------
                  P(B)
```

Here, `P(A | B)` is the probability of A given B. The **evidence** in the denominator can be expanded when there are two possible states, A and not-A:

```text
                 P(B | A) × P(A)
P(A | B) = --------------------------------------------
           P(B | A) × P(A) + P(B | not A) × P(not A)
```

## Worked example: heart disease screening

Let:

- `D` = the patient has heart disease.
- `+` = the model flags heart disease.
- Disease prevalence is 10%.
- Sensitivity is 90%: `P(+ | D) = 0.90`.
- Specificity is 90%, so the false positive rate is 10%: `P(+ | not D) = 0.10`.

We want the probability of disease **given** a positive result:

```text
P(D | +)
= (0.90 × 0.10) / ((0.90 × 0.10) + (0.10 × 0.90))
= 0.09 / 0.18
= 0.50
```

So the chance the patient has disease after a positive result is **50%**.

The same calculation is easier to see with 1,000 patients:

| Actual condition | Model flags disease | Model does not flag | Total |
|---|---:|---:|---:|
| Has disease | 90 | 10 | 100 |
| No disease | 90 | 810 | 900 |
| **Total** | **180** | **820** | **1,000** |

Among the 180 patients flagged, 90 have disease. The other 90 are false positives, so:

```text
P(disease | positive) = 90 / 180 = 50%
```

Notice the reversed conditionals:

```text
P(positive | disease) = 90%
P(disease | positive) = 50%
```

These answer different questions. The first is **sensitivity**; the second is **positive predictive value**, also called **precision**.

## Python calculation

```python
prevalence = 0.10
sensitivity = 0.90
specificity = 0.90
false_positive_rate = 1 - specificity

posterior = (
    sensitivity * prevalence
    / (
        sensitivity * prevalence
        + false_positive_rate * (1 - prevalence)
    )
)

print(posterior)  # 0.5
```

## How Bayes is used in ML

A classifier’s class probability is a posterior probability:

```text
P(class | features)
```

A **Naive Bayes** classifier applies Bayes’ theorem to estimate this probability using a prior class probability and the likelihood of the observed features under each class. It simplifies the likelihood calculation by assuming features are conditionally independent given the class.

```python
from sklearn.naive_bayes import GaussianNB

model = GaussianNB()
model.fit(X_train, y_train)

class_probabilities = model.predict_proba(X_test)
```

The output probabilities are useful for ranking examples or applying a decision threshold. Check calibration before reading a model score like `0.80` as “there is an 80% chance.”

Bayes’ theorem is a probability identity. The practical challenge is supplying suitable priors and likelihoods. If prevalence changes between model training and deployment, or if the evidence estimates are poor, the resulting posterior can be misleading.

**Interview summary:** Bayes’ theorem reverses a conditional probability by combining the prior probability with how likely the observed evidence is under each possible class. It explains why a positive test result’s meaning depends on how common the condition was before testing.

# Chapter 5 — Bayesian Modeling

Bayesian modeling treats an unknown quantity as something we’re uncertain about, so we represent it with a **probability distribution**. We begin with a prior, update it using observed data, and get a posterior distribution.

## The model’s three main parts

Let `θ` be an unknown model parameter and `data` be what we observed.

```text
Posterior ∝ Likelihood × Prior
```

More explicitly:

```text
p(θ | data) = p(data | θ) × p(θ) / p(data)
```

- **Prior, `p(θ)`:** plausible parameter values before the current data.
- **Likelihood, `p(data | θ)`:** how likely the observed data would be for each parameter value.
- **Posterior, `p(θ | data)`:** updated uncertainty about the parameter after seeing the data.
- **Evidence, `p(data)`:** a normalizing quantity that makes the posterior probabilities sum to one.

The Bayesian predictive distribution then averages predictions over the posterior:

```text
p(new outcome | data) = ∫ p(new outcome | θ) × p(θ | data) dθ
```

So Bayesian modeling carries parameter uncertainty through to predictions.

## Worked example: insurance claim probability

Suppose `θ` is the probability that a policy has a claim during a period. Before looking at this period’s data, we use a Beta prior:

```text
θ ~ Beta(2, 18)
```

Its mean is `2 / (2 + 18) = 0.10`, so it expresses a prior claim probability of about 10%.

Now suppose we observe **15 claims across 100 policy exposures**. The likelihood is binomial:

```text
k ~ Binomial(n=100, θ)
```

For a Beta prior and binomial data, the posterior is also Beta:

```text
Posterior = Beta(prior α + claims, prior β + non-claims)
          = Beta(2 + 15, 18 + 85)
          = Beta(17, 103)
```

The posterior mean claim probability is:

```text
17 / (17 + 103) ≈ 0.142
```

That’s about **14.2%**. The estimate reflects both the prior and the observed data; the posterior distribution also lets us describe uncertainty around that estimate.

## Python with SciPy

`scipy.stats.beta` provides the Beta distribution’s mean and quantiles, which we can use for a posterior estimate and a 95% credible interval. [SciPy Beta distribution documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html)

```python
from scipy.stats import beta

prior_alpha = 2
prior_beta = 18
claims = 15
exposures = 100

posterior_alpha = prior_alpha + claims
posterior_beta = prior_beta + exposures - claims

posterior_mean = beta.mean(posterior_alpha, posterior_beta)
credible_interval = beta.ppf(
    [0.025, 0.975],
    posterior_alpha,
    posterior_beta,
)

print("Posterior mean:", posterior_mean)
print("95% credible interval:", credible_interval)
```

A 95% **credible interval** means that, given the model and prior, 95% of the posterior probability for `θ` lies inside that interval. Its interpretation differs from a frequentist confidence interval.

## How this is used in real-world ML

Bayesian approaches are useful when you need to represent uncertainty, especially when some groups have little data. In insurance, a hierarchical Bayesian model could estimate claim rates by region while gently pulling estimates for low-volume regions toward the overall rate. That can reduce the instability of estimates based on just a handful of claims.

Bayesian regression extends the same idea to coefficients and predictions. Libraries such as **PyMC** support those broader models. **Naive Bayes** is a particular Bayesian classifier; it uses a simplifying conditional-independence assumption and is not the same thing as Bayesian modeling in general.

The results depend on the likelihood, the prior, and whether the model is a reasonable description of the data. For important decisions, check whether conclusions change under other plausible priors and validate predictions on later or held-out data.

# Chapter 6 — Mutually Exclusive Events

Two events are **mutually exclusive** if they cannot both happen in the same trial. If event A happens, event B cannot happen, and vice versa.

## Main formulas

For mutually exclusive events A and B:

```text
A ∩ B = ∅
P(A and B) = 0
```

Because they cannot overlap, the probability that **A or B** happens is the sum of their probabilities:

```text
P(A or B) = P(A) + P(B)
```

For events that may overlap, use the general addition rule instead:

```text
P(A or B) = P(A) + P(B) − P(A and B)
```

We subtract the overlap so it is not counted twice.

## Example: one die roll

Let:

- A = the die shows 2.
- B = the die shows 5.

On one roll, the die cannot show both 2 and 5, so these events are mutually exclusive. Each has probability `1/6`:

```text
P(A and B) = 0
P(A or B) = 1/6 + 1/6 = 1/3
```

## Mutually exclusive is not the same as independent

Events are **independent** when knowing one happened does not change the probability of the other. For the die example, if A happened, B is impossible:

```text
P(B | A) = 0, but P(B) = 1/6
```

So A and B are not independent. More generally, if two mutually exclusive events both have positive probability, they cannot also be independent: their joint probability is 0, but the product of their probabilities is positive.

## Mutually exclusive and exhaustive categories

Events can be mutually exclusive and also **exhaustive**, meaning one of them must happen. For a single-label heart disease target, the categories `no disease`, `mild`, and `severe` are mutually exclusive if each patient belongs to exactly one category. If these are the only possible categories, they’re also exhaustive:

```text
P(no disease) + P(mild) + P(severe) = 1
```

This is common in single-label multiclass classification. In a **multilabel** task, one example may have several labels at once—such as a patient having both fever and cough—so labels are not necessarily mutually exclusive.

## Python example

This simulation checks two mutually exclusive events from one die roll. No roll can be both 2 and 5, so the estimated probability of both is zero. Their union occurs on either a 2 or a 5, with theoretical probability `1/3`.

```python
import numpy as np

rng = np.random.default_rng(42)
rolls = rng.integers(1, 7, size=100_000)

A = rolls == 2
B = rolls == 5

print("P(A):", A.mean())
print("P(B):", B.mean())
print("P(A and B):", (A & B).mean())
print("P(A or B):", (A | B).mean())
```

## Why this matters in ML

In a single-label classifier, the predicted classes for one example are mutually exclusive: the model returns one class as its prediction. The class probabilities from `predict_proba()` across all classes should sum to 1. In a multilabel classifier, each label is predicted separately, so multiple labels can be positive at the same time.

**Interview summary:** Mutually exclusive events cannot occur together, so their joint probability is zero and their “or” probability is the sum of their probabilities. They are generally dependent when both events have nonzero probability.

# Chapter 7 — Complementary Events

The **complement** of an event A is the event that **A does not happen**. It is written as `Aᶜ`, `not A`, or sometimes `A'`.

An event and its complement cannot happen at the same time, and one of them must happen:

```text
A ∩ Aᶜ = ∅
A ∪ Aᶜ = Ω
```

Their probabilities therefore add to 1:

```text
P(A) + P(Aᶜ) = 1
```

So the probability of the complement is:

```text
P(Aᶜ) = 1 − P(A)
```

## Example: rolling a die

Let A be the event “a fair die shows 6.” Its complement is “the die does not show 6.”

```text
P(A) = 1/6
P(Aᶜ) = 1 − 1/6 = 5/6
```

The two probabilities add to 1, because every roll either shows a 6 or does not.

## Using the complement to simplify a probability

“At least one” events can be easier to calculate by first finding the probability of **none** and subtracting from 1.

For n independent trials, each with probability p of an event:

```text
P(at least one event) = 1 − P(no events)
                      = 1 − (1 − p)ⁿ
```

For example, the probability of rolling at least one 6 in four rolls is:

```text
P(at least one 6) = 1 − P(no 6 in four rolls)
                  = 1 − (5/6)⁴
                  = 671/1296 ≈ 0.5177
```

The repeated-trial formula assumes the rolls are independent and have the same probability p. If independent trials have different event probabilities `p₁, p₂, ..., pₙ`, then:

```text
P(at least one event) = 1 − ∏ᵢ(1 − pᵢ)
```

## Complementary events in binary classification

In a binary classification problem, the positive and negative classes are complements. For a patient, “has heart disease” and “does not have heart disease” cannot both be true, and one of them must be true.

For a binary model’s probabilities given features x:

```text
P(Y = 0 | x) = 1 − P(Y = 1 | x)
```

If a model assigns a 0.78 probability to the positive class, it assigns 0.22 to the negative class. At a 0.5 decision threshold, the positive probability is higher, so the model predicts the positive class.

In a multiclass problem, the complement of one class is **all the other classes together**. For example:

```text
P(Y ≠ severe | x) = 1 − P(Y = severe | x)
```

## Python example

This simulates four die rolls per trial and estimates the chance of at least one 6. It also estimates the complementary event—no 6—and checks that the two estimates add to about 1.

```python
import numpy as np

rng = np.random.default_rng(42)
rolls = rng.integers(1, 7, size=(100_000, 4))

at_least_one_six = (rolls == 6).any(axis=1)
no_six = ~at_least_one_six

print("At least one 6:", at_least_one_six.mean())
print("No 6:", no_six.mean())
print("Sum:", at_least_one_six.mean() + no_six.mean())
```

The estimated probability of at least one 6 should be close to `671/1296`, and the probability of no 6 should be close to `(5/6)⁴`. Simulation estimates vary slightly due to randomness.

**Interview summary:** The complement of A is “not A,” and its probability is `1 − P(A)`. This is especially useful for calculating “at least one” probabilities by first calculating the simpler “none” event.

# Chapter 8 — Bayesian Inference

**Bayesian inference** is the process of updating what we believe about an unknown quantity after observing data. It combines a prior belief with a model for how the data could have been generated, then produces a posterior distribution.

```text
Posterior ∝ Likelihood × Prior
```

More precisely:

```text
p(θ | data) = p(data | θ) × p(θ) / p(data)
```

Here, `θ` is an unknown parameter, such as a claim probability or model coefficient.

- **Prior, `p(θ)`:** uncertainty about the parameter before seeing the current data.
- **Likelihood, `p(data | θ)`:** how likely the observed data is for each possible value of the parameter.
- **Posterior, `p(θ | data)`:** updated uncertainty about the parameter after seeing the data.
- **Evidence, `p(data)`:** a normalizing quantity that makes the posterior integrate or sum to 1.

Bayes’ theorem is the rule used to update the prior into the posterior. Bayesian inference is the broader process: choose a prior and likelihood, update them with data, and interpret the posterior.

## Worked example: claim probability

Suppose `θ` is the chance that a policy has a claim during a fixed period. Before observing this period’s data, we use a Beta prior:

```text
θ ~ Beta(2, 18)
```

The prior mean is `2 / (2 + 18) = 0.10`, or 10%.

Now suppose we observe **15 claims across 100 policy exposures**. With a binomial likelihood and Beta prior, the posterior is:

```text
Posterior = Beta(prior α + claims, prior β + non-claims)
          = Beta(2 + 15, 18 + 85)
          = Beta(17, 103)
```

The posterior mean is:

```text
17 / (17 + 103) ≈ 0.142
```

So the updated estimate of the claim probability is about **14.2%**. The posterior is a distribution, not just one estimate, so we can also describe how uncertain that estimate is.

## Credible intervals

A **95% Bayesian credible interval** is an interval containing 95% of the posterior probability, given the model, prior, and observed data. It lets us express uncertainty about the unknown parameter.

```python
from scipy.stats import beta

prior_alpha = 2
prior_beta = 18
claims = 15
exposures = 100

posterior_alpha = prior_alpha + claims
posterior_beta = prior_beta + exposures - claims

posterior_mean = beta.mean(posterior_alpha, posterior_beta)
credible_interval = beta.ppf(
    [0.025, 0.975],
    posterior_alpha,
    posterior_beta,
)

print("Posterior mean:", posterior_mean)
print("95% credible interval:", credible_interval)
```

`scipy.stats.beta` provides the Beta distribution’s mean and quantiles for this conjugate model. See the [SciPy Beta distribution documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html).

A Bayesian credible interval is not the same interpretation as a frequentist confidence interval. The Bayesian interval assigns posterior probability to parameter values, conditional on the prior, likelihood, and data. A frequentist confidence procedure describes how often intervals constructed by that procedure would contain a fixed parameter over repeated samples.

## Posterior predictive distribution

Bayesian inference can also produce predictions for new observations by averaging over parameter uncertainty:

```text
p(new outcome | data) = ∫ p(new outcome | θ) × p(θ | data) dθ
```

For the claim example, this gives a predictive distribution for whether a future policy has a claim, rather than treating 14.2% as perfectly known.

## How Bayesian inference is used in ML

- **Insurance:** Estimate claim rates by region or product while expressing uncertainty, especially for groups with limited exposure.
- **Hierarchical models:** Share information across related groups so estimates for small groups are not based only on a few observations.
- **Bayesian regression:** Represent uncertainty about coefficients and predictions, then carry it into forecast intervals.
- **Decision-making:** Use posterior probabilities to compare possible actions while considering the costs of different outcomes.

For simple conjugate models, libraries such as `scipy.stats` can calculate posterior summaries directly. For more complex Bayesian regression or hierarchical models, **PyMC** can approximate posterior distributions using methods such as Markov chain Monte Carlo (MCMC).

## Assumptions and practical checks

Bayesian inference is not assumption-free. Results depend on the prior, likelihood, and whether the observations are representative of the setting where predictions will be used. Check whether the conclusions change under other plausible priors, inspect posterior predictive behavior, and validate predictions on held-out or later data.

**Interview summary:** Bayesian inference updates a prior distribution using a likelihood to obtain a posterior distribution. The posterior represents uncertainty about unknown parameters after seeing the data and can be used to make uncertainty-aware predictions.

# Chapter 9 — Prior, Likelihood, and Posterior

In Bayesian modeling, the **prior**, **likelihood**, and **posterior** play different roles:

```text
Posterior ∝ Prior × Likelihood
```

- The **prior** describes uncertainty about an unknown parameter before observing the current data.
- The **likelihood** describes how compatible the observed data is with each possible parameter value.
- The **posterior** describes uncertainty about the parameter after combining the prior and the data.

The denominator in Bayes’ rule is the **evidence**. It normalizes the posterior so all its probabilities add or integrate to 1.

## Insurance example: claim probability

Let `θ` be the probability a policy has a claim during a fixed period. Suppose our prior is:

```text
θ ~ Beta(2, 18)
```

The prior mean is `2 / (2 + 18) = 0.10`. Before seeing the current data, this prior places its average claim probability at 10% while still allowing uncertainty around that value.

Now observe 15 claims across 100 policy exposures. The binomial likelihood for these data is:

```text
P(data | θ) = C(100, 15) × θ¹⁵ × (1 − θ)⁸⁵
```

This likelihood is larger for values of `θ` that make 15 claims in 100 exposures more plausible. It is a function of `θ` after the observed data are fixed; it is not itself a probability distribution over `θ` until normalized with the prior.

Because the Beta prior and binomial likelihood are conjugate, the posterior has a simple form:

```text
Posterior = Beta(prior α + claims, prior β + non-claims)
          = Beta(2 + 15, 18 + 85)
          = Beta(17, 103)
```

The posterior mean is:

```text
17 / (17 + 103) ≈ 0.142
```

The posterior mean claim probability is about **14.2%**. The data’s maximum-likelihood estimate is `15 / 100 = 15%`; the posterior mean is a little lower because the prior was centered at 10%.

## Prior strength matters

Two priors can have the same average but different strengths. For example, `Beta(2, 18)` and `Beta(20, 180)` both have mean 10%, but the second is more concentrated around that mean. With the same 15 claims in 100 exposures:

```text
Beta(2, 18)   → posterior Beta(17, 103), mean ≈ 14.2%
Beta(20, 180) → posterior Beta(35, 265), mean ≈ 11.7%
```

The more concentrated prior pulls the posterior more strongly toward 10%. Choose prior strength carefully, and check whether conclusions change under other plausible priors.

## Python calculation

The `scipy.stats.beta` distribution can calculate the posterior mean and quantiles for this Beta-binomial model. [SciPy Beta distribution documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html)

```python
from scipy.stats import beta

prior_alpha = 2
prior_beta = 18
claims = 15
exposures = 100

posterior_alpha = prior_alpha + claims
posterior_beta = prior_beta + exposures - claims

posterior_mean = beta.mean(posterior_alpha, posterior_beta)
credible_interval = beta.ppf(
    [0.025, 0.975],
    posterior_alpha,
    posterior_beta,
)

print("Posterior mean:", posterior_mean)
print("95% credible interval:", credible_interval)
```

## How the three parts are used

1. **Choose a prior** based on previous data, domain knowledge, or a weakly informative assumption.
2. **Specify a likelihood** that matches the data type. For example, use a binomial likelihood for a count of claims out of policy exposures.
3. **Update to the posterior** after observing data. Summarize it with a mean, median, credible interval, or probability of a decision-relevant range.
4. **Check the model** by simulating data from the prior and posterior predictive distributions and comparing those simulations with what is plausible or observed.

## Connection to real-world ML

In insurance ML, a prior can stabilize estimates for small regions or products, the likelihood describes observed claims given their exposures, and the posterior gives updated uncertainty about each group’s claim rate. Hierarchical models can allow groups to share information while retaining group-specific estimates.

For more complex models, libraries such as **PyMC** use sampling methods such as MCMC to approximate posterior distributions. The same prior-likelihood-posterior structure applies, even when the posterior cannot be written in a simple closed form.

**Interview summary:** The prior represents uncertainty before the current data, the likelihood measures how compatible the observed data is with parameter values, and the posterior combines both to represent updated uncertainty.

# Chapter 10 — Random Variables

A **random variable** assigns a number to the outcome of a random process. It isn’t the same as an ordinary variable whose value we choose; its value depends on what outcome occurs.

For example, after observing one policy period, let `X` equal 1 if the policy had a claim and 0 otherwise. The actual value of X is a **realization** of the random variable.

## Discrete and continuous random variables

A **discrete** random variable has a countable set of possible values. Examples include:

- Number of insurance claims in a month.
- Number of patients flagged by a classifier.
- Number of heads in 10 coin tosses.

A **continuous** random variable can take any value in a range. Examples include:

- House sale price.
- Time until a claim is reported.
- A measured blood pressure value.

## Probability mass function (PMF)

For a discrete random variable X, the PMF gives the probability of each possible value:

```text
pₓ(x) = P(X = x)
```

All possible values’ probabilities must add to 1:

```text
Σₓ P(X = x) = 1
```

For example, if one policy has a 10% claim probability, define X as 1 for a claim and 0 otherwise:

```text
P(X = 1) = 0.10
P(X = 0) = 0.90
```

## Probability density function (PDF)

For a continuous random variable, the PDF describes how probability is distributed across values. A PDF value is a **density**, not the probability of exactly that value. Probabilities come from areas over intervals:

```text
P(a ≤ X ≤ b) = ∫ₐᵇ fₓ(x) dx
```

For a continuous variable, the probability of exactly one value is zero:

```text
P(X = x) = 0
```

For example, a model’s predicted distribution for house price can assign probability to a price interval, such as between $400,000 and $450,000, rather than to one exact price.

## Cumulative distribution function (CDF)

The CDF gives the probability that the random variable is at most a value x:

```text
Fₓ(x) = P(X ≤ x)
```

For a discrete variable, it adds PMF values up to x. For a continuous variable, it is the area under the PDF up to x. The CDF is useful for answering questions such as “What is the chance total claims are no more than 20?”

## Expected value

The **expected value** is the long-run average value over many repetitions. It does not have to be a value that can occur in one trial.

For a discrete variable:

```text
E[X] = Σₓ x × P(X = x)
```

For a continuous variable:

```text
E[X] = ∫₋∞^∞ x × fₓ(x) dx
```

If a policy has a 10% chance of one claim and otherwise has zero claims, the expected number of claims for that policy is:

```text
E[X] = 1 × 0.10 + 0 × 0.90 = 0.10 claims
```

That doesn’t mean a single policy has 0.10 of a claim. It means the average across many comparable policies is 0.10 claims per policy period.

## Variance and standard deviation

**Variance** measures how spread out a random variable’s values are around its expected value:

```text
Var(X) = E[(X − E[X])²]
```

**Standard deviation** is the square root of variance:

```text
SD(X) = √Var(X)
```

For a binary claim indicator with probability `p`:

```text
E[X] = p
Var(X) = p × (1 − p)
```

At `p = 0.10`, the variance is `0.10 × 0.90 = 0.09`, and the standard deviation is 0.30.

For the number of claims across 100 independent policies, the count is binomial:

```text
N ~ Binomial(n = 100, p = 0.10)
E[N] = n × p = 10 claims
Var(N) = n × p × (1 − p) = 9
SD(N) = 3 claims
```

## How random variables are used in ML

In supervised learning, the target `Y` is treated as a random variable, and the model uses features `X` to predict something about its distribution.

- In regression with squared-error loss, the ideal prediction is the conditional mean `E[Y | X = x]`.
- In binary classification, the model often estimates the conditional probability `P(Y = 1 | X = x)`.
- In probabilistic forecasting, the model may estimate a full distribution for the target so uncertainty and prediction intervals can be reported.

## Python simulation

This uses NumPy to simulate claim counts for 100,000 groups of 100 policies, with a 10% claim probability for each independent policy. The simulated mean should be close to 10 claims and the variance close to 9.

```python
import numpy as np

rng = np.random.default_rng(42)
claim_counts = rng.binomial(n=100, p=0.10, size=100_000)

print("Simulated mean:", claim_counts.mean())
print("Simulated variance:", claim_counts.var())
```

The simulation depends on the assumptions: each policy has the same claim probability, and policy outcomes are independent. If policies share weather or other risk factors, their claims may be dependent, and this binomial model may understate variation.

**Interview summary:** A random variable maps random outcomes to numbers. Its distribution is described with a PMF for discrete values or a PDF for continuous values; expectation describes its average, and variance describes its spread.

# Chapter 11 — Expected Value

The **expected value** of a random variable is its probability-weighted average over all possible outcomes. It describes the long-run average across many repetitions. It does not have to be a value that can occur in one trial.

## Discrete random variables

If X has possible values `x` with probabilities `P(X = x)`, then:

```text
E[X] = Σₓ x × P(X = x)
```

Each possible outcome is multiplied by its probability, and those weighted outcomes are added.

### Example: a fair die

A fair six-sided die has outcomes 1 through 6, each with probability `1/6`:

```text
E[X] = 1 × (1/6) + 2 × (1/6) + 3 × (1/6)
     + 4 × (1/6) + 5 × (1/6) + 6 × (1/6)
     = 3.5
```

You can’t roll a 3.5. It is the average result you’d approach over many rolls.

## Continuous random variables

For a continuous variable with probability density `fₓ(x)`, expected value is:

```text
E[X] = ∫₋∞^∞ x × fₓ(x) dx
```

The integral adds up each possible value weighted by its density.

## Example: expected insurance claims cost

Suppose each of 100 policies has a 10% chance of a claim, and the claim payout is $20,000 whenever a claim occurs. For one policy, the payout is $20,000 with probability 0.10 and $0 otherwise:

```text
Expected payout per policy
= (0.10 × $20,000) + (0.90 × $0)
= $2,000
```

For 100 policies, the expected total payout is:

```text
Expected total payout = 100 × $2,000 = $200,000
```

That is a long-run average, not a promise that exactly $200,000 will be paid in a particular period.

## Linearity of expected value

Expected values add even when the random variables are dependent:

```text
E[X + Y] = E[X] + E[Y]
```

More generally:

```text
E[aX + bY + c] = aE[X] + bE[Y] + c
```

This is useful when calculating expected totals across policies, customers, or model outcomes. Independence is not required for this rule.

## Expected value conditional on features

In ML, the expected target value given features `X = x` is:

```text
E[Y | X = x]
```

For regression with **squared-error loss**, the ideal prediction is the conditional mean `E[Y | X = x]`. If the target is binary and coded 0 or 1, then:

```text
E[Y | X = x] = P(Y = 1 | X = x)
```

For example, if `Y = 1` means a policy makes a claim, a classifier’s estimated claim probability is also the expected value of that 0/1 target. With **absolute-error loss**, the conditional median is the optimal prediction instead of the conditional mean.

## NumPy simulation

This simulates aggregate payouts for 100 policies over 100,000 periods. Each policy independently has a 10% chance of a $20,000 claim. The simulated average total should be close to the theoretical expected total of $200,000.

```python
import numpy as np

rng = np.random.default_rng(42)
n_periods = 100_000
n_policies = 100
claim_probability = 0.10
claim_payout = 20_000

claim_counts = rng.binomial(
    n=n_policies,
    p=claim_probability,
    size=n_periods,
)
total_payouts = claim_counts * claim_payout

print("Simulated average total payout:", total_payouts.mean())
print("Theoretical expected total payout:",
      n_policies * claim_probability * claim_payout)
```

The simulation average won’t usually equal the expectation exactly. As the number of simulated periods grows, it will generally get closer.

**Interview summary:** Expected value is a probability-weighted average. In regression, squared-error training targets the conditional expected value of the outcome given the features; for a binary 0/1 target, that expectation is the positive-class probability.
