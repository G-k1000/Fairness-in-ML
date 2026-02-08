# Fair Classification and Equalized Odds  
**Course Project – Algorithmic Fairness**

This repository contains the code and experiments for a course project on **algorithmic fairness in supervised learning**, inspired by  
**Hardt, Price, and Srebro (2016)** — *Equality of Opportunity in Supervised Learning*.

The project studies how to transform arbitrary classifiers or scores into **fair predictors** that satisfy **equalized odds** or **equal opportunity**, using post-processing techniques.

---

## Project Objectives

The goals of this project are to:

- Understand formal definitions of group fairness in machine learning
- Study the limitations of “fairness through unawareness”
- Implement post-processing algorithms that enforce fairness constraints
- Apply these methods to real-world datasets
- Analyze the tradeoff between fairness and predictive performance

---

## Fairness Setting

We consider a supervised learning problem with:
- Outcome: $\( Y \in \{0,1\} \)$
- Prediction: $\( \hat Y \)$
- Protected attribute: $\( A \)$ (e.g. disability status, race)

Fairness is evaluated at the **group level**, meaning the predictor is treated as a black box and assessed only through the joint distribution of $\((Y, A, \hat Y)\)$.

---

## Fairness Definitions

### Demographic Parity
A predictor satisfies demographic parity if:
$$
  P(\hat{Y} = 1 \mid A=0) = P(\hat{Y} = 1 \mid A=1)
$$
While simple, this notion can significantly reduce accuracy and may lead to unfair outcomes when \(A\) is correlated with \(Y\).

---

### Equalized Odds
A predictor satisfies equalized odds if:
$$
P(\hat{Y}=1 \mid A=0, Y=y) = P(\hat{Y}=1 \mid A=1, Y=y),\; y\in\{0,1\}
$$

This ensures equal true positive rates and false positive rates across groups.

---

## Methodology

Rather than modifying model training, fairness is enforced using **post-processing**:

1. Train an unconstrained classifier or obtain a score
2. Compute group-conditional ROC curves
3. Express fairness constraints as linear constraints on TPR and FPR
4. Solve a linear program to find the optimal fair operating point
5. Recover a (possibly randomized) group-specific decision rule

This approach allows fairness constraints to be imposed **after training**, without access to model internals.

---

## Application: Fairness in Risk Assessment (COMPAS)

This application studies fairness in **score-based decision systems** using the COMPAS recidivism dataset compiled by ProPublica.

### Data Description

- **Score (\(R\))**: Discrete COMPAS risk score ranging from 1 (low risk) to 10 (high risk)
- **Outcome (\(Y\))**: Indicator of recidivism within 12 months following trial
- **Protected attribute (\(A\))**: Race  
  (African-American, Caucasian, Hispanic, and Other)

Because the score is discrete, the resulting ROC curves are step functions rather than smooth curves.

---

### Baseline Predictor

As a baseline, a single population-wide threshold was applied:

$$
  \hat Y = I_{\{R > 5\}}
$$

While this predictor achieves reasonable overall performance, it exhibits substantial disparities across racial groups. In particular:

- African-American individuals experience significantly higher true positive and false positive rates
- Other racial groups experience lower acceptance and rejection rates despite similar outcomes

This demonstrates that a fixed threshold applied to a biased score does not satisfy equalized odds.

---

### Fairness Enforcement

To enforce **equalized odds**, group-specific predictors were derived using post-processing:

1. Group-conditional ROC curves were computed for each racial group
2. The intersection of the convex hulls of these ROC curves was computed
3. An optimal target (FPR, TPR) was selected via linear programming
4. Group-specific decision rules were recovered using randomized thresholds

Due to score discretization, achieving the target operating point often requires **randomization over multiple thresholds**. By Carathéodory’s theorem, at most three thresholds are sufficient.

---

### Results and Interpretation

After applying equalized odds post-processing:

- All racial groups share the same true positive and false positive rates
- Error rate disparities present in the unconstrained predictor are eliminated
- Predictive performance is redistributed across groups:
  - True positives decrease for African-American individuals
  - True positives increase for other racial groups

This highlights the inherent tradeoff between fairness and accuracy when enforcing group-level constraints.

---

### Limitations

- Randomized decision rules reduce interpretability
- Individuals within the same group and score interval may receive different outcomes
- Discrete scores limit the granularity of attainable fairness targets

Despite these limitations, the COMPAS application illustrates how post-processing can correct systematic disparities in widely used risk assessment tools.


---

## Project Context

This project was completed as a **group assignment** for a course in **Statistical Machine Learning**.

The full report examines both the theoretical foundations and practical implementations of fairness in supervised learning.  
The **code included here corresponds exclusively to Part 4 of the report**, which focuses on implementing post-processing methods to enforce equalized odds and equal opportunity.

Other components of the project, including theoretical analysis and additional experiments, are presented only in the written report and are not part of this repository.
