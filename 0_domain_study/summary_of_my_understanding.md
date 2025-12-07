# Summary of Our Understanding

This document synthesizes what we currently understand about short-term NBA injury risk, based on domain knowledge, literature insights, data exploration, and early baseline modeling. It captures the conceptual foundations that guide how we interpret results and design the modeling pipeline.

---

## 1. Injuries Are Multifactorial but Not Entirely Random

Basketball injuries emerge from a combination of:

- accumulated mechanical stress,
- inadequate recovery,
- residual weakness from previous injuries,
- external factors such as travel and congested schedules,
- and genuinely unpredictable events (contact, awkward landings, acute trauma).

Our early work reinforces a key principle from sports science:

> **While many injuries are stochastic, enough of them follow patterns related to workload and history that prediction is possible—imperfectly but meaningfully.**

This motivates the search for **probabilistic signals**, not deterministic predictions.

---

## 2. Prior Injury History Is the Most Consistent and Informative Predictor

Across both literature and our features:

- prior injuries within 1 year,
- prior injuries within 3 years,
- total career injury count,

consistently carry strong predictive value.

This aligns with decades of medical research showing that tissue weakened by previous trauma is more susceptible to reinjury, and that chronic patterns of injury often signal structural or biomechanical vulnerabilities.

Our models reflect this:

- players with richer prior-injury profiles tend to generate higher baseline risk scores,
- interactions between **prior injury × current workload** produce meaningful signals.

Understanding this dynamic is central to interpreting output probabilities.

---

## 3. Schedule Density and Travel Introduce Real, Observable Stress

The NBA schedule is uniquely demanding:

- back-to-backs,
- 3-in-4,
- 5-in-7,
- long flights,
- multi-game road trips,
- compressed periods after time-zone travel.

Travel and schedule congestion are not the sole causes of injuries, but they **modulate baseline fatigue**, influencing neuromuscular control, sleep, reaction time, and cumulative load.

Our modeling and exploratory data indicate:

- injury probability increases after sequences of high schedule density,
- large travel legs correspond with small but consistent elevations in predicted risk,
- schedule-related features improve model performance even when controlling for prior injury.

The signal is not overwhelming—but it is real.

---

## 4. Physical Attributes Matter, but Only in Interaction With Other Factors

Height, weight, age, and experience are insufficient on their own to meaningfully predict injury. However:

- heavier and taller players may respond differently to frequent travel,
- older players accumulate fatigue differently and may require longer recovery cycles,
- rookies and young players often have different minute distributions and adjustment periods.

Our understanding is that **physical phenotype acts as a moderator variable**, shaping how workload and travel affect each player.

This underscores the importance of engineered interaction features, rather than raw physical measures alone.

---

## 5. Short-Term Injury Prediction Is Feasible, but Bounded by Uncertainty

Our baseline models achieve:

- moderate AUC values (~0.67–0.70),
- reasonable recall and F1 scores given the domain,
- meaningful lift over random baselines.

This demonstrates that:

> **Publicly available data contains enough signal to anticipate elevated risk windows, but not enough to fully capture the complex biomechanics of injury events.**

Injury prediction is therefore a **probabilistic estimation problem**, not a classification problem with crisp ground truth.

Models should be interpreted as highlighting **risk trends** rather than specifying exact outcomes.

---

## 6. Calibration Is Essential for Trustworthy Risk Interpretation

Raw machine-learning probabilities are not reliable indicators of actual injury likelihood. We observed that:

- uncalibrated XGBoost tends to be overconfident, especially in higher risk ranges,
- Platt scaling provides the most stable probability calibration (lowest Brier score),
- isotonic regression sometimes improves discrimination slightly but behaves less smoothly in sparse regions.

A key understanding is that:

> **Without calibration, risk scores cannot be interpreted responsibly or communicated to non-technical users.**

Calibration transforms the model from a "black-box score generator" into a more interpretable decision-support tool.

---

## 7. Threshold Selection Depends Entirely on Stakeholder Priorities

There is no single optimal threshold for injury prediction. The “best” threshold varies depending on:

- whether false negatives or false positives are more damaging,
- whether the system is used for training decisions, load management, or research,
- how much intervention cost (e.g., rest, minutes reduction) a team is willing to accept.

Our work confirms that:

- high recall thresholds catch more at-risk players but produce more false alarms,
- precision-focused thresholds miss more injuries,
- cost-sensitive thresholds (FN > FP) perform differently depending on roster strategy.

Thus:

> **Thresholding is not a technical step—it is a policy choice.**

The responsibility lies with the user, not the model.

---

## 8. Public Data Imposes Real but Manageable Limitations

We cannot observe:

- in-game biomech
