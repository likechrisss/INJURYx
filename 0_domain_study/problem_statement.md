# Problem Statement

## 1. Context

In the National Basketball Association (NBA), player health is a central determinant of both team success and individual careers. Injuries:

- Alter competitive balance by forcing teams to play without key contributors.
- Affect playoff outcomes and long-term franchise planning.
- Shorten careers and impact long-term physical and mental health of athletes.
- Carry substantial financial consequences through guaranteed contracts, missed games, and reduced fan engagement.

Despite the massive economic and human stakes, most injury management and risk estimation processes remain a mixture of:

- Subjective expert judgment (coaches, trainers, medical staff),
- Localized data (internal GPS, biometric monitoring, force-plate testing),
- Retrospective analysis rather than proactive, systematic risk prediction.

At the same time, there is now a decade of publicly available data on NBA games (2016–2025 in this project) including schedules, locations, travel distances, and injury logs. This creates an opportunity to explore whether **simple, transparent, and reproducible models** can provide useful insight into short-term injury risk using only publicly observable information.

---

## 2. Practical Problem

Teams, analysts, and sports-medicine professionals often ask some version of the same question:

> “Given this player’s recent workload, travel schedule, physical profile, and injury history, how likely is it that they will sustain an injury in the very near future?”

Currently, there is no widely accessible, open, and empirically evaluated tool that answers this question using public data in a statistically rigorous way.

Instead:

- Schedule difficulty is discussed qualitatively (“brutal road trip”, “tough back-to-back”) without explicit risk quantification.
- Injury reports are mostly descriptive and reactive (who is already hurt), not predictive (who might be at elevated risk soon).
- Sports analytics content rarely distinguishes between **calibrated risk probabilities** and raw model scores, making outputs difficult to interpret and potentially misleading.

This leaves a gap between the **data that exists** and the **support that decision-makers receive**.

---

## 3. Analytical Problem

From a modeling perspective, we are confronted with several intertwined challenges:

1. **Defining the prediction target**

   - What exactly counts as an “injury”?
   - Should we predict any missed game due to injury, only new injuries, or only injuries beyond a certain severity?
   - Over what time horizon should we predict?  
     This project focuses on a **next-7-day horizon**, operationalized at the **player-game** level.

2. **Handling imperfect and noisy labels**

   - Public injury logs may be incomplete, inconsistently coded, or confounded by “rest” and “load management”.
   - Some injuries occur during games, others between games; some are chronic, others acute.

3. **Feature construction from observable data**

   Using only public data, we must encode:

   - **Schedule and workload**: games played, minutes, back-to-backs (B2B), 3-in-4, 5-in-7, rest days.
   - **Travel load**: distances between arenas, average leg distances on road trips.
   - **Player physical profile**: height, weight, approximate age and experience.
   - **Injury history**: prior injuries over 1-year and 3-year windows, cumulative career counts.

   These features are proxies for underlying biomechanical and physiological stresses that we cannot directly observe.

4. **Class imbalance and stochasticity**

   - Even in high-stress contexts, most players **do not** get injured in the next few days.
   - Many injuries result from random contact events or awkward landings that are inherently hard to predict.
   - This leads to a rare-event prediction setting with noisy labels, where naive models can achieve reasonable accuracy by mostly predicting “no injury”.

5. **Probability calibration and decision thresholds**

   - Raw machine-learning scores do **not** directly correspond to real-world probabilities.
   - Without proper calibration, a model might say “0.95” when the true frequency is closer to “0.75”, leading to over-reaction and mistrust.
   - Moreover, different stakeholders care about different error trade-offs:
     - Medical staff may prioritize **avoiding false negatives** (missing high-risk players).
     - Teams may want to control **false positives** (flagging too many players and disrupting rotations).

   Designing calibrated models and choosing thresholds that reflect these trade-offs is a core part of the problem.

---

## 4. Stakeholders and Use Cases

The system we are designing could serve multiple stakeholders:

- **Team medical and performance staff**:  
  as an additional, transparent signal about short-term external workload and travel risk, complementing internal metrics.

- **Coaches and load-management planners**:  
  to identify potential “red zones” in the schedule where additional rest or minute restrictions might be beneficial.

- **Analysts and researchers**:  
  to study how schedule, travel, and prior injuries interact with observed injury outcomes over multiple seasons.

- **Fans and media**:  
  to frame discussions of schedule difficulty and player availability in a more quantitative, evidence-based way.

However, the project is intentionally grounded in **publicly available data and academic transparency**, not in confidential deployment within an NBA organization.

---

## 5. Research Gap

Several gaps justify this project:

1. **Lack of open, end-to-end pipeline**  
   There is no widely shared, reproducible pipeline that goes from:
   - raw public NBA injuries + schedules →  
   - cleaned and enriched datasets →  
   - engineered features →  
   - calibrated predictive models →  
   - interpretable thresholded decisions.

2. **Limited focus on calibration in sports injury modeling**  
   When injury models are published, they often emphasize AUC/accuracy but rarely examine:
   - Brier scores
   - calibration curves
   - over/under-confidence at different risk levels.

3. **Short-term prediction with interpretable features**  
   Much of the internal team work may rely on proprietary tracking; open work often focuses on season-level durability or availability.  
   There is comparatively little open work on **per-game, next-7-days risk** that explicitly leverages schedule + travel structure.

4. **Structured threshold optimization for practical use**  
   Thresholds are frequently chosen arbitrarily (e.g., 0.5 by default). There is a need to systematically:
   - explore thresholds across metrics (F1, recall, specificity, balanced accuracy),
   - incorporate asymmetric costs (false negatives vs false positives),
   - and document the resulting trade-offs.

---

## 6. Project Goal

Given these constraints and gaps, the project’s central goal is:

> To build and analyze a transparent, reproducible baseline system that predicts **next-7-day injury risk** for NBA players using schedule, travel, prior injury, and physical features from 2016–2025, and to rigorously evaluate its discrimination, calibration, and threshold-based decision behavior.

Concretely, the project will:

1. **Construct robust datasets** from public sources:
   - Raw: injury logs, arenas, schedules.
   - Interim: cleaned injuries, enriched schedules, team rosters.
   - Processed: per-game features (`per_game_next7.parquet`), season-level features, labels.

2. **Implement baseline models**:
   - Focus on XGBoost at first, using interpretable features (games, B2B, travel miles, prior injuries, age, etc.).
   - Evaluate per-game next-7-day prediction performance using AUC, F1, recall, specificity.

3. **Apply and compare calibration methods**:
   - Uncalibrated model scores.
   - Platt (sigmoid) scaling.
   - Isotonic regression.
   - Compare using Brier score and decile calibration tables.

4. **Optimize decision thresholds**:
   - Sweep thresholds and compute metrics for each.
   - Explore different cost settings (e.g., false negative cost 3× or 5× false positive).
   - Identify thresholds appropriate for different hypothetical stakeholders.

5. **Document limitations and ethical considerations**:
   - Make explicit that this is an exploratory, academic-style baseline.
   - Highlight where public data is insufficient, and where internal monitoring is irreplaceable.
   - Emphasize that the model is a supportive tool, not a diagnostic authority.

---

## 7. Expected Outcome

The intended outcome is *not* a perfect injury-prediction oracle, but rather:

- A well-documented, reproducible **baseline framework** that:
  - demonstrates what is and is not possible with public data,
  - quantifies the predictive value of schedule, travel, and prior injury features,
  - illustrates good practice in calibration and threshold design.

This framework can then serve as:

- A teaching and learning tool for sports analytics and ML pipelines.
- A foundation for future improvements (e.g., richer features, alternative models, survival analysis).
- A starting point for broader discussions about the responsible use of injury prediction in professional sports.

By clearly stating the problem, constraints, and purpose, this domain study anchors the rest of the project in a grounded and realistic understanding of the NBA injury risk landscape.
