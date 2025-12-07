# Constraints

This document details the limitations, boundaries, and contextual factors that shape what is possible—and not possible—in the NBA Injury Risk Prediction Project. These constraints influence data availability, methodological choices, interpretation of outcomes, and responsible use.

Constraints are grouped into:  

1) Data Constraints  
2) Modeling Constraints  
3) Temporal & Operational Constraints  
4) Ethical & Social Constraints  
5) Interpretability Constraints  
6) Practical/Maintenance Constraints

---

## 1. Data Constraints

### **1.1 Limited Access to Internal Biomechanical Data**

NBA teams collect highly granular internal metrics:  

- GPS tracking (jump load, accelerations, force profiles),  
- heart-rate variability,  
- recovery biomarkers,  
- force-plate asymmetry,  
- sleep quantity/quality,  
- in-practice workload.

None of these data sources are public; therefore our model must rely on **external proxies**, such as:

- number of games played,
- schedule density (B2B, 3-in-4, 5-in-7),
- travel miles,
- rest days.

This creates a fundamental ceiling on predictive power.

---

### **1.2 Imperfect and Noisy Injury Logs**

Public injury reports suffer from:

- incomplete data,  
- vague labels (“soreness”, “illness”, “rest”),  
- inconsistencies across teams and seasons,  
- unclear severity,  
- delayed reporting,
- masking of minor injuries.

Labels may therefore not reflect true health status.  
Noise in injury outcomes directly reduces achievable model accuracy and calibration quality.

---

### **1.3 No Access to True Exposure Minutes**

While games played can be quantified, public datasets often lack:

- consistently structured minutes played data,
- intensity of minutes,
- high-load vs. low-load game contexts.

Minutes are not always included or reliable, and missing them forces reliance on coarser schedule-based workload measures.

---

### **1.4 Ambiguity in Injury Definition**

We must choose a definition of “injury” such as:

- missed game due to injury,
- onset of a new injury,
- injury appearing in a report regardless of game status.

Different definitions produce different label distributions and may change what patterns the model learns.

---

### **1.5 Location and Travel Approximations**

Arena coordinates allow estimation of travel miles, but:

- actual flight paths differ from straight-line distances,  
- charters may not depart from host city airports,  
- time-zone fatigue effects are approximated,  
- recovery environments differ between teams.

Thus, travel features are meaningful but approximate.

---

## 2. Modeling Constraints

### **2.1 Class Imbalance**

Injuries are significantly less frequent than non-injuries.  
This leads to:

- biased models predicting “no injury” frequently,
- misleading accuracy metrics,
- unstable probability distributions,
- sensitivity to threshold choice.

Models must be evaluated using recall, F1, AUC, and Brier score—not raw accuracy.

---

### **2.2 Limited Predictability Due to Stochastic Events**

A large proportion of injuries are:

- contact-based,
- accidental,
- situational (e.g., landing on another player's foot),
- non-fatigue-induced traumas.

These events are fundamentally unpredictable with the available data.

---

### **2.3 Calibration Challenges**

Gradient boosting models are known to:

- overestimate probabilities at high scores,
- underestimate in low-to-mid ranges.

Calibration helps, but:

- isotonic regression can overfit with limited samples,
- Platt scaling assumes a global sigmoid transform,
- calibration quality is limited by noisy labels.

Thus, risk probabilities remain approximations.

---

### **2.4 Feature Interaction Complexity**

With limited data richness, it is difficult to fully capture:

- nonlinear interactions (e.g., age × travel × prior injury),
- player-specific adaptation curves,
- rehabilitation timelines.

XGBoost handles interactions, but model interpretability suffers when data cannot represent truly causal dynamics.

---

## 3. Temporal & Operational Constraints

### **3.1 Avoiding Data Leakage**

Temporal ordering must be respected:

- future games cannot influence past predictions,
- cumulative injury counts must stop at prediction date,
- schedule features must reflect only games played to date.

Operationalizing this increases dataset complexity.

---

### **3.2 Prediction Horizon Trade-offs**

Short horizons (1–3 days) may not capture enough signal.  
Long horizons (>14 days) dilute predictive specificity.

The chosen **next-7-day window** represents a compromise, but it imposes limitations:

- signals may be too sparse for some players,
- horizon may not align with clinical recovery timelines.

---

### **3.3 Player Availability Volatility**

Unpredictable events such as:

- last-minute scratches,
- trades,
- personal absences,
- G-League assignments,

introduce noise into predictions and historical feature reliability.

---

## 4. Ethical & Social Constraints

### **4.1 Risk of Misuse**

Injury predictions could be misused to:

- reduce playing time unfairly,
- influence contracts or trade value,
- stigmatize players with injury histories.

To mitigate this, the project:

- uses only public data,
- frames outputs as probability estimates, not diagnoses,
- emphasizes research purposes rather than operational deployment.

---

### **4.2 Transparency and Communication**

Probabilities must not be interpreted as certainties.  
Stakeholders may:

- overreact to high probabilities,
- underestimate low probabilities,
- ignore calibration uncertainty.

Interpretable documentation is essential to prevent misuse.

---

### **4.3 Privacy and Consent**

Because no personal medical data is used, privacy concerns are limited but still relevant when:

- discussing sensitive injury histories,
- presenting individual-level predictions publicly.

Even public injury data involves ethical sensitivity.

---

## 5. Interpretability Constraints

### **5.1 Limited Causal Interpretability**

XGBoost identifies correlations, not causes.  
Schedule-driven associations may coincide with:

- coaching strategies,
- rotational changes,
- tactical decisions,
- personal health management protocols.

Without deeper contextual data, causal claims cannot be made.

---

### **5.2 Baseline Models Are Not Diagnostic Tools**

We cannot infer:

- tissue readiness,
- muscle imbalances,
- biomechanical asymmetries,
- inflammation markers.

Models highlight elevated risk windows, not injury inevitability.

---

## 6. Practical, Deployment, and Maintenance Constraints

### **6.1 Scalability of Data Pipeline**

The pipeline must handle:

- multi-season datasets,
- changes in public injury reporting formats,
- new NBA season structures.

Ongoing maintenance is required for longitudinal relevance.

---

### **6.2 Versioning and Reproducibility**

Results depend on:

- exact feature engineering steps,
- splits used,
- model parameters,
- calibration method.

Small changes may significantly affect probability calibration or threshold performance.

---

## 7. Overall Synthesis

These constraints highlight that injury prediction is a **bounded problem**:

- Public data enables meaningful probabilistic estimation but not precise forecasting.
- Some features (prior injuries, schedule density) carry robust signal; others remain approximations.
- Calibration and thresholding are necessary but inherently uncertain.
- Ethical constraints shape how predictions can be responsibly communicated and interpreted.

These limitations do not invalidate the project; they define the scope and appropriate use of its outcomes.
