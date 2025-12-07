# Research Question & Objectives

This document defines the central research question and the guiding objectives for the NBA Injury Risk Prediction Project. The aim is to establish a rigorous analytical foundation before engaging in model design, feature engineering, and evaluation.

---

## 1. Main Research Question

**How accurately can short-term injury risk (within the next 7 days) be predicted for NBA players using only publicly available information—such as schedule workload, travel patterns, physical attributes, and prior injury history—and how reliable and well-calibrated can such predictions become with modern machine-learning methods?**

This question integrates three core concerns:

1. **Predictive feasibility**  
   Is there enough signal in public data for a model to meaningfully anticipate injuries?

2. **Calibration and interpretability**  
   Can predicted probabilities be aligned with real-world frequencies to avoid misleading over- or under-confidence?

3. **Operational usefulness**  
   Even if imperfect, can these predictions support decision-making for health, rest planning, or analytics research?

---

## 2. Expanded Sub-Questions

To address the central inquiry, the following sub-questions structure the exploration:

### **2.1 Feature Value and Predictive Signal**

- Which categories of features (schedule density, travel load, prior injuries, physical factors) contribute most to predictive accuracy?
- Are there interactions between these features (e.g., prior injuries × games played × travel miles) that meaningfully influence risk?

### **2.2 Temporal Dynamics**

- Does a **next-7-day horizon** meaningfully capture actionable short-term injury patterns?
- How does predictive performance vary across different phases of the season (early, mid, playoff push)?

### **2.3 Player Differences**

- Are certain groups (by position, age, experience, prior injury patterns) systematically more predictable than others?
- Can a single model serve all players, or do subgroups require separate treatment?

### **2.4 Calibration and Reliability**

- How do uncalibrated XGBoost outputs compare to Platt scaling and isotonic regression?
- Can we achieve probability estimates that match observed injury frequencies in each risk decile?

### **2.5 Decision Thresholds and Trade-offs**

- What thresholds optimize important metrics (F1, recall, balanced accuracy)?
- How do different cost functions (e.g., FN = 3× FP) influence the “best” threshold?
- How should the system prioritize between:
  - **avoiding false negatives** (missing an at-risk player),
  - **controlling false positives** (overestimating risk)?

---

## 3. General Objective

To build a transparent, reproducible, and well-calibrated baseline framework for predicting short-term NBA injury risk using structured public data from 2016–2025, and to evaluate the strengths, limitations, and practical implications of such a system.

---

## 4. Specific Objectives

### **4.1 Data & Feature Engineering**

- Construct high-quality per-game datasets incorporating:
  - schedule density (B2B, 3-in-4, 5-in-7),
  - rest periods,
  - travel distances and average leg miles,
  - player physical attributes (height, weight, age, experience),
  - injury history (1-year, 3-year windows).

### **4.2 Model Development**

- Train baseline models using XGBoost for per-game next-7-day prediction.
- Evaluate core performance metrics (AUC, F1, recall, specificity).

### **4.3 Model Calibration**

- Compare uncalibrated predictions against:
  - **Platt scaling (sigmoid)**  
  - **Isotonic regression**
- Use Brier score and decile calibration tables to assess probability reliability.

### **4.4 Threshold Optimization**

- Systematically sweep thresholds to examine precision–recall trade-offs.
- Identify thresholds suited for different use cases (medical, coaching, analytics).
- Integrate cost-based analysis for real-world decision contexts.

### **4.5 Interpretability & Limitations**

- Analyze feature importance and highlight actionable insights.
- Document the limits of prediction using public data vs. internal NBA biomechanics.
- Assess ethical considerations surrounding injury prediction.

---

## 5. Expected Contribution

This project does not aim to create a definitive or medical-grade injury prediction tool. Rather, it seeks to contribute:

1. **A rigorous baseline model** anchored in public data and strong methodological transparency.  
2. **A calibrated risk-estimation framework** that can be trusted and interpreted responsibly.  
3. **A reproducible pipeline** that future analysts, researchers, and students can extend.  
4. **An evidence-based understanding** of how schedule, travel, and injury history interact in shaping short-term risk.

By articulating these questions and objectives clearly, this research establishes a principled foundation for all subsequent modeling, evaluation, and interpretation.
