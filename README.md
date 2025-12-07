<p align="center">
  <img src="assets/InjuryX_cover.jpg" alt="INJURYx Cover" width="850">
</p>

# 🏀 **INJURYx**  

## Short-Term Injury Risk Prediction in the NBA

Capstone Project — MIT Emerging Talent (Cohort 6)

INJURYx is a solo capstone research project developed for the **MIT Emerging Talent Program in Computer & Data Science**.  
It explores how **public NBA data (2016–2025)** — schedules, travel, workload, and injury history — can be transformed into **calibrated short-term injury risk estimates** using modern machine learning.

The project investigates not only **whether** public data can predict injuries, but **how reliably**, **how ethically**, and **how responsibly** such predictions can be communicated.

This repository serves as the **public-facing artifact** for my capstone project.

---

## 👤 **Project Author**

**Chrismy Augustin**  
MIT Emerging Talent — Cohort 6  
📍 Data Science | Sports Analytics  
🔗 GitHub: <https://github.com/likechrisss>  

---

## 🎯 **Project Focus**

| Category | Details |
|---------|---------|
| **Program** | MIT Emerging Talent – Certificate in Computer & Data Science |
| **Track** | ELO2 — Capstone Project |
| **Type** | Solo Data Science Research |
| **Title** | *INJURYx: Short-Term Injury Risk Prediction in Professional Basketball* |
| **Domain** | Sports Analytics, Machine Learning, Player Health |
| **Timeline** | September–December 2025 |
| **Deliverables** | Public artifact · Final presentation · Written reflection |

---

## 🔍 **Project Overview**

### **Why This Problem Matters**

Injuries shape careers, influence playoff outcomes, and impact team success.  
NBA organizations rely on private biometrics and medical data — but none of this is public.

Yet, even publicly available data contains meaningful signals:

- schedule congestion  
- travel burden  
- workload accumulation  
- injury history  

This leads to the central question:

> **Using only public data, can we estimate next-7-day injury risk reliably enough to support research and analytics?**

---

## 🧠 **Project Goals**

### **1. Dataset Construction (2016–2025)**  

Capturing:

- Back-to-back games (B2B)  
- 3-in-4 and 5-in-7 schedule density  
- Travel miles and average leg distance  
- Height, weight, age, experience  
- 1-year, 3-year, and career injury history  
- Next-7-day injury labels  

---

### **2. Baseline Modeling**

- XGBoost per-game models  
- Position-specific variants  
- Interaction features (workload × travel × injury history)

---

### **3. Model Evaluation**

- AUC  
- Precision · Recall · F1  
- Balanced accuracy  
- Position-level performance  

---

### **4. Calibration**

- Platt scaling  
- Isotonic regression  
- Brier score comparison  
- Decile calibration curves  

---

### **5. Threshold Optimization**

- Threshold sweeps  
- Cost-weighted strategies (FN > FP)  
- Stakeholder-specific cutoffs  

---

### **6. Ethical Considerations**

- Injury prediction ≠ diagnosis  
- Communicate uncertainty clearly  
- Prevent misuse in contract or player valuation contexts  

---

## 🔬 **Summary of the Research**

Key insights so far:

- **Prior injury** is the most powerful predictor.  
- **Schedule density** and **travel load** contribute measurable fatigue effects.  
- Injury prediction is **partially stochastic** — perfect accuracy is impossible.  
- **Calibration** significantly improves probability reliability.  
- **Threshold selection** depends on use-case priorities, not just metrics.

📄 Full synthesis: `0_domain_study/summary_of_our_understanding.md`

## 🔎 **Research Question**

📄 Full version: `0_domain_study/research_question.md`

**How accurately and reliably can we predict next-7-day NBA injury risk using public data, and how do calibration and threshold decisions shape the interpretability and usefulness of these predictions?**

---

## 📚 **Domain Research & Background**

The **`0_domain_study/`** directory includes:

- Problem Statement  
- Initial Questions  
- Literature Review  
- Constraints  
- Summary of Understanding  
- Technical Glossary  

These documents form the **conceptual framework** supporting the capstone project.

---

## **Milestones**

| Milestone | Description                                  | Status        |
|-----------|----------------------------------------------|---------------|
| **0**     | Repo Setup + Domain Study                    | ✅ Complete   |
| **1**     | Problem Statement + Research Question        | ✅ Complete   |
| **2**     | Data Collection + Modeling Strategy          | 🟡 In Progress |
| **3**     | Data Analysis + Non-Technical Summary        | 🟡 In Progress |
| **4**     | Communication Strategy + Public Artifact     | ⏳ Upcoming   |
| **5**     | Final Presentation (2.5 minutes)             | ⏳ Upcoming   |

## 📁 **Repository Structure**

```text
/
├── README.md                     - Public-facing artifact (this file)
├── guide.md                      - How to navigate the domain study
│
├── 0_domain_study/               - Research framing & conceptual work
├── 1_datasets/                   - Raw → interim → processed data
├── 2_data_preparation/           - Ingestion & feature engineering
├── 3_data_exploration/           - EDA & data validation
├── 4_data_analysis/              - Baselines, calibration, thresholding
├── 5_communication_strategy/     - Visuals, drafts, narratives
└── 6_final_presentation/         - Capstone slides & video
---

## 📢 **Public-Facing Artifact**

This repository fulfills the MIT Emerging Talent Capstone requirement for a **public-facing artifact**. It serves as:

- A portfolio-ready demonstration of end-to-end data science work  
- Evidence of technical depth (pipelines, ML modeling, calibration, evaluation)  
- A transparent, reproducible injury-risk analysis framework  
- Documentation suitable for interviews, academic review, and collaboration  
- The foundation for the final ELO2 presentation  

This artifact represents the complete lifecycle of the project:  
from domain research → dataset design → modeling → calibration → communication.

---

## 🧭 Working Principles

- **Scientific Integrity** — communicate risk as probability, not certainty  
- **Reproducibility** — deterministic pipelines and version-controlled datasets  
- **Ethical Awareness** — avoid misuse of injury predictions in sensitive contexts  
- **Transparency** — clearly articulate assumptions, constraints, and limitations  
- **Iteration** — continuously refine models with evidence-based improvements  
- **Clarity** — prioritize readability, documentation, and interpretability  

These principles guide both the technical execution and ethical framing of INJURYx.

---

## 📬 Contact

For questions, feedback, or collaboration inquiries:

**Chrismy Augustin**  
📍 Data Science & Sports Analytics  
🔗 GitHub: https://github.com/likechrisss  

---

## 🔑 License

This project is released under the **MIT License**.  
You are free to use, modify, and distribute the material with appropriate attribution.  
See the `LICENSE` file for full details.

---
