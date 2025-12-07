# Initial Questions

This document captures the early guiding questions that shaped our exploration of NBA injury risk modeling. These questions emerged before any modeling or data engineering began and reflect the uncertainties, assumptions, and hypotheses that informed the direction of our work.

They serve as a reference point for understanding how our thinking evolved throughout the project.

---

## 1. Questions About the Phenomenon of Injury

### **1.1 What factors meaningfully contribute to short-term injury risk?**

Is injury risk primarily driven by accumulated workload, travel fatigue, prior injuries, biomechanical factors, or random events?  
Understanding this helps determine whether publicly available data contains enough predictive signal.

### **1.2 How much of injury occurrence is predictable vs. stochastic?**

Some injuries result from contact or freak accidents. We needed to assess whether short-term injuries follow patterns that can be detected from schedule and history alone.

### **1.3 Are different types of injuries governed by different dynamics?**

Soft-tissue overuse injuries may correlate strongly with workload, whereas acute traumatic injuries may not.  
Since public logs often lack detailed injury types, this uncertainty affects modeling approaches.

---

## 2. Questions About Data Quality and Target Definition

### **2.1 How should “injury” be operationally defined?**

Should we include:
- any game missed?
- only new injuries?
- only injuries with clear public documentation?
- multi-game absences?

This choice directly shapes the learning problem.

### **2.2 How reliable and complete are public injury logs?**

NBA reporting varies by team and by era; some injuries are concealed as “rest” or “illness”.  
We needed to know whether noise in labels would limit model accuracy.

### **2.3 Is a 7-day prediction window meaningful and actionable?**

Should the model focus on:

- next game,
- next 3 days,
- next 7 days,
- next 14 days?

We had to determine whether the **next-7-day window** balances usefulness with available signal.

### **2.4 Is per-game granularity the right modeling unit?**

Alternatives included:

- per-player-per-week,
- rolling windows,
- season-level durability prediction.

We initially questioned whether per-game would provide sufficient variability and temporal structure.

---

## 3. Questions About Feature Engineering

### **3.1 What schedule features best capture accumulated fatigue?**

We needed to test multiple proxies:

- back-to-backs (B2B),
- 3-in-4,
- 5-in-7,
- games played in last 4 and 7 days,
- rest days.

### **3.2 How should travel load be encoded?**

Distance between cities is clear, but:

- is total miles more predictive?
- is average leg distance better?
- should time zone changes be included?
- should long road trips be treated separately?

### **3.3 How should prior injuries be quantified?**

Questions included:

- 1-year vs. 3-year lookback periods  
- number of prior injury events vs. days missed  
- recency weighting  
- whether chronic injuries require different treatment

### **3.4 What interactions might matter?**

Examples:

- prior injury × high workload  
- travel × age  
- position × schedule density

We initially did not know which synthetic interactions would yield meaningful signal.

---

## 4. Questions About Modeling Strategy

### **4.1 Which baseline models make sense for this domain?**

Should we begin with logistic regression, decision trees, or XGBoost?  
We ultimately prioritized XGBoost for its robustness with tabular data and interactions.

### **4.2 How should class imbalance be handled?**

Injury cases are much less frequent than non-injury cases.  
This raised questions about:

- undersampling,
- oversampling,
- class weights,
- focus on recall vs. precision.

### **4.3 What role should calibration play?**

Before modeling, we anticipated that:

- raw probabilities would be overconfident,
- calibration might be necessary for risk communication.

This guided us toward early testing of Platt scaling and isotonic regression.

---

## 5. Questions About Evaluation and Usefulness

### **5.1 What metric best reflects real-world usefulness?**

Accuracy is not meaningful in a rare-event setting.  
We initially debated between:

- AUC,
- recall,
- F1,
- balanced accuracy,
- Brier score.

Each emphasizes different trade-offs.

### **5.2 How costly are false negatives vs. false positives?**

Missing a high-risk player may carry higher consequences than erroneously flagging a low-risk player.  
We needed to determine:

- how to weigh these errors,
- which stakeholder perspective to adopt.

### **5.3 Will stakeholders understand and trust the model?**

Even a good model is not useful if:

- outputs are not interpretable,
- probabilities are not calibrated,
- thresholds are arbitrary.

This raised questions about how to present results effectively.

---

## 6. Questions About Ethical and Practical Constraints

### **6.1 How should injury predictions be used responsibly?**

There is risk that injury predictions could be misused to:

- affect contract decisions,
- reduce playing time unfairly,
- stigmatize players.

We needed to consider ethical boundaries early.

### **6.2 What limitations must be communicated clearly?**

Key uncertainties include:

- unseen biomechanical loads,
- inconsistent reporting,
- randomness of injuries.

Managing expectations is a core requirement.

---

## 7. Summary

These initial questions guided our domain understanding and shaped the architecture of the project.  
Throughout the research process, some questions became clearer, others became more complex, and several informed the direction of our modeling choices.

They remain valuable reference points for interpreting results and understanding the scope and limitations of the system we are building.
