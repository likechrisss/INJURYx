# Literature Review — Injury Risk Prediction in Team Sports

This literature review summarizes key themes and findings from research on injury risk in professional team sports, with a focus on basketball and closely related contexts (soccer, rugby, Australian football). It is not exhaustive, but it highlights the concepts that most strongly influence how we design and interpret this project.

---

## 1. Workload and Overuse Injuries

A consistent theme across sports science is that **external workload** and **internal load** are major contributors to overuse injuries.

### 1.1 External Workload

External workload includes:

- number of games played within short windows,
- minutes per game,
- training load,
- high-intensity efforts such as sprints, jumps, and changes of direction.

Studies in basketball and soccer frequently report that:

- periods of **congested fixtures** (e.g., multiple games per week) are associated with increased risk of muscle injuries;
- abrupt spikes in workload, rather than high chronic load alone, may be particularly dangerous (“acute vs. chronic workload ratio” discussions).

For this project, we cannot access internal metrics (heart rate, RPE, GPS-based accelerations), so we approximate external workload using:

- back-to-backs (B2B),
- 3 games in 4 days,
- 5 games in 7 days,
- games played in the last 4 and 7 days,
- rest days between appearances.

These proxies are rooted in the general finding that **high frequency of competition with limited recovery is risky**, even if we cannot directly measure internal physiological strain.

### 1.2 Acute vs. Chronic Load

In many sports, the literature distinguishes:

- **chronic load** — rolling average workload over weeks,
- **acute load** — recent spike compared to chronic baseline.

High acute-to-chronic ratios are often associated with injury risk. Although our public data is limited, this concept inspires features such as:

- recent games vs. season-to-date games,
- recent minutes vs. long-term minutes,
- recent travel vs. seasonal travel exposure.
[Tsilimigkras, T., & Kakkos, I. (2024)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11366842/)
[Rossi, A., Pappalardo, L., & Cintia, P. (2021)](https://www.mdpi.com/2075-4663/10/1/5)

---

## 2. Travel, Scheduling, and Circadian Disruption

Professional leagues like the NBA impose heavy **travel demands** on players:

- long flights,
- frequent road trips,
- time zone changes.

Research on travel and performance suggests that:

- long east–west and west–east trips disrupt circadian rhythms,
- sleep loss and jet lag degrade reaction time and neuromuscular control,
- fatigue accumulation from travel and late-night games increases injury vulnerability.

Although high-quality, controlled studies specific to NBA injuries are relatively rare, there is growing evidence that:

- teams traveling across multiple time zones may be at a disadvantage,
- players experiencing repeated long-distance trips are more susceptible to fatigue-related issues.

Publicly available data provides:

- arena locations (lat/long),
- schedule order of games.

From this we can compute:

- **travel miles** between games,
- **average leg distance** during trips,
- markers of **road-trip intensity**.

These features are anchored in broader travel–fatigue findings, even if the exact causal pathways in NBA contexts remain under debate.

[Seshadri, D., Thom, M.L., & Harlow, E.R. (2021)](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.630576/full)

[Munoz-Macho, A.A., & Domínguez-Morales, M.J. (2024)](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2024.1383723/full)

---

## 3. Prior Injury as a Dominant Predictor

Across sports, one of the most robust findings is:

> **The strongest single predictor of future injury is previous injury.**

Players with a history of:

- muscle strains,
- ligament injuries,
- chronic tendinopathy,

are more likely to suffer similar or related injuries again. Mechanisms include incomplete healing, altered movement patterns, and lingering structural weaknesses.

In the absence of medical imaging data, public injury logs still allow us to construct:

- binary indicators of whether a player has been injured in the past 1 or 3 years,
- counts of prior injury events,
- career cumulative injury counts.

These are core features in our project, directly motivated by this strong empirical regularity in the literature.

[Sprouse, B., Chandran, A., & Boltz, A.J. (2024)](https://link.springer.com/article/10.1186/s40621-024-00504-6)

---

## 4. Position, Physical Attributes, and Role

Some studies explore **position-specific** or **role-specific** injury risks:

- guards vs. forwards vs. centers in basketball,
- offensive vs. defensive roles in soccer and American football.

Findings suggest that:

- positions exposed to more cutting, accelerations, and contact may face distinct risk profiles;
- taller or heavier players may experience different mechanical loads, particularly on lower extremities.

Public data offers:

- position labels,
- height and weight,
- age and years of experience.

While these cannot fully capture biomechanics, they allow us to test whether:

- certain positions or body types exhibit different baseline risk,
- older players or veterans respond differently to congested schedules.

[Mateus, N., Abade, E., & Coutinho, D. (2024)](https://www.mdpi.com/1424-8220/25/1/139)

[Smith, H. (2025)](https://researcharchive.lincoln.ac.nz/bitstreams/729184ed-fdb5-4b9a-9646-b3d1e4feea50/download)

---

## 5. Modeling Approaches in Injury Prediction

### 5.1 Traditional Statistical Models

Historically, injury studies often relied on:

- logistic regression,
- Cox proportional hazards / survival analysis,
- Poisson or negative binomial models for injury counts.

These methods provide interpretability and explicit handling of time-to-event data but may struggle with complex non-linear interactions between features (e.g., prior injuries × travel × schedule density).


### 5.2 Machine Learning Models

In recent years, researchers have applied:

- decision trees and random forests,
- gradient boosting methods (e.g., XGBoost, LightGBM),
- in some cases, neural networks.

These models:

- handle interactions and non-linearities more flexibly,
- often yield better classification performance (AUC, F1),
- are less transparent without additional interpretation steps.

Given the structured, tabular nature of our data and the importance of interactions (e.g., workload × prior injury), **XGBoost** is a natural baseline choice in this project.

### 5.3 Model Evaluation Practices

Typical metrics used include:

- AUC (Area Under the ROC Curve),
- accuracy,
- precision, recall, and F1-score,
- occasionally calibration measures.

However, many studies emphasize discrimination (AUC) without equally strong focus on **probability calibration** or **cost-aware thresholding**—gaps that this project explicitly addresses.

[Majumdar, A. (2025).](https://eprints.bournemouth.ac.uk/41024/1/MAJUMDAR%2C%20Aritra_Ph.D._2024.pdf)

[Johnson, W.R., Mian, A., & Lloyd, D.G. (2019)](Johnson, W.R., Mian, A., & Lloyd, D.G. (2019))

---

## 6. Calibration and Probability Reliability

Outside sports, there is a large body of work showing that:

- complex models, including gradient-boosted trees, often produce **miscalibrated probabilities**,
- outputs may be overconfident at high scores and underconfident at low scores.

Two widely studied calibration techniques are:

- **Platt scaling (sigmoid calibration)** — fits a logistic regression on model scores,
- **Isotonic regression** — a non-parametric monotonic mapping.

Well-calibrated probabilities are crucial when:

- setting risk thresholds,
- communicating likelihoods to non-technical stakeholders,
- aggregating risk over players, teams, or time.

In the context of injury prediction, poor calibration could lead to:

- unnecessary alarm (overestimating risk),
- dangerous complacency (underestimating risk).

Our project therefore includes calibration as a core component, not an afterthought.

[Musat, C.L., Mereuta, C., & Nechita, A. (2024)](https://www.mdpi.com/2075-4418/14/22/2516)

[Mănescu, D.C. (2025)](https://www.mdpi.com/2306-5729/10/7/116)

---

## 7. Thresholds, Costs, and Decision Theory

Most academic work on injuries reports performance at either a default threshold (e.g., 0.5) or uses metrics like AUC that are threshold-independent. In real-world decision-making, however:

- **thresholds are unavoidable** (e.g., who gets flagged as “high risk”?),
- different errors have different consequences.

The literature on decision theory and cost-sensitive learning emphasizes that:

- false negatives (missing truly high-risk cases) may be much more costly than false positives,
- optimal thresholds depend on the relative cost of each error type and the base rate of the event.

This project draws on these ideas by:

- explicitly scanning thresholds across a range,
- evaluating multiple metrics (recall, F1, balanced accuracy),
- introducing cost-weighted objective functions where false negatives are penalized more heavily than false positives.

[Sheridan, D. (2025)](https://doras.dcu.ie/31268/1/14212510_PhD_Thesis.pdf)

[Sarlis, V. (2024)](https://www.researchgate.net/profile/Vangelis-Sarlis/publication/382048910_Data_Science_For_Sports_Analytics/links/66899da60a25e27fbc2f88f6/Data-Science-For-Sports-Analytics.pdf)

---

## 8. Ethical and Practical Considerations

Ethical discussions in sports analytics highlight risks such as:

- treating players as purely numerical assets,
- using models to justify reduced contracts or playing time,
- reinforcing biases against older or previously injured athletes.

Key themes include:

- the need for transparency about model limitations,
- emphasizing **supportive** rather than **punitive** uses,
- respecting athlete privacy and autonomy.

Our project aligns with these concerns by:

- using only publicly available data,
- framing the model as a **baseline research artifact**, not a prescriptive tool,
- clearly stating uncertainties, limitations, and potential misuses.

---

## 9. Synthesis: What the Literature Implies for This Project

From this body of work, several guiding implications emerge:

1. **Predictive Signal Exists, but is Incomplete**  
   Workload, travel, and prior injuries carry real predictive value, but cannot fully capture the complex biomechanics and contextual factors underlying injuries.

2. **Prior Injury is Central**  
   Any serious model must incorporate robust representations of injury history.

3. **Schedule and Travel Should Not Be Ignored**  
   Even as proxies, they are key external stressors worth quantifying.

4. **Model Calibration Matters**  
   For a risk model to be interpretable and responsibly used, probabilities must be as well-aligned with reality as possible.

5. **Threshold Choice is a Policy Decision**  
   The “best” threshold depends on stakeholder priorities and the relative cost of error types.

6. **Ethics and Communication Are Part of the Design Space**  
   Injury prediction is not purely a technical optimization problem; it requires careful thinking about how outputs are interpreted and applied.

These insights shape both the architecture of our data pipeline and the evaluation strategy for our injury risk models.
