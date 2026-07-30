# EDA Statistical Analysis — Full Deep-Dive

[← Back to README](../README.md)

This document is the evidentiary backbone behind every preprocessing and feature-engineering decision described in the [main README](../README.md). It restructures the 69 numbered insights produced across the 9-phase EDA (`notebooks/tccp-eda.ipynb`) into a single reference: for each insight, the hypothesis being tested, the method used, the exact numbers produced, the interpretation, and — where applicable — what it changed downstream.

Two things distinguish this from a notebook dump. First, it is **honest about findings that didn't stay settled** — several insights were later revised, overridden, or flagged as inconsistent by subsequent checks, and those corrections are documented here rather than silently smoothed over. Second, it closes with the **Phase 9 Layer-1 Data Failure Assessment**, an internal quality gate that the EDA itself ran against its own conclusions — and which returned a **NO-GO verdict** (3 of 7 checks passed). That result is reported in full, because a statistical analysis document that only shows the checks it passed isn't a statistical analysis document.

---

## How to Use This Document

- **Scanning for a specific claim?** Use the summary table below — it maps every insight to its key statistic and what it changed.
- **Verifying rigor?** Each phase section gives the hypothesis, method, and exact numbers so the analysis is reproducible from the original notebook.
- **Want the short version instead?** See the [six decision cards](../README.md#six-decisions-that-mattered) in the README.

---

## Summary Table — All 69 Insights

| # | Phase | Finding | Key Statistic | Decision Impact |
|---|---|---|---|---|
| 1 | 1 | Dataset shape confirmed clean | 594,194 rows × 21 columns | Baseline integrity confirmed |
| 2 | 1 | Dtypes correct; `TotalCharges` already numeric | 0 malformed / whitespace values | No dtype-cleanup step needed |
| 3 | 1 | Zero missing values | 0 / 21 columns affected | No imputation strategy needed |
| 4 | 1 | Zero duplicate rows | 0 duplicates (with or without `id`) | No deduplication step needed |
| 5 | 1 | Target imbalance confirmed | No 77.48% / Yes 22.52% (3.44×) | PR-AUC as primary metric; class_weight & SMOTE both tested |
| 6 | 1 | Categorical schema clean | 16 categorical columns, 0 whitespace/unexpected values | No categorical-cleanup step needed |
| 7 | 2 | `tenure` near-symmetric | skew 0.0631, kurtosis −1.4872 | Safe for `StandardScaler` without transform |
| 8 | 2 | `MonthlyCharges` near-symmetric | skew −0.2895 | Safe for `StandardScaler` without transform |
| 9 | 2 | `TotalCharges` redundant with tenure×Monthly | corr = 0.9921 | Flagged for a drop decision (resolved at Insight 45) |
| 10 | 2 | Zero IQR outliers across all 3 numeric columns | 0.0% outliers each | `StandardScaler` chosen over `RobustScaler` |
| 11 | 2 | Full descriptive percentiles documented | 1%/99% percentiles captured | Reference baseline for later comparisons |
| 12 | 2 | `Contract` distribution | M2M 50.31% · 1yr 18.23% · 2yr 31.46% | — |
| 13 | 2 | `InternetService` distribution | Fiber 45.84% · DSL 30.48% · No 23.68% | — |
| 14 | 2 | `PaymentMethod` distribution | Electronic check 36.25% (largest) | — |
| 15 | 2 | Binary column distributions documented | e.g. `PhoneService` 93.89% Yes | — |
| 16 | 2 | "No internet service" proportion identical across 6 add-ons | 23.6837% on every add-on column | Confirms structural dependency later validated at Insight 33 |
| 17 | 3 | `tenure` strongly separates churn | Yes mean 17.13 vs No 42.23 (Δ −25.11 mo) | Core numeric predictor confirmed |
| 18 | 3 | `MonthlyCharges` separates churn | Yes mean 81.60 vs No 61.29 (Δ +20.30) | Core numeric predictor confirmed |
| 19 | 3 | `TotalCharges` separates churn | Yes mean 1540.98 vs No 2771.50 | Superseded by tenure + `tc_residual` (Insight 45/64) |
| 20 | 3 | All 3 numeric features differ significantly | Mann-Whitney p ≈ 0 for all three | Statistical basis for including all three in modeling |
| 21 | 3 | `Contract` is the top categorical driver | M2M 42.05% vs 2yr 1.00% churn | One-hot encoded — category gaps are uneven, not ordinal |
| 22 | 3 | `InternetService` strong driver | Fiber 41.54% vs No 1.43% | One-hot encoded |
| 23 | 3 | `PaymentMethod` strong driver | Electronic check 48.91% vs auto methods ~7% | One-hot encoded; seeds `is_auto_payment` (Insight 42) |
| 24 | 3 | `SeniorCitizen` moderate driver | Senior 50.03% vs 18.98% | Retained (confirmed independent at Insight 63) |
| 25 | 3 | `gender` is a negligible driver | 22.80% vs 22.23% (Δ 0.57pp) | Dropped in preprocessing |
| 26 | 3 | `Partner` & `Dependents` both meaningful | Partner Δ 19.08pp · Dependents Δ 21.86pp | Retained, binary-encoded |
| 27 | 3 | `PaperlessBilling` meaningful driver | Yes 31.94% vs No 7.46% | Retained, binary-encoded |
| 28 | 3 | Add-on services vary in strength | `OnlineSecurity`/`TechSupport` strong; Streaming weak | Motivates conditional `service_count` (Insight 60) |
| 29 | 3 | `MultipleLines` mild driver | Yes 27.70% vs No 18.23% | Structural −1/0/1 encoding (Insight 34) |
| 30 | 3 | All 16 categorical columns statistically significant | Chi² from 27.5 (`gender`) to 134,818 (`PaymentMethod`) | `gender`'s low chi² reinforces the drop decision |
| 31 | 4 | Numeric intercorrelation moderate-to-high | tenure↔Total 0.7697 · Monthly↔Total 0.6342 | Flags `TotalCharges` redundancy |
| 32 | 4 | Top encoded correlations with churn | Contract 0.4493 · InternetService 0.4188 · tenure 0.4185 | Basis for the original `EXPECTED_IMPORTANT_FEATURES` |
| 33 | 4 | Structural dependency InternetService→add-ons confirmed | 0 / 140,727 violations | Enables safe −1 structural encoding |
| 34 | 4 | Structural dependency PhoneService→MultipleLines confirmed | 0 / 36,301 violations | Enables safe −1 structural encoding |
| 35 | 4 | Contract × InternetService interaction | M2M + Fiber → 55.0% (highest) | Confirms non-additive risk; motivates tree-based models |
| 36 | 4 | tenure_group × Contract interaction (domain grouping) | New + M2M → 51.8% (highest) | Early evidence for tenure segmentation |
| 37 | 4 | MonthlyCharges × InternetService reverses within group | DSL: churners pay *less* on average (48.49 vs 63.28) | Flags confounding — later confirmed at Phase 9, check L2.2 |
| 38 | 4 | 3 natural customer clusters (K-means, elbow-selected) | Risk cluster 47.17% vs safe clusters 3.78% / 10.49% | Validates a multi-feature segmentation view of the data |
| 39 | 5 | `service_count` (unconditional) is non-monotonic | Spread 40.28%, not monotone | Revised to a conditional version (Insight 60) |
| 40 | 5 | `tenure_group` (domain bounds) rated a strong candidate | Spread 42.43% | Superseded by data-driven bounds (Insight 66) |
| 41 | 5 | `monthly_to_total_ratio` strong candidate | corr 0.3315 | Adopted as an engineered feature |
| 42 | 5 | `is_auto_payment` strong candidate | Δ 26.67pp | Adopted as an engineered feature |
| 43 | 5 | `has_any_addon` (unconditional) rated weak | Δ −12.33pp | Revised to a conditional version (Insight 61) |
| 44 | 5 | `addon_to_monthly_ratio` rated "strong" at this stage | corr −0.1088 | **Later excluded** from final preprocessing (see note below) |
| 45 | 5 | `TotalCharges`: DROP decided | redundancy 0.9921; residual corr only 0.0369 | `id`, `gender`, `TotalCharges` dropped in preprocessing |
| 46 | 6 | Churn customer portrait compiled | n = 133,817; median tenure 10 mo | Reference persona for interpretation |
| 47 | 6 | 7 of 15 categorical modes differ, churn vs non-churn | Contract, PaymentMethod, InternetService, etc. | Confirms categorical features carry real signal |
| 48 | 6 | Highest-risk 3-way combination identified | M2M + Fiber + new tenure → 70.8% (n=86,595) | Motivates interaction-aware (tree) modeling |
| 49 | 6 | 3 distinct sub-segments *within* churners (K-means) | "Quick/new," "late/loyal," and "budget" churner profiles | Confirms churn isn't a single monolithic pattern |
| 50 | 6 | Non-churn ("safe") persona compiled | n = 460,377; 2-year contract, DSL | Reference persona |
| 51 | 6 | Value-vs-loyalty quadrant risk gradient | 55.39% (high-pay/low-service) down to 7.20% (low-pay/high-service) | Confirms `service_count` and `MonthlyCharges` interact |
| 52 | 6 | Composite feature ranking → first `EXPECTED_IMPORTANT_FEATURES` | Contract 0.449 … Partner 0.228 | Seeds the XAI Gate's initial hypothesis list |
| 53 | 7 | Full non-churn baseline distribution documented | Percentiles + categorical shares | Reference for anomaly framing |
| 54 | 7 | Re-confirms Mann-Whitney significance | p ≈ 0 for all 3 numeric features | Redundant confirmation of Insight 20 |
| 55 | 7 | 14 "safe zone" combinations identified (<5% churn) | Safest: 2yr + No internet + mid-tenure, 0.2% | Reused later in the Phase 9 L4.2 consistency check |
| 56 | 7 | "Overlap zone" identified — the hardest segment to call | 67,747 customers (11.4%), 47.5% churn | Motivates the soft-voting ensemble (README decision #4) |
| 57 | 7 | Loyalty drivers (tenure > 50 mo) identified | 8 distinguishing features, including add-ons | Suggests upsell targets (business note, outside ML scope) |
| 58 | 7 | Non-monotonic `MonthlyCharges` risk bins | Risk dips mid-range, peaks toward the upper-middle | Confirms a non-linear relationship; motivates tree models |
| 59 | 7 | Composite risk spectrum validates a 3-tier segmentation | Low 0.46% / Medium 5.62% / High 46.07% actual churn | Early hint that the default 0.5 threshold is suboptimal |
| 60 | 8A | `service_count`, computed conditionally, *is* monotonic | Spread 41.40%, monotone decreasing | Adopted as the final `service_count` logic |
| 61 | 8A | `has_any_addon`, computed conditionally, confirmed valid | Spread 16.64% > 12.33% (unconditional) | Adopted as the final `has_any_addon` logic |
| 62 | 8A | PaymentMethod × Contract interaction is "saturating" | M2M+Echeck actual 55.7% vs multiplicative-expected 91.3% | No explicit interaction feature engineered |
| 63 | 8A | `SeniorCitizen` confirmed an independent predictor | Avg. gap 12.27pp (Contract-controlled), 11.52pp (Internet-controlled) | Retained as-is — not a redundant proxy |
| 64 | 8A | `TotalCharges` residual carries non-linear signal | MI 0.0319; decile churn-rate range 29.12% | `tc_residual` engineered (not a plain drop) |
| 65 | 8A | `EXPECTED_IMPORTANT_FEATURES` revised | Final: Contract, tenure, PaymentMethod, InternetService, OnlineSecurity | Adopted directly into the XAI Gate #1 configuration |
| 66 | 8B | Data-driven tenure boundary beats the domain boundary | Spread 54.90% vs 42.43% (+12.47pp) | Adopted: bins `[0, 2, 18, 44, 72]` |
| 67 | 8B | `InternetService` is the top discriminator *inside* the hardest zone | Spread 32.98% within the overlap zone | Reinforces its place in `EXPECTED_IMPORTANT_FEATURES` |
| 68 | 8B | Contract/payment/support features still separate outcomes among similar high-value customers | 4 of 10 features differ (Late Churner vs. Premium Loyal) | Confirms these features add value beyond tenure and spend alone |
| 69 | 8B | 3 engineered features stay stable across `SeniorCitizen` subgroups | `tenure_group`, `is_auto_payment`, `monthly_to_total_ratio` all monotonic/stable in both groups | Confirms the features generalize rather than being demographic artifacts |
| L1.1–V.1 | 9 | **Layer-1 Data Failure Assessment: 3 of 7 checks passed, composite 0.43, verdict NO-GO** | No leakage found (L1.1–L1.3 pass); confounding, paradox, and label-noise flagged (L2.1, L2.2, L4.1, L4.2 fail) | Findings carried forward as caveats, not blockers — see full discussion below |

---

## Phase 1 — Basic Dataset Understanding (Insights 1–6)

**Insight 1 — Shape.** 594,194 rows × 21 columns, 533,362.11 KB in memory. All 21 expected columns present (`id`, demographic fields, 6 add-on service columns, billing fields, `Churn`).

**Insight 2 — Dtypes per column.** All columns typed as expected — `int64`/`float64` for numeric fields, `object` for categorical. Specifically checked: `TotalCharges` is already `float64` with **0 rows containing whitespace or blank strings** (a common gotcha in the original Telco Churn dataset this one is modeled on) — so no string-to-numeric coercion step was required in preprocessing.

**Insight 3 — Missing values.** Zero missing values across all 21 columns. No imputation logic exists anywhere in the pipeline because none was needed.

**Insight 4 — Duplicates.** Zero duplicate rows, whether `id` is included in the comparison or not.

**Insight 5 — Target distribution.** No-churn: 460,377 (77.48%). Churn: 133,817 (22.52%). Imbalance ratio 3.44×, classified "moderate" — informing the choice to test both `class_weight` and SMOTE rather than assuming heavier techniques were required.

**Insight 6 — Unique values per categorical column.** 16 categorical columns (including target) checked for hidden whitespace and out-of-schema values — 0 found in either category. Confirms categories match documentation exactly: e.g. add-on columns and `MultipleLines` carry a third value (`"No internet service"` / `"No phone service"`) beyond `Yes`/`No`, which becomes structurally important starting at Insight 33.

---

## Phase 2 — Univariate Distributions (Insights 7–16)

**Insight 7 — `tenure` distribution.** Mean 36.58, std 25.06, range 1–72. Skewness 0.0631, kurtosis −1.4872 → nearly symmetric, platykurtic (flatter than normal). No transformation needed before scaling.

**Insight 8 — `MonthlyCharges` distribution.** Mean 65.87, std 31.07. Skewness −0.2895 → still within a safe range for `StandardScaler`.

**Insight 9 — `TotalCharges` distribution.** Mean 2494.38, std 2353.92. Skewness 0.9092 (moderately right-skewed). Correlation with `tenure × MonthlyCharges` = **0.9921** — flagged immediately as a likely redundant column; the drop/keep call was deferred to Insight 45, where it's made with full evidence.

**Insight 10 — Outlier detection (IQR method).** All three numeric columns: **0% outliers**. IQR bounds for `tenure` [-63, 137], `MonthlyCharges` [-61.45, 182.15], `TotalCharges` [-4796.58, 9700.03] — all comfortably wider than the observed data range. This is the direct justification for choosing `StandardScaler` over `RobustScaler` in preprocessing: there's no skew from extreme values to protect against.

**Insight 11 — Full descriptive statistics.** 1st/25th/50th/75th/99th percentiles documented for all three numeric columns as a reference baseline (reused for comparison in Phase 7).

**Insight 12 — `Contract` distribution.** Month-to-month 50.31%, Two year 31.46%, One year 18.23%.

**Insight 13 — `InternetService` distribution.** Fiber optic 45.84%, DSL 30.48%, No internet 23.68%.

**Insight 14 — `PaymentMethod` distribution.** Electronic check 36.25% (largest share), Credit card (automatic) 22.50%, Mailed check 20.83%, Bank transfer (automatic) 20.42%.

**Insight 15 — Binary column distributions.** All roughly balanced except `PhoneService` (93.89% Yes) and `SeniorCitizen` (11.41% Yes — this is the actual population base rate, distinct from its churn-conditional rate seen later).

**Insight 16 — Add-on service distributions.** All six add-on columns (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`) show the **identical** "No internet service" share: **23.6837%**, to four decimal places, on every single column. That level of exact agreement is the quantitative confirmation used later (Insight 33) that "No internet service" is a structural constraint tied to a single upstream field, not independent per-column missingness.

---

## Phase 3 — Bivariate Relationships vs. Churn (Insights 17–30)

**Insight 17 — `tenure` by churn.** Churn=Yes: mean 17.13, median 10.00. Churn=No: mean 42.23, median 46.00. Difference: **−25.11 months**.

<p align="center"><img src="../assets/images/eda-insight-17-distribusi-tenure-per-churn.png" alt="tenure distribution by churn status — KDE and boxplot" width="700"></p>

**Insight 18 — `MonthlyCharges` by churn.** Churn=Yes: mean 81.60, median 85.05. Churn=No: mean 61.29, median 65.40. Difference: **+20.30**.

**Insight 19 — `TotalCharges` by churn.** Churn=Yes: mean 1540.98, median 829.55. Churn=No: mean 2771.50, median 1688.75. Difference: **−1230.52** (mostly a tenure artifact, per Insight 45).

**Insight 20 — Mann-Whitney U test (numeric vs. churn).** H0: identical distributions between Churn=Yes/No. All three numeric features reject H0 at p ≈ 0 (`tenure` U=12,710,826,474; `MonthlyCharges` U=41,831,045,655; `TotalCharges` U=20,462,300,785). Non-parametric test chosen deliberately since none of the three distributions is normal.

**Insight 21 — Churn rate by `Contract`.** Month-to-month 42.05%, One year 5.76%, Two year 1.00%. The gap between M2M→1yr (36.29pp) is far larger than 1yr→2yr (4.76pp) — categories are not evenly spaced, which is the direct justification for one-hot encoding `Contract` instead of an ordinal encoding.

**Insight 22 — Churn rate by `InternetService`.** Fiber optic 41.54%, DSL 10.31%, No internet 1.43%.

**Insight 23 — Churn rate by `PaymentMethod`.** Electronic check 48.91%, Mailed check 7.97%, Bank transfer (automatic) 7.71%, Credit card (automatic) 6.93%. The stark gap between the one manual-and-non-recurring method (Electronic check) and the three recurring/automatic-adjacent methods motivates `is_auto_payment` (Insight 42).

**Insight 24 — Churn rate by `SeniorCitizen`.** Senior 50.03%, Non-senior 18.98% — a large gap, but one that needed a follow-up test (Insight 63) to rule out it being purely a proxy for contract or internet choice.

**Insight 25 — Churn rate by `gender`.** Female 22.80%, Male 22.23% — a 0.57pp gap. Combined with the lowest chi² of all categorical columns (Insight 30), this is the basis for dropping `gender` in preprocessing.

**Insight 26 — Churn rate by `Partner`/`Dependents`.** Partner: No 32.46% vs Yes 13.38% (19.08pp gap). Dependents: No 29.14% vs Yes 7.28% (21.86pp gap). Both retained as binary features.

**Insight 27 — Churn rate by `PaperlessBilling`.** Yes 31.94% vs No 7.46% — a 24.48pp gap, among the largest of any binary feature.

**Insight 28 — Churn rate by add-on services.** Security-type add-ons show large gaps (`OnlineSecurity`: No 40.61% vs Yes 8.68%; `TechSupport`: No 40.16% vs Yes 9.65%), while entertainment add-ons are far weaker discriminators (`StreamingTV`: 29.74% vs 28.47%; `StreamingMovies`: 29.93% vs 28.31%). This unevenness is exactly why `service_count` needed a *conditional* re-analysis later (Insight 60) — a simple sum treats all six add-ons as equally informative when they clearly aren't.

**Insight 29 — Churn rate by `MultipleLines`.** Yes 27.70%, No 18.23%, No phone service 16.81% — a milder driver, structurally encoded (−1/0/1) alongside the add-ons at Insight 34.

<p align="center"><img src="../assets/images/eda-plot-gabungan-churn-rate-semua-kolom-kategorikal-insight-21-.png" alt="Churn rate for every categorical column, Insights 21-29 combined" width="800"></p>

**Insight 30 — Chi-square test (all categorical vs. churn).** H0: column independent of churn. **All 16 categorical columns** reject H0 at p < 0.05 — every single one is statistically associated with churn to some degree. But the *effect sizes* vary enormously: `PaymentMethod` (χ²=134,818) and `Contract` (χ²=132,429) lead by a wide margin, while `gender` (χ²=27.5) trails by orders of magnitude — statistically significant due to the large sample size, but practically negligible. This is the quantitative basis for dropping `gender` despite its "significant" p-value: statistical significance at n=594,194 is a very low bar, and effect size is what actually matters for feature selection.

---

## Phase 4 — Multivariate Relationships (Insights 31–38)

**Insight 31 — Numeric correlation matrix.** `tenure`↔`TotalCharges` = 0.7697 (high), `MonthlyCharges`↔`TotalCharges` = 0.6342 (moderate-high), `tenure`↔`MonthlyCharges` = 0.1240 (low). The `tenure`↔`TotalCharges` pair is flagged for follow-up (resolved at Insight 45).

**Insight 32 — Full correlation heatmap (post-encoding, for visualization only).** Top absolute correlations with `Churn`: `Contract` 0.4493, `InternetService` 0.4188, `tenure` 0.4185, `PaperlessBilling` 0.2851, `MonthlyCharges` 0.2730, `Dependents` 0.2404, `SeniorCitizen` 0.2364, `Partner` 0.2282, `StreamingTV` 0.2262, `StreamingMovies` 0.2243. This encoding was strictly for visualization — the actual modeling pipeline encodes independently and later, with no data leakage between this exploratory step and the training pipeline.

**Insight 33 — Structural dependency: `InternetService` → add-on columns.** Among the 140,727 rows with `InternetService="No"`, **every single add-on column** across all six checks correctly reads `"No internet service"` — **0 violations**. This is what makes the custom −1 structural encoder (used in preprocessing) safe: the constraint is exact, not approximate.

**Insight 34 — Structural dependency: `PhoneService` → `MultipleLines`.** Among 36,301 rows with `PhoneService="No"`, `MultipleLines` correctly reads `"No phone service"` in all cases — **0 violations**.

**Insight 35 — Interaction: `Contract` × `InternetService` vs. churn.** Highest combination: Month-to-month + Fiber optic → **55.0%** churn. The interaction is not additive (Contract alone: 42.05% for M2M; InternetService alone: 41.54% for Fiber — the pair pushes past both individual rates), which is direct evidence that a model needs to learn interactions, not just main effects — one reason tree-based models were prioritized over logistic regression as Tier 1 candidates.

**Insight 36 — Interaction: `tenure_group` × `Contract` vs. churn** (using the *domain*-boundary grouping at this stage — New 1–12mo / Mid 13–36mo / Loyal 37–72mo). Highest combination: New + Month-to-month → **51.8%** churn.

**Insight 37 — Interaction: `MonthlyCharges` × `InternetService` vs. churn.** Within the DSL group, churners actually pay *less* on average than non-churners (mean 48.49 vs. 63.28) — the opposite of the overall population trend where churners pay more. Same reversal appears within Fiber optic (88.13 vs. 94.45). This is an early warning sign of the confounding later formally detected by the Phase 9 Simpson's-paradox check (L2.2) — a reminder that population-level correlations don't always hold within subgroups, and tree-based models (which split on subgroups naturally) are more robust to this than a single global linear coefficient.

**Insight 38 — K-means clustering exploration (k=3, chosen via the elbow method on inertia across k=2..8).** Using `tenure`, `MonthlyCharges`, `TotalCharges`: Cluster 0 (n=190,548) is loyal and high-spend (2yr, Fiber, credit-card-auto) at 10.49% churn; Cluster 1 (n=176,462) is loyal and low-spend (2yr, no internet, mailed check) at 3.78% churn; Cluster 2 (n=227,184) is new and high-spend (M2M, Fiber, electronic check) at **47.17%** churn — the highest-risk natural segment in the data, discovered without using `Churn` as an input to the clustering at all.

---

## Phase 5 — Feature Engineering Candidates (Insights 39–45)

**Insight 39 — Candidate feature: `service_count` (unconditional).** Counting all six add-ons regardless of internet status produces a **non-monotonic** churn curve (0 add-ons → 14.42%, 1 → 42.27%, …, 6 → 1.99%) because the "0 add-ons" bucket mixes two very different populations: customers with no internet (naturally near-zero churn) and internet customers who simply declined every add-on (high churn). Spread 40.28%. This defect motivated the conditional recomputation at Insight 60.

**Insight 40 — Candidate feature: `tenure_group` (domain boundaries).** Using `[0, 12, 36, 72]`: New 49.39%, Mid 25.15%, Loyal 6.96%. Spread **42.43%**, rated a strong candidate — later beaten by a data-driven boundary search (Insight 66).

**Insight 41 — Candidate feature: `monthly_to_total_ratio`.** Churn mean 0.2528 vs. no-churn mean 0.0730. Correlation with churn: **0.3315** — stronger than raw `MonthlyCharges` (0.2730). Adopted directly.

**Insight 42 — Candidate feature: `is_auto_payment`.** Non-automatic payment methods: 33.97% churn. Automatic methods: 7.30% churn. Gap: **26.67pp**. Adopted directly.

**Insight 43 — Candidate feature: `has_any_addon` (unconditional).** Has-addon 26.75% vs. no-addon 14.42% (Δ −12.33pp) — rated "small difference, reconsider," for the same population-mixing reason as Insight 39. Revisited conditionally at Insight 61.

**Insight 44 — Candidate feature: `addon_to_monthly_ratio`.** Correlation with churn: **−0.1088**. At this stage of the EDA the notebook rates this a "strong candidate." **This verdict did not survive into the final preprocessing pipeline** — the preprocessing decision record classifies the same −0.1088 correlation as "too weak" and the feature was never implemented. This is flagged here deliberately: EDA insights are hypotheses generated at a point in time, and the project's own downstream decision documents are what got the final say, not the first verdict. It is reported honestly rather than quietly reconciled.

**Insight 45 — Final decision: drop or keep `TotalCharges`?** Correlation of `TotalCharges` with churn: −0.2184. Correlation of `tenure` with churn: −0.4185 (nearly double). Correlation of `TotalCharges` with `tenure × MonthlyCharges`: **0.9921** (exceeds the 0.95 redundancy threshold). Correlation of the *residual* (`TotalCharges − tenure×MonthlyCharges`) with churn: only 0.0369 — not informative under a purely linear lens. **Decision: DROP `TotalCharges`.** (This linear-only reading of the residual was itself revisited with non-linear methods at Insight 64, leading to `tc_residual` being engineered as a *replacement* feature rather than the signal being discarded entirely.)

---

## Phase 6 — Behavioral Profiling: Churn (Insights 46–52)

**Insight 46 — Churn customer portrait.** n=133,817. Typical profile: short tenure (median 10 months), high monthly charges (mean $81.60), Fiber optic internet, month-to-month contract, electronic check payment, paperless billing, no security/backup/tech-support add-ons, but often has streaming add-ons.

**Insight 47 — Side-by-side comparison, churn vs. non-churn.** Of 15 categorical columns compared by mode, **7 differ**: `Partner`, `MultipleLines`, `InternetService`, `OnlineBackup`, `DeviceProtection`, `Contract`, `PaymentMethod`. The other 8 share the same mode in both groups (meaning they don't distinguish the *typical* member of each group, even if they still carry statistical signal per Insight 30).

**Insight 48 — Highest-risk 3-way combination** (`Contract` × `InternetService` × `tenure_group`, filtered to combinations with n≥30). Top result: Month-to-month + Fiber optic + New tenure → **70.8% churn** (n=86,595) — the single largest well-populated high-risk segment in the dataset.

**Insight 49 — Segmentation *within* churners** (K-means, k=3, on churned customers only). Segment 0 (n=89,067): quick churners, tenure mean 9.63mo, moderate-high spend. Segment 1 (n=26,697): "late churners" — tenure mean 47.1mo, the highest spend (mean $97.59/mo) — customers who stayed a long time and still left. Segment 2 (n=18,053): budget quick churners, DSL, low spend. Confirms churn is not one homogeneous pattern.

**Insight 50 — Non-churn ("safe zone") portrait.** n=460,377. Typical profile: two-year contract, DSL internet, credit-card-automatic or mailed-check payment, higher add-on adoption than churners.

**Insight 51 — Value-vs-loyalty quadrant analysis** (split at median `MonthlyCharges`=$74.10 and median `service_count`=2). High-pay/low-service: **55.39%** churn (riskiest quadrant, n=62,073). High-pay/high-service: 28.43% (n=234,987). Low-pay/low-service: 12.38% (n=217,143). Low-pay/high-service: **7.20%** churn (safest, n=79,991) — confirming that spend and add-on adoption interact rather than acting independently.

**Insight 52 — Early warning signal ranking**, a composite score built from Phase 3–5 evidence. Top 10: `Contract` (0.449), `InternetService` (0.419), `tenure` (0.419), `PaymentMethod` (0.400), `OnlineSecurity` (0.380), `TechSupport` (0.370), `PaperlessBilling` (0.285), `MonthlyCharges` (0.273), `SeniorCitizen` (0.236), `Partner` (0.228). This ranking produced the **first version** of `EXPECTED_IMPORTANT_FEATURES` — `['Contract', 'InternetService', 'tenure', 'PaymentMethod', 'OnlineSecurity']` — later re-derived independently and confirmed at Insight 65.

---

## Phase 7 — Behavioral Profiling: Non-Churn (Insights 53–59)

**Insight 53 — Full non-churn baseline distribution.** Complete percentile and categorical-share tables for the 460,377 non-churn customers, serving as the reference baseline against which churner anomalies are framed throughout the rest of the EDA.

**Insight 54 — Statistical comparison, churn vs. non-churn.** Re-confirms the Insight 20 Mann-Whitney results (p ≈ 0 for all three numeric features) using the dedicated non-churn baseline.

**Insight 55 — Definition of the "safe zone"** (churn rate < 5%, n ≥ 20 per combination). 14 such combinations found. Safest: Two-year contract + No internet + Mid tenure → **0.2% churn** (n=11,693). This exact combination list is reused as ground truth in the Phase 9 label-consistency check (L4.2).

**Insight 56 — The "overlap zone"** — customers with tenure 3–66 months, `MonthlyCharges` $74.30–$89.20, and a month-to-month contract. Size: **67,747 customers (11.4% of the dataset)**. Actual churn rate inside this zone: **47.5%** — close to a coin flip. This is the single most important number behind the decision to use a soft-voting ensemble (README decision #4): a meaningful slice of the customer base sits in a genuinely ambiguous zone where a single model's probability calibration matters more than its raw discriminative power.

**Insight 57 — Loyalty drivers** (tenure > 50 months vs. the rest of non-churners, n=206,278 vs. 254,099). Eight features distinguish the very-loyal group by mode: `Contract`, `PaymentMethod`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` — a business-facing finding (potential upsell targets) noted for completeness, outside the scope of the modeling pipeline itself.

**Insight 58 — Threshold analysis** (10 equal-width bins per numeric column). `tenure`: risk starts immediately in the lowest bin (51.75% churn in the 0.93–8.1 month range) and falls off from there. `MonthlyCharges`: **non-monotonic** — churn rate dips to a low of 5.30% in the $58.45–$68.50 band, then climbs back up to 42.66% around $88.60–$98.65, before falling again at the very top. This U-then-down shape is further evidence that a purely linear model would struggle with `MonthlyCharges`, reinforcing the case for tree-based learners.

**Insight 59 — Churn risk spectrum** (a composite score: 0.35×tenure + 0.25×MonthlyCharges + 0.25×Contract + 0.15×InternetService, all min-max normalized). Validated against actual churn rate: Low risk (score < 0.35, 28.5% of customers) → 0.46% actual churn. Medium (0.35–0.60, 26.1%) → 5.62%. High (≥0.60, 45.4%) → **46.07%**. This validates the composite scoring logic directionally, and its own write-up flags that a default 0.5 probability threshold looks poorly calibrated for this problem — an early, informal version of the threshold-calibration work later formalized rigorously in Notebook 07 (which settled on 0.6238 via F1-optimal search with a recall floor, a different and more principled number than this early heuristic guess).

---

## Phase 8A — Additional Analysis: Critical Gaps (Insights 60–65)

**Insight 60 — `service_count`, computed conditionally** (only counting add-ons among customers who actually have internet; the 140,727 no-internet customers are treated as a separate baseline at a fixed 1.43% churn rather than folded into the "0 add-ons" bucket). Result: 0 add-ons → 43.39%, 1 → 42.27%, 2 → 39.03%, 3 → 30.76%, 4 → 18.55%, 5 → 6.73%, 6 → **1.99%** — now **monotonically decreasing**, exactly as domain intuition would predict. Spread 41.40% (vs. 40.28% unconditional). **This conditional version is what shipped in preprocessing.**

**Insight 61 — `has_any_addon`, computed conditionally** (same internet-only restriction). No-addon: 43.39% churn. Has-addon: 26.75% churn. Spread **16.64%** (vs. 12.33% unconditional, and above the 10-point threshold used to validate the feature). **This conditional version is what shipped in preprocessing.**

**Insight 62 — Interaction: `PaymentMethod` × `Contract` vs. churn.** For Month-to-month + Electronic check specifically: actual combined churn rate 55.70%, vs. a multiplicative-independence expectation of 91.32% (computed from each factor's individual rate). The actual rate falls well short of the naive multiplicative prediction — classified as a **saturating** interaction (approaching an upper ceiling rather than compounding freely). Conclusion: no explicit interaction feature needed, since each main effect already carries most of the signal and a tree-based model can recover the rest.

**Insight 63 — Is `SeniorCitizen` just a proxy for `Contract`/`InternetService`?** Controlling for `Contract`: average churn-rate gap between senior and non-senior remains **12.27pp**. Controlling for `InternetService`: average gap **11.52pp**. Both gaps persist at similar magnitude to the raw 31pp difference, meaning `SeniorCitizen` isn't simply explained away by seniors' contract or internet preferences. **Verdict: independent predictor, retained.**

**Insight 64 — Does the `TotalCharges` residual carry a non-linear signal?** Pearson correlation of residual vs. churn: 0.0369 (matches Insight 45's linear reading). But mutual information (which captures non-linear relationships): residual MI = **0.0319**, vs. raw `TotalCharges` MI = 0.1373 and `tenure` MI (benchmark) = 0.1080. Churn rate across residual deciles ranges from 10.29% to 39.41% — a **29.12-percentage-point range**, showing a non-monotonic (inverted-V-like) pattern invisible to a simple linear correlation. **Verdict: reconsider the pure "drop" framing from Insight 45** — the residual does carry usable signal, just not a linear one. This is exactly why `tc_residual` was engineered as a standalone feature rather than the billing-anomaly information being discarded along with `TotalCharges`.

<p align="center"><img src="../assets/images/eda-insight-64-residual-totalcharges-konfirmasi-non-linear.png" alt="TotalCharges residual vs churn — non-linear pattern across deciles" width="800"></p>

**Insight 65 — Revising `EXPECTED_IMPORTANT_FEATURES`.** A composite ranking (averaging each feature's rank by absolute Pearson correlation and by chi²) produces, in order: `Contract` (composite rank 1.5), `tenure` (2.0), `PaymentMethod` (2.5), `InternetService` (3.0), `OnlineSecurity` (4.0). Compared against the placeholder list from Insight 32 (`Contract, tenure, MonthlyCharges, TotalCharges, InternetService`), this drops `MonthlyCharges` and `TotalCharges` (the latter already gone per Insight 45) and adds `PaymentMethod` and `OnlineSecurity`. **The revised list — `['Contract', 'tenure', 'PaymentMethod', 'InternetService', 'OnlineSecurity']` — is the exact list used as `EXPECTED_IMPORTANT_FEATURES` in XAI Gate #1.**

---

## Phase 8B — Additional Analysis: Important Gaps (Insights 66–69)

**Insight 66 — Optimizing the `tenure_group` boundary.** A shallow decision tree (depth 1–2) fit on `tenure` alone to predict churn finds its best single split at **17.5 months**, and its best two-level split set at **[2, 18, 44]**. Comparing the resulting 4-group boundary `[0, 2, 18, 44, 72]` against the original domain-intuition boundary `[0, 12, 36, 72]`: data-driven spread **54.90%** (G1 0–2mo: 60.57% churn, G2 2–18mo: 41.33%, G3 18–44mo: 19.69%, G4 44–72mo: 5.67%) vs. domain spread 42.43% — an improvement of **+12.47 percentage points**. **The data-driven boundary is what shipped in preprocessing.**

<p align="center"><img src="../assets/images/eda-optimasi-boundary-tenure-group.png" alt="tenure_group boundary optimization — domain vs data-driven bins" width="800"></p>

**Insight 67 — Which features best discriminate *inside* the overlap zone** (the same 67,747-customer ambiguous segment from Insight 56)? Ranked by churn-rate spread within the zone: `InternetService` **32.98%** (DSL 15.91% vs. Fiber 48.89%), `PaymentMethod` 26.61%, `OnlineSecurity` 19.95%, `Dependents` 17.93%, `TechSupport` 17.39%, `PaperlessBilling` 16.07%, `OnlineBackup` 13.85%, `SeniorCitizen` 13.47%, `Partner` 11.98%, `DeviceProtection` 11.56%. `tenure` itself also still separates outcomes meaningfully even within this narrow tenure band (mean 13.99 for churners vs. 22.56 for non-churners inside the zone, p≈0). `InternetService` topping this list, even in the model's hardest segment, reinforces its inclusion in `EXPECTED_IMPORTANT_FEATURES`.

**Insight 68 — "Late churners" vs. "premium loyal" customers.** Late churners (churned, tenure ≥ 36 months, n=20,849): mean tenure 52.33, mean `MonthlyCharges` $94.69. Premium loyal (never churned, tenure ≥ 36 months, `MonthlyCharges` ≥ $70, n=148,089): mean tenure 61.85, mean `MonthlyCharges` $94.86 — **nearly identical spend and similar tenure**. Yet 4 of 10 categorical features still differ by mode: `Contract` (M2M 66% vs. Two-year 55%), `PaymentMethod` (Electronic check 67% vs. Credit-card-auto 38%), `OnlineSecurity` (No 76% vs. Yes 59%), `TechSupport` (No 71% vs. Yes 62%). Even among customers who look nearly identical on tenure and spend, contract terms and support-service adoption still separate who stays from who eventually leaves.

**Insight 69 — Stability of engineered features across `SeniorCitizen` subgroups.** Does `tenure_group`'s risk pattern hold for both senior and non-senior customers? Non-senior: New 44.7% → Mid 20.6% → Loyal 5.4% (monotonic). Senior: New 77.1% → Mid 55.3% → Loyal 23.0% (also monotonic — shifted higher overall, but the same shape). `is_auto_payment`'s direction (non-auto > auto churn) holds in both groups. `monthly_to_total_ratio`'s direction (churners > non-churners) holds in both groups. **All three engineered features are confirmed stable** — their predictive patterns are not artifacts of one demographic slice.

---

## Phase 9 — Layer-1 Data Failure Assessment

This phase is different from the previous eight: instead of generating findings, it runs a fixed battery of 7 automated checks *against* the conclusions already reached, specifically hunting for leakage, spurious correlation, and label noise. It produces a composite score and a binary Go/No-Go recommendation. The result deserves to be reported in full, not summarized favorably.

| Check | What it tests | Result | Status |
|---|---|---|---|
| **L1.1** Correlation threshold | Any feature with \|r vs. target\| > 0.6? | 0 of 19 features flagged | ✅ PASS |
| **L1.2** Feature availability | Is every feature available at inference time? | 0 unavailable features | ✅ PASS |
| **L1.3** Target-encoding leakage | Any feature effectively a restatement of the target? | Max categorical spread 0.42 (threshold ~1.0); max numeric \|r\| 0.42 (threshold 0.95) | ✅ PASS |
| **L2.1** Stratified correlation | Does a feature's correlation with churn hold steady across `Contract`/`InternetService` subgroups (flag if it shifts > 0.3)? | 2 pairs flagged (`tenure` within One-year and Two-year contracts) | ❌ FAIL |
| **L2.2** Simpson's paradox | Does any feature's correlation *reverse sign* within a subgroup? | 3 reversal cases found (`tenure`×Contract in 2 subgroups; `MonthlyCharges`×InternetService in 2 subgroups) | ❌ FAIL |
| **L4.1** Near-duplicate labels | Among customers with identical key features, how much do labels disagree (sampled n=50,000)? | Estimated label noise **15.59%** (threshold: <5%) | ❌ FAIL |
| **L4.2** Label consistency | Do the safe/risk zones from Insights 55/48 hold up as expected? | 2 of 2 safe zones consistent; 1 of 1 checked risk zone under-shot its expected rate | ❌ FAIL |

**Composite score: 0.43. Verdict: FAIL. Recommendation: NO-GO.**

### What this actually means

The three checks that matter most for a modeling pipeline's validity — **is there leakage** — all passed cleanly (L1.1–L1.3). No feature is a disguised copy of the target, no feature is unavailable at inference time, and no correlation is implausibly strong. That is the load-bearing result, and it held.

The four failing checks are a different category of problem — **confounding and label noise**, not leakage — and the notebook's own commentary is worth quoting rather than paraphrasing:

- On the Simpson's-paradox reversals (L2.2): *"paradox tidak selalu masalah — bisa valid secara domain"* ("a paradox isn't always a problem — it can be domain-valid"). A model that splits on `Contract` before considering `tenure` (as any tree-based model does) will naturally learn the correct subgroup-specific relationship rather than being misled by a single global coefficient — which is one more reason logistic regression's weaker individual performance in this project (README decision #1's baseline comparison) is unsurprising, and why the tree-based candidates were prioritized.
- On the near-duplicate label noise (L4.1): the notebook explicitly defers deeper investigation, noting *"Confident Learning tersedia setelah baseline model selesai"* ("Confident Learning [a systematic mislabeling-detection technique] becomes available once a baseline model exists") — i.e., this check flags a *symptom* worth investigating with model-based tools later, not a conclusion to act on with EDA alone. For a Kaggle Playground Series dataset — synthetically generated from a real dataset via a generative model — some level of injected stochasticity between near-identical profiles is also an expected characteristic of the data-generating process, not necessarily evidence of a pipeline bug.
- On the L4.2 zone inconsistency: the actual finding is narrower than it sounds — one previously-identified "highest risk" combination (Month-to-month + Fiber optic, 55.01% churn) simply didn't clear the specific 60% bar this particular check used to define "risk zone," despite still being (correctly) the highest-risk combination found anywhere in Insight 48. That's a threshold-calibration artifact of the check itself as much as a finding about the data.

**None of these four findings blocked the project from proceeding to preprocessing and modeling** — the NO-GO verdict is Phase 9's own internal recommendation at that checkpoint in isolation, not a project-level stop condition, and two of the seven checks (`L3.1` PSI distribution-shift, further `L4.x` Confident Learning passes) are explicitly deferred by design to the preprocessing and post-baseline stages respectively, where they have more information to work with. What the Phase 9 result *did* concretely inform: the preference for tree-based models (robust to the subgroup confounding found here) over a bare linear model, and a general caution against over-trusting any single global correlation coefficient without checking it holds within key subgroups — exactly the discipline applied throughout Phases 4 and 8.

---

## From 69 Insights to a Preprocessing Pipeline

Tracing the direct line from this EDA to `notebooks/tccp-preprocessing-v2.ipynb`:

- **Dropped:** `id` (Insight 1, no predictive meaning), `gender` (Insights 25 & 30, negligible effect size despite technical significance), `TotalCharges` (Insight 45, redundant; Insight 64 revised this into keeping a *residual* feature instead of discarding the information entirely).
- **Engineered and kept:** `tc_residual` (Insights 45→64), `monthly_to_total_ratio` (Insight 41), `is_auto_payment` (Insight 42), `tenure_group` with data-driven boundaries (Insights 40→66), `service_count` computed conditionally (Insights 39→60), `has_any_addon` computed conditionally (Insights 43→61).
- **Considered and explicitly not implemented:** `addon_to_monthly_ratio` (Insight 44 — an example of an EDA verdict that didn't survive to the final decision), an explicit `PaymentMethod`×`Contract` interaction feature (Insight 62 — judged saturating, redundant with the main effects).
- **Encoded structurally, not as ordinary categoricals:** the six add-on columns and `MultipleLines`, using a −1/0/1 scheme validated safe by zero structural-dependency violations (Insights 33, 34).
- **One-hot encoded (not ordinal):** `Contract`, `InternetService`, `PaymentMethod`, and `tenure_group` — because in every case the gaps between categories were shown to be uneven (Insight 21 and throughout Phase 3).
- **Retained despite looking redundant on the surface:** `SeniorCitizen` (Insight 63 confirmed it's not just a `Contract`/`InternetService` proxy).
- **Model-family implications:** the repeated discovery of non-additive interactions (Insights 35, 37, 62), non-monotonic relationships (Insight 58), and within-subgroup correlation reversals (Phase 9, L2.2) collectively motivated prioritizing tree-based models (XGBoost, LightGBM) as Tier 1 candidates over logistic regression, which is exactly the tiering later reflected in `notebooks/tccp-modeling-baseline-v2.ipynb`.

---

[← Back to README](../README.md) · [Interactive Walkthrough](../web/en/) · [Notebooks](../notebooks/)
