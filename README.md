<div align="center">

# Telco Customer Churn Prediction

**An end-to-end ML pipeline that doesn't just optimize a metric — it validates whether the model is right for the right reasons.**

![Python](https://img.shields.io/badge/python-3.11-blue)
![scikit--learn](https://img.shields.io/badge/scikit--learn-pipeline-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-tuned-brightgreen)
![LightGBM](https://img.shields.io/badge/LightGBM-tuned-brightgreen)
![Optuna](https://img.shields.io/badge/Optuna-hyperparameter%20tuning-purple)
![SHAP](https://img.shields.io/badge/SHAP-XAI%20gate-red)
![Status](https://img.shields.io/badge/status-model%20selection%20complete-success)

[🇮🇩 Baca dalam Bahasa Indonesia](README.id.md) · [Statistical Deep-Dive](docs/eda-statistical-analysis.md) · [Interactive Walkthrough](web/en/) · [Notebooks](notebooks/)

</div>

---

## The One-Line Version

Out of every 100 customers who are actually about to cancel their subscription, this system correctly flags **78 of them** before they leave — by combining 594K customer records, 69 statistically-verified EDA findings, and a two-stage explainability gate that rejects models for *reasoning badly*, not just for scoring poorly.

## Why This Project Exists

Telecom subscription businesses lose recurring revenue every time a customer churns, and it is almost always cheaper to retain an existing customer than to acquire a new one. The practical goal of a churn model is not "high accuracy" — a model that always predicts "no churn" already gets 77.5% accuracy on this dataset and is completely useless. The real goal is: **rank customers by churn risk well enough that a retention team can act on a manageable shortlist, with confidence that the model's reasoning holds up to scrutiny.**

This project builds that system end-to-end — from raw data to a deployment-ready model artifact — using the [Kaggle Playground Series S6E3](https://www.kaggle.com/competitions/playground-series-s6e3) dataset (594,194 rows, synthetically generated from the classic Telco Customer Churn dataset).

## Pipeline at a Glance

```mermaid
flowchart LR
    A["01 · EDA<br/>9 phases, 69 insights"] --> B["02 · Preprocessing<br/>20 → 29 features"]
    B --> C["03 · Baseline Training<br/>10 model combinations"]
    C --> D["04 · XAI Gate #1<br/>reasoning check, pre-tuning"]
    D --> E["05 · Hyperparameter Tuning<br/>Optuna, 100 trials/model"]
    E --> F["06 · XAI Gate #2<br/>reasoning check, post-tuning"]
    F --> G["07 · Final Evaluation<br/>Voting Ensemble selected"]

    style D fill:#fff3cd,stroke:#e6a817
    style F fill:#fff3cd,stroke:#e6a817
    style G fill:#d4edda,stroke:#2e8b57
```

The two amber stages are the part most churn-prediction portfolios skip: an **XAI Quality Gate** that runs *before* hyperparameter tuning (not only after), specifically to catch models that hit good metrics by leaning on the wrong signals. A model has to pass this gate twice — once on the raw baseline, once again after tuning — before it's eligible for final selection.

## At a Glance

| | |
|---|---|
| Dataset | 594,194 rows · 21 raw columns · 0 missing values |
| Class imbalance | 3.44× (77.5% no-churn vs. 22.5% churn) |
| Engineered features | 29 (from 20 usable input columns) |
| Models evaluated at baseline | 10 combinations (4 algorithms × 2 balancing strategies + ensemble) |
| Models tuned with Optuna | 6 individual candidates × 100 trials + ensemble weight search (30 trials) |
| **Final model** | **Voting Ensemble** (LightGBM + XGBoost×2, weighted 5:3:1) |
| **Validation PR-AUC** | **0.7525** |
| **Validation Recall (churn)** | **78.2%** |
| **Validation Precision (churn)** | **63.8%** |

## Six Decisions That Mattered

These are the choices that actually shaped the outcome — not an exhaustive list of every parameter, but the ones where a different call would have produced a meaningfully different model. Click to expand each.

<details>
<summary><strong>1. PR-AUC as the primary metric, not accuracy</strong></summary>

<br>

**The problem:** with 77.5% of customers not churning, a model that predicts "no churn" for everyone scores 77.5% accuracy while learning nothing.

**The decision:** every model in this project is selected, tuned, and ranked on **PR-AUC** (average precision), which is far more sensitive to performance on the minority (churn) class than accuracy or even ROC-AUC. Accuracy is not computed at all in the evaluation notebooks — it's actively misleading for this dataset.

**Evidence:** target distribution is 460,377 no-churn vs. 133,817 churn (3.44× imbalance), confirmed with 0 missing values across all 21 columns.
</details>

<details>
<summary><strong>2. Two balancing strategies tested in parallel, not assumed</strong></summary>

<br>

**The problem:** for imbalanced data, both class-weighting and oversampling (SMOTE) are standard tools, but which one actually helps depends on the dataset — assuming one without testing both is a common shortcut.

**The decision:** every algorithm (XGBoost, LightGBM, Random Forest, Logistic Regression) was trained twice — once with `class_weight`, once with SMOTE applied only to the training fold — and compared head-to-head at baseline. SMOTE was never applied to validation or test data, in any experiment, at any stage.

**Result:** `class_weight` variants won for every tree-based model; SMOTE only marginally helped the already-weakest model (Random Forest), which was eliminated anyway (see decision below). Random Forest was dropped entirely at the baseline stage — both its variants scored recall below the 0.75 minimum business threshold (0.5848 and 0.7133).
</details>

<details>
<summary><strong>3. An XAI Quality Gate runs before tuning — not only after</strong></summary>

<br>

**The problem:** hyperparameter tuning is expensive (100 Optuna trials × 3-fold CV per model, tens of minutes to hours each). Spending that budget on a model that's already learning from the wrong signals is wasted compute — and worse, tuning can make a badly-reasoning model score *better* without becoming more trustworthy.

**The decision:** before any tuning, every baseline candidate is run through **XAI Gate #1** — four checks (D1 Relevance, D2 Directionality, D3 Magnitude, D4 Consistency) that examine SHAP values, permutation importance, and built-in feature importance to verify the model relies on plausible signals, in plausible directions, without over- or under-concentrating on any single feature. A three-path decision system then allocates tuning budget: pass all four checks → 100 trials; pass only the mandatory two (D1+D2) → 30 trials; fail either mandatory check → eliminated before tuning even starts.

**Result:** all 6 remaining candidates passed every check and were routed to the full 100-trial budget. The same gate (Gate #2) runs again *after* tuning, including a composite SHAP analysis for the Voting Ensemble — confirming tuning didn't erode reasoning quality along the way.
</details>

<details>
<summary><strong>4. The Voting Ensemble narrowly beat a single tuned model</strong></summary>

<br>

**The problem:** ensembles add complexity and inference cost. That's only worth it if the gain is real, not noise.

**The decision:** after tuning, the top-3 individual models (LightGBM class_weight, XGBoost class_weight, XGBoost SMOTE) were combined into a soft-voting ensemble, with voting *weights themselves* optimized via a 30-trial Optuna search (rather than defaulting to equal weights).

**Result:** the search converged on weights **5:3:1**, lifting PR-AUC from 0.7522 (best single tuned model) to **0.7525** — a real but modest gain. This margin is honestly reported, not oversold: the ensemble wins, but the standalone LightGBM model would be a defensible choice too if inference simplicity mattered more than the last 0.03 points of PR-AUC.
</details>

<details>
<summary><strong>5. Prediction threshold calibrated to F1-optimal, not the default 0.5</strong></summary>

<br>

**The problem:** the default 0.5 cutoff on predicted probability is an arbitrary convention with no connection to this business problem's cost structure.

**The decision:** the final threshold is chosen by scanning the full precision-recall curve for the point that maximizes F1, with a safety floor: if F1-optimal recall would fall below 0.60, the threshold is relaxed until recall clears that floor instead (missed churners are treated as costlier than false alarms).

**Result:** threshold = **0.6238**, yielding recall = 0.782 and precision = 0.638 — meaning on the 89,129-customer validation set (20,072 actual churners), the model correctly flags 15,696 of them, at the cost of 8,916 customers incorrectly flagged as at-risk.
</details>

<details>
<summary><strong>6. Data-driven tenure segments beat "obvious" calendar boundaries</strong></summary>

<br>

**The problem:** the intuitive way to bucket customer tenure is by calendar logic — 0–12 months, 1–3 years, 3+ years. It's tidy, but tidy isn't the same as informative.

**The decision:** tenure boundaries were optimized directly against churn-rate separation rather than assumed. The domain-boundary version `[0, 12, 36, 72]` (3 groups) was tested against a data-driven version `[0, 2, 18, 44, 72]` (4 groups) by comparing how much churn rate actually spreads across groups.

**Result:** the data-driven boundary separates churn rate by **54.90%** across groups vs. **42.43%** for the calendar version — a **+12.47 percentage point** improvement. The resulting groups tell a sharper story too: G1 (0–2 months) churns at 60.6%, G2 (2–18 months) at 41.3%, G3 (18–44 months) at 19.7%, and G4 (44–72 months) at just 5.7% — a much steeper, more actionable risk gradient than calendar buckets would show.
</details>

## What the Model Actually Learned

The XAI gates aren't just a pass/fail filter — they produce a concrete answer to "what is this model paying attention to?" Aggregated (weighted) SHAP importance across the final ensemble's three components:

<p align="center">
  <img src="assets/images/gate1-shap-comparison-all-models.png" alt="SHAP feature importance comparison across all 6 tuning candidates" width="850">
</p>

Across every candidate — tree-based or linear, class-weighted or SMOTE-balanced — the same five signals dominate: **contract type**, **payment method**, **internet service type**, **tenure**, and **monthly charges**. That consistency across very different model architectures is itself evidence the model has found a real pattern, not an artifact of one algorithm's quirks. Direction checks confirm the signals point the expected way, too: longer tenure lowers churn risk, higher monthly charges raise it, and large positive billing residuals (a proxy for billing anomalies) raise it — all statistically confirmed in the EDA and re-verified via SHAP correlation after training.

## Results

**Baseline → Tuned** (validation set, PR-AUC):

| Model | Baseline | Tuned | Δ | Optuna time |
|---|---:|---:|---:|---:|
| LightGBM (class_weight) | 0.7514 | 0.7522 | +0.0008 | 60.4 min |
| XGBoost (class_weight) | 0.7512 | 0.7521 | +0.0009 | 61.9 min |
| XGBoost (SMOTE) | 0.7479 | 0.7485 | +0.0006 | 135.7 min |
| LightGBM (SMOTE) | 0.7464 | 0.7477 | +0.0013 | 125.3 min |
| Logistic Regression (class_weight) | 0.7410 | 0.7410 | −0.0000 | 21.0 min |
| Logistic Regression (SMOTE) | 0.7407 | 0.7406 | −0.0001 | 112.4 min |
| **Voting Ensemble** (5:3:1 weighted) | — | **0.7525** | — | 30.4 min |

**Final selected model — Voting Ensemble** (validation set, threshold = 0.6238):

| Metric | Score |
|---|---:|
| PR-AUC | 0.7525 |
| ROC-AUC | 0.9155 |
| F1 (churn class) | 0.7025 |
| Recall (churn class) | 0.7820 |
| Precision (churn class) | 0.6377 |
| Specificity | 0.8709 |
| Accuracy | 0.8509 |

Confusion matrix at the selected threshold (89,129 validation customers, 20,072 actual churners):

| | Predicted: No Churn | Predicted: Churn |
|---|---:|---:|
| **Actual: No Churn** | 60,141 (TN) | 8,916 (FP) |
| **Actual: Churn** | 4,376 (FN) | 15,696 (TP) |

All figures above are measured on the held-out **validation** set (89,129 customers, never used for fitting any preprocessing step or model). During baseline training, every model's PR-AUC was additionally checked against a separate **test** set as a leakage/overfitting sanity check — val-vs-test gaps ranged from 0.0000 to 0.0018 across all 10 baseline runs (the largest belonging to Random Forest, already excluded on recall grounds), indicating stable generalization rather than a lucky validation split.

## What Makes This Project Different

- **No-leakage discipline enforced structurally, not just by convention** — the preprocessing pipeline is a single sklearn-compatible object fit *only* on the training split; SMOTE is re-applied fresh inside every cross-validation fold during tuning (never on the full training set before CV, which would leak oversampled duplicates across folds).
- **A two-stage explainability gate, not a single SHAP plot at the end** — models are checked for *relevance* (do the right features matter?), *directionality* (do they point the right way?), *magnitude* (is influence concentrated in a way that's fragile or believable?), and *consistency* (do SHAP, permutation importance, and the model's own built-in importance agree?) — both before and after tuning.
- **Every preprocessing and feature-engineering decision traces back to a numbered, falsifiable EDA finding** — see the [statistical deep-dive](docs/eda-statistical-analysis.md) for all 69 insights with their underlying tests and effect sizes.
- **Structural nulls are encoded as structure, not missingness** — categories like "No internet service" are mapped to a distinct `-1` (not the same bucket as "No"), preserving the fact that these aren't a customer *choice*, they're a constraint. Verified against 140,727 rows with zero structural-dependency violations.
- **The ensemble's voting weights are searched, not assumed equal** — a 30-trial Optuna search over integer weights [1,5] converged on 5:3:1 (heavily favoring the top-ranked LightGBM model over the other two) rather than defaulting to equal weights.

## Repository Structure

```
telco-churn-portfolio/
├── README.md                          ← you are here (English)
├── README.id.md                       ← Bahasa Indonesia version
├── docs/
│   ├── eda-statistical-analysis.md    ← 69-insight statistical deep-dive (EN)
│   └── eda-statistical-analysis.id.md ← same, Bahasa Indonesia
├── notebooks/                         ← 7 final Kaggle notebooks, read-only reference
│   ├── tccp-eda.ipynb                     01 · EDA — 9 phases, 69 insights
│   ├── tccp-preprocessing-v2.ipynb        02 · Feature engineering & encoding pipeline
│   ├── tccp-modeling-baseline-v2.ipynb    03 · 10-way baseline model comparison
│   ├── tccp-xai-gate-1.ipynb              04 · Pre-tuning reasoning validation
│   ├── tccp-hyperparameter-tuning.ipynb   05 · Optuna tuning + ensemble weight search
│   ├── tccp-xai-gate-2.ipynb              06 · Post-tuning reasoning validation
│   └── tccp-evaluation.ipynb              07 · Final ranking & model selection
├── assets/images/                     ← 42 charts extracted directly from notebook outputs
├── web/                                ← interactive bilingual walkthrough (en/, id/)
└── scripts/extract_images.js          ← reproducible chart-extraction utility
```

## Tech Stack

Python 3.11 · pandas / NumPy · scikit-learn (pipeline, `BaseEstimator`/`TransformerMixin`) · XGBoost · LightGBM · imbalanced-learn (SMOTE) · Optuna (TPE sampler + Median pruner) · SHAP · Weights & Biases (experiment tracking) · matplotlib / seaborn · developed and run on Kaggle Notebooks

## Explore Further

- 📊 **[Statistical Deep-Dive](docs/eda-statistical-analysis.md)** — all 69 EDA insights with hypotheses, tests, and effect sizes, for anyone who wants to verify the rigor behind the decisions above.
- 🖱️ **[Interactive Walkthrough](web/en/)** — click through all 7 pipeline stages with the original charts and decision rationale, visually.
- 📓 **[Notebooks](notebooks/)** — the original, unedited analysis, in full.

---

<div align="center">

*This project ends at model selection by design — no deployment claims are made. Built as a portfolio piece demonstrating end-to-end ML methodology, from statistical exploration through explainability-gated model selection.*

</div>
