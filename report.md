# Phishing URL Detection on the PhiUSIIL Benchmark: Feature Ablation and Domain-Grouped Generalization

**Author:** Vishal Shukla (`vshukla2`)  
**Course:** EAS 510: The Basics of AI — Project 2 (Fall 2026)  
**Repository:** `eas510-project2-vshukla2`

---

## 1. Abstract

Published classifiers evaluated on the PhiUSIIL Phishing URL Dataset routinely report near-perfect accuracy and F1 scores approaching 1.000. This project investigates whether that performance is an artifact of two potential evaluation pitfalls: (1) reliance on derived, corpus-level features such as `URLSimilarityIndex` that may encode target-adjacent signal, and (2) domain-level data leakage across random train/evaluation splits. Using the cleaned PhiUSIIL dataset of 235,370 unique URLs (100,520 phishing; 134,850 legitimate), we evaluate three model families—standardized logistic regression (baseline), random forest, and XGBoost—across five nested and disjoint feature sets (`all`, `no_similarity_index`, `no_derived`, `url_lexical`, and `page_content`) under both stratified random and strictly domain-grouped 70/15/15 splits repeated over three random seeds (42, 43, 44). Across all 30 split–feature–model configurations, both validation and held-out test F1 for the phishing class remain above 0.992. Eliminating the ~7.6% domain overlap between training and evaluation reduces F1 by at most 0.0007 on validation and 0.0009 on the held-out test set. Removing `URLSimilarityIndex` and all five derived features leaves XGBoost at 1.0000 validation F1 and 0.9999 test F1, because independent page-content features such as `LineOfCode` (univariate ROC-AUC 0.990) and `NoOfExternalRef` (0.988) carry redundant discriminative power. Even a URL-only XGBoost model using 18 lexical features achieves 0.9976 domain-grouped test F1 (0.9961 recall at 0.1% false-positive rate). We conclude that near-perfect scores on PhiUSIIL reflect dataset-wide separability rather than single-feature or domain leakage—meaning the benchmark itself is lenient and should not be mistaken for real-world deployment performance.

---

## 2. Introduction

Phishing remains one of the most prevalent initial-access vectors in cybersecurity, relying on deceptive URLs and spoofed web pages to harvest credentials or deliver malware. Automated machine learning (ML) classifiers are widely used in browser filters, email gateways, and threat-intelligence pipelines to flag malicious URLs before users interact with them. In the academic literature, newly released tabular benchmarks—most notably the PhiUSIIL Phishing URL Dataset (Prasad & Chandra, 2024)—frequently yield classification metrics exceeding 99.9% accuracy or F1.

When a machine learning benchmark produces near-perfect scores even for simple linear models, a careful practitioner should treat the result as a diagnostic prompt rather than an unqualified triumph. Two concrete hypotheses could explain inflated performance on PhiUSIIL:

1. **Feature-level leakage or shortcut reliance:** PhiUSIIL includes engineered features such as `URLSimilarityIndex`, `TLDLegitimateProb`, and `URLCharProb` that summarize similarity or corpus-derived character/TLD statistics. If models rely primarily on these derived features, removing them should cause a sharp drop in performance.
2. **Split-level domain leakage:** Standard stratified random splits can place multiple URLs from the same registered domain into both the training and evaluation sets. If a classifier memorizes domain-specific artifacts (e.g., domain length, TLD patterns, or shared page templates), random splits will overestimate its ability to detect phishing on previously unseen domains.

### Research Question and Scope

This investigation asks a focused, testable question:

> **How much of the near-perfect phishing detection performance on the PhiUSIIL dataset survives when we (a) ablate suspected derived/leaking features down to pure URL-lexical or page-content subsets, and (b) enforce a strict domain-grouped split with zero domain overlap between training and evaluation?**

A useful answer requires more than a single headline accuracy figure. We evaluate both overall F1 for the phishing class and operationally relevant error metrics—specifically false-positive rate (FPR), recall at a strict 0.1% FPR operating point (`recall_at_fpr_0.1pct`), and raw false-positive/false-negative counts—across a linear baseline and two tree-based ensembles. The scope is intentionally bounded to tabular feature ablation, split-strategy stress testing, univariate signal auditing, and error inspection on PhiUSIIL, executable reproducibly on a standard laptop CPU without external web scraping or GPU infrastructure.

---

## 3. Background and Related Work

Machine learning approaches to phishing URL detection generally fall into two feature paradigms: **lexical/URL-only methods** and **content/host-based methods** (Sahingoz et al., 2019; Das et al., 2020). Lexical methods inspect only the URL string itself—length, subdomain depth, character ratios, IP-address hostnames, HTTPS usage, and obfuscation tokens. Because they require no network fetch, lexical models operate at microsecond latency and avoid exposing the detector to live malicious infrastructure. Content-based methods download and parse the target HTML document to extract DOM structure, form fields, external references, scripts, and branding cues. While content features often improve accuracy, they incur network latency, fail when phishing pages are ephemeral or cloaked, and introduce security risks during crawling.

Prasad and Chandra (2024) introduced the **PhiUSIIL** (Phishing URL Detection Framework Based on Similarity Index and Incremental Learning) dataset and framework, combining 50 numerical features spanning URL lexical properties, HTML page-content attributes, and five derived similarity/probability features—most prominently `URLSimilarityIndex`. In their study, standard classifiers achieved near-100% detection rates. Subsequent benchmark studies on tabular phishing datasets have noted that high accuracy on static, single-snapshot datasets often masks **shortcut learning** (Geirhos et al., 2020), where models exploit collection artifacts—such as legitimate sites being crawled from popular, rich homepages while phishing URLs point to sparse, short-lived landing pages.

### Contribution of This Investigation

Rather than proposing a new classifier architecture, this project contributes a controlled **ablation and generalization audit** of the PhiUSIIL benchmark:
- We partition all 50 numerical features into semantically distinct groups (`url_lexical`, `derived`, and `page_content`) and evaluate five structured feature subsets.
- We quantify exact domain overlap under standard stratified random splitting and contrast it against a zero-overlap `domain_grouped` split.
- We pair multi-seed validation and held-out test comparisons with univariate ROC-AUC auditing and error-case inspection to distinguish *single-feature leakage* from *structural dataset-wide separability*.

---

## 4. Data

### Source, Permissions, and Acquisition

The dataset is the **PhiUSIIL Phishing URL Dataset** (Prasad & Chandra, 2024), hosted by the UCI Machine Learning Repository (Dataset ID 967) under a **Creative Commons Attribution 4.0 International (CC BY 4.0)** license. The full CSV (`data/PhiUSIIL_Phishing_URL_Dataset.csv`) is retrieved from `https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip` (configured in `config.py`). Because the full file is too large to bundle directly in Git, it is excluded via `.gitignore` and reproduced locally using the instructions in `README.md`.

### Observations, Features, and Target

Each observation represents a single URL and its associated crawled web page metadata. The raw dataset contains **235,795 rows** and 56 columns:
- **Five non-numeric text/identifier columns** (`FILENAME`, `URL`, `Domain`, `TLD`, `Title`), excluded from the model feature matrix (`config.TEXT_COLS`). `Domain` is retained solely as the grouping key for domain-grouped splitting.
- **Fifty numerical features**, partitioned in `src/features.py` into three mutually exclusive groups:
  1. `URL_LEXICAL` (18 features): Computed strictly from the URL string (e.g., `URLLength`, `DomainLength`, `IsDomainIP`, `TLDLength`, `NoOfSubDomain`, `HasObfuscation`, character/digit/special-character counts and ratios, `IsHTTPS`).
  2. `DERIVED` (5 features): Composite or corpus-statistic features suspected of carrying concentrated signal (`URLSimilarityIndex`, `CharContinuationRate`, `TLDLegitimateProb`, `URLCharProb`, `URLTitleMatchScore`).
  3. `PAGE_CONTENT` (27 features): Extracted from the fetched HTML page (e.g., `LineOfCode`, `LargestLineLength`, `HasTitle`, `DomainTitleMatchScore`, `HasFavicon`, `Robots`, `IsResponsive`, redirects, popups, iframes, form/password fields, financial keywords, copyright info, image/CSS/JS counts, and self/empty/external reference counts).
- **Target (`label`)**: In the raw CSV, `1` denotes legitimate and `0` denotes phishing. During cleaning (`src/data.py`), we recode this into a binary target `phishing` where `1 = phishing` (positive class) and `0 = legitimate` (negative class), aligning precision, recall, F1, and FPR with standard security detection conventions.

### Cleaning, Missingness, and Sample Counts

Data cleaning is implemented deterministically in `src/data.py:clean()`:
- **Missing values:** 0 missing cells across the entire raw table (`missing_cells = 0`). No imputation is required.
- **Duplicate URLs:** We identified and removed **425 exact duplicate URLs** prior to splitting so that identical URLs cannot appear in both training and evaluation sets.
- **Post-cleaning counts:** **235,370 unique URLs**, consisting of **100,520 phishing (42.71%)** and **134,850 legitimate (57.29%)** observations. The class balance is moderately skewed toward legitimate URLs, which is far more balanced than real-world web traffic (where legitimate URLs outnumber phishing URLs by orders of magnitude).

### Bundled Sample vs. Full Experimental Data

To ensure fast, offline, CPU-only reproducibility (`python main.py`), the repository bundles a 5,000-row stratified sample at `data/sample/phiusiil_sample.csv` generated after deduplication with `SEED = 42`. Table 1 summarizes the differences between the bundled sample and the full dataset.

| Dataset Mode | File Path | Raw Rows | Duplicates Dropped | Clean Rows | Phishing (%) | Legitimate (%) | Purpose |
|---|---|---:|---:|---:|---:|---:|---|
| Bundled Sample | `data/sample/phiusiil_sample.csv` | 5,000 | 0 | 5,000 | 2,135 (42.70%) | 2,865 (57.30%) | End-to-end pipeline verification (`results/sample/`) |
| Full Dataset | `data/PhiUSIIL_Phishing_URL_Dataset.csv` | 235,795 | 425 | 235,370 | 100,520 (42.71%) | 134,850 (57.29%) | Primary experimental evidence (`results/full/`) |

All substantive conclusions in this report rest exclusively on the full 235,370-row dataset; the bundled sample serves only as a functional smoke test.

### Known Dataset Limitations and Biases

PhiUSIIL is a static snapshot collected under a specific crawling pipeline. Legitimate URLs are predominantly well-established, feature-rich websites (often homepages with extensive HTML, favicons, copyright notices, and external links), whereas phishing URLs are frequently sparse landing pages or dead/minimal templates. Furthermore, the 42.7% phishing base rate does not reflect production web traffic, and the dataset lacks timestamps, preventing temporal train-past/test-future evaluation.

---

## 5. Methodology

### Baseline and Model Comparison

We compare three classifier families with fixed hyperparameters defined in `config.py` and instantiated in `src/experiments.py:build_models()`:

1. **Logistic Regression (`logreg`, Baseline):** A linear model wrapped in a scikit-learn `Pipeline` with `StandardScaler()` and `LogisticRegression(max_iter=1000, class_weight="balanced")`. Logistic regression provides a transparent, linear reference: if a linear boundary already achieves near-1.00 F1, the dataset is linearly separable in the given feature space.
2. **Random Forest (`random_forest`):** `RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)`. Captures nonlinear interactions and threshold effects without feature scaling.
3. **Gradient-Boosted Trees (`xgboost`):** `XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", tree_method="hist", n_jobs=-1, random_state=seed)`. Represents a strong modern tabular baseline. (For portability on systems lacking `libomp`, `make_boosted()` falls back gracefully to scikit-learn's `HistGradientBoostingClassifier`, which was exercised during the sample run; all full-experiment results reported below used `xgboost==2.1.4`.)

Hyperparameters were fixed a priori and never tuned on the validation or test splits, keeping the comparison focused on feature sets and split strategies rather than hyperparameter optimization.

### Feature Ablation Design

To isolate where predictive signal resides, we evaluate five feature sets (`src/features.py`):
- `all` (50 features): Complete numerical feature set.
- `no_similarity_index` (49 features): Drops `URLSimilarityIndex`, the flagship engineered feature in Prasad & Chandra (2024).
- `no_derived` (45 features): Drops all five `DERIVED` features, retaining only raw lexical and page-content attributes.
- `url_lexical` (18 features): Pure URL-string features—tests whether a zero-fetch, low-latency detector is viable.
- `page_content` (27 features): Pure HTML-page features—tests how much signal lives solely in the fetched DOM.

### Splitting, Validation, and Leakage Safeguards

Every configuration is evaluated under two 70/15/15 (train/validation/test) splitting schemes (`src/experiments.py:make_splits()`):
- **`random`:** Two-stage stratified random split (`train_test_split(..., stratify=y)`).
- **`domain_grouped`:** Two-stage `GroupShuffleSplit` grouped by `Domain`. An explicit assertion verifies that the intersection of domains across train, validation, and test is empty (`set(groups[tr]) & set(groups[val]) == set()`, etc.), guaranteeing **0.00% domain overlap**.

In the full experiment, both splits are repeated across three seeds (`FULL_SEEDS = [42, 43, 44]`) to quantify split-to-split variance (mean and standard deviation).

**Leakage safeguards:**
1. Exact duplicate URLs are removed before any split.
2. `StandardScaler` for logistic regression is encapsulated inside `make_pipeline(...)` and fit exclusively on `X_tr` within each seed/split/feature-set iteration.
3. The 15% test split remained untouched throughout pipeline development, feature-set definition, and error inspection. Once all experimental settings were frozen, we ran `python main.py --full --test` once (`final_test_evaluated: true` in `results/full/run_config.json`) to obtain final held-out test metrics.

### Evaluation Metrics

We evaluate predictions at a fixed probability threshold of `0.5` (`config.THRESHOLD = 0.5`) alongside threshold-independent metrics (`src/experiments.py:metrics()`):
- **Phishing F1 (higher is better):** Primary summary metric balancing precision and recall on the phishing class.
- **False-Positive Rate, FPR (lower is better):** Fraction of legitimate URLs mistakenly blocked (`fp / (fp + tn)`). In security filtering, even a 1% FPR causes unacceptable user friction.
- **Recall at 0.1% FPR (`recall_at_fpr_0.1pct`, higher is better):** True-positive detection rate when at most 0.1% of legitimate URLs are flagged—directly reflecting a strict production operating point.
- **Raw error counts (`fp`, `fn`):** Mean false positives and false negatives out of ~35,305 (`random`) or ~35,555 (`domain_grouped`) validation URLs (and 35,306 / 35,060 test URLs), making subtle differences near 0.999 concrete.

---

## 6. Results

All full-dataset experiments were executed on Python 3.9.6 (`macOS-26.6.2-arm64`, CPU-only, **66.7 seconds** total runtime for 90 model fits and both validation and held-out test evaluation across 3 seeds, 2 splits, 5 feature sets, and 3 models). Saved artifacts are stored in `results/full/comparison_raw.csv`, `results/full/comparison_summary.csv`, `results/full/report_tables.md`, `results/full/run_config.json`, and `results/full/comparison_f1.png`.

### Domain Overlap Quantification

Measuring domain overlap between the evaluation and training splits confirms that standard random splitting leaks domains (~7.6% on both validation and test), while grouped splitting eliminates it completely (Table 2, from `results/full/report_tables.md`).

| Split Strategy | Mean Validation Domain Overlap with Train | Mean Test Domain Overlap with Train |
|---|---:|---:|
| `random` | 0.0762 (7.62%) | 0.0760 (7.60%) |
| `domain_grouped` | 0.0000 (0.00%) | 0.0000 (0.00%) |

### Baseline vs. Comparison: Validation Results

Table 3 presents the validation-set comparison across both splits, all five feature sets, and all three models (means over seeds 42, 43, and 44; `n_eval` = 35,305 for `random` and 35,555 for `domain_grouped`). For `F1` and `Recall@0.1%FPR`, **higher is better**; for `FPR`, `FP`, and `FN`, **lower is better**.

| Split | Feature Set (# feats) | Model | F1 (↑) | F1 Std | FPR (↓) | Recall@0.1%FPR (↑) | Mean FP (↓) | Mean FN (↓) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `random` | `all` (50) | `logreg` | 0.9999 | 0.0001 | 0.00000 | 1.0000 | 0.0 | 4.3 |
| `random` | `all` (50) | `random_forest` | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 0.0 |
| `random` | `all` (50) | `xgboost` | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 0.0 |
| `random` | `no_similarity_index` (49) | `logreg` | 0.9991 | 0.0002 | 0.00061 | 0.9992 | 12.3 | 16.0 |
| `random` | `no_similarity_index` (49) | `random_forest` | 0.9999 | 0.0001 | 0.00003 | 0.9999 | 0.7 | 3.0 |
| `random` | `no_similarity_index` (49) | `xgboost` | 1.0000 | 0.0001 | 0.00000 | 1.0000 | 0.0 | 1.3 |
| `random` | `no_derived` (45) | `logreg` | 0.9990 | 0.0004 | 0.00071 | 0.9991 | 14.3 | 15.3 |
| `random` | `no_derived` (45) | `random_forest` | 0.9999 | 0.0001 | 0.00003 | 1.0000 | 0.7 | 3.0 |
| `random` | `no_derived` (45) | `xgboost` | 1.0000 | 0.0001 | 0.00000 | 1.0000 | 0.0 | 1.3 |
| `random` | `url_lexical` (18) | `logreg` | 0.9955 | 0.0002 | 0.00033 | 0.9920 | 6.7 | 127.0 |
| `random` | `url_lexical` (18) | `random_forest` | 0.9970 | 0.0000 | 0.00053 | 0.9951 | 10.7 | 80.0 |
| `random` | `url_lexical` (18) | `xgboost` | 0.9972 | 0.0001 | 0.00016 | 0.9954 | 3.3 | 80.0 |
| `random` | `page_content` (27) | `logreg` | 0.9928 | 0.0002 | 0.00781 | 0.9681 | 158.0 | 59.7 |
| `random` | `page_content` (27) | `random_forest` | 0.9975 | 0.0001 | 0.00102 | 0.9962 | 20.7 | 55.0 |
| `random` | `page_content` (27) | `xgboost` | 0.9979 | 0.0003 | 0.00152 | 0.9971 | 30.7 | 33.0 |
| `domain_grouped` | `all` (50) | `logreg` | 0.9999 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 3.3 |
| `domain_grouped` | `all` (50) | `random_forest` | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.3 |
| `domain_grouped` | `all` (50) | `xgboost` | 0.9999 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.7 |
| `domain_grouped` | `no_similarity_index` (49) | `logreg` | 0.9992 | 0.0002 | 0.00049 | 0.9994 | 10.0 | 14.7 |
| `domain_grouped` | `no_similarity_index` (49) | `random_forest` | 0.9999 | 0.0001 | 0.00002 | 1.0000 | 0.3 | 4.0 |
| `domain_grouped` | `no_similarity_index` (49) | `xgboost` | 1.0000 | 0.0000 | 0.00002 | 1.0000 | 0.3 | 0.7 |
| `domain_grouped` | `no_derived` (45) | `logreg` | 0.9992 | 0.0002 | 0.00044 | 0.9994 | 9.0 | 16.3 |
| `domain_grouped` | `no_derived` (45) | `random_forest` | 0.9999 | 0.0001 | 0.00002 | 1.0000 | 0.3 | 2.7 |
| `domain_grouped` | `no_derived` (45) | `xgboost` | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.0 |
| `domain_grouped` | `url_lexical` (18) | `logreg` | 0.9956 | 0.0006 | 0.00048 | 0.9921 | 9.7 | 124.7 |
| `domain_grouped` | `url_lexical` (18) | `random_forest` | 0.9968 | 0.0005 | 0.00077 | 0.9949 | 15.7 | 82.0 |
| `domain_grouped` | `url_lexical` (18) | `xgboost` | 0.9971 | 0.0006 | 0.00040 | 0.9951 | 8.0 | 81.0 |
| `domain_grouped` | `page_content` (27) | `logreg` | 0.9928 | 0.0002 | 0.00760 | 0.9670 | 154.0 | 67.0 |
| `domain_grouped` | `page_content` (27) | `random_forest` | 0.9968 | 0.0004 | 0.00099 | 0.9952 | 20.0 | 76.0 |
| `domain_grouped` | `page_content` (27) | `xgboost` | 0.9974 | 0.0006 | 0.00130 | 0.9959 | 26.3 | 53.3 |

![Bar chart comparing mean validation F1 scores (phishing class, y-axis from 0.973 to 1.005) with standard deviation error bars across five feature sets (all, no_similarity_index, no_derived, url_lexical, page_content) for logistic regression, random forest, and XGBoost under random split (left) and domain-grouped split (right).](results/full/comparison_f1.png)

*Figure 1: Mean validation F1 (phishing class, higher is better) across 3 seeds on the full PhiUSIIL dataset (`results/full/comparison_f1.png`). Left: stratified random split (7.62% domain overlap). Right: domain-grouped split (0% domain overlap). Error bars show ±1 standard deviation across seeds.*

### Final Held-Out Test Set Confirmation

Table 4 reports the one-time held-out test set evaluation (`python main.py --full --test`; `n_eval` = 35,306 for `random` and 35,060 for `domain_grouped`, means over seeds 42, 43, and 44).

| Split | Feature Set (# feats) | Model | F1 (↑) | F1 Std | FPR (↓) | Recall@0.1%FPR (↑) | Mean FP (↓) | Mean FN (↓) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `random` | `all` (50) | `logreg` | 0.9999 | 0.0001 | 0.00000 | 1.0000 | 0.0 | 3.0 |
| `random` | `all` (50) | `random_forest` | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 0.0 |
| `random` | `all` (50) | `xgboost` | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 0.7 |
| `random` | `no_similarity_index` (49) | `logreg` | 0.9993 | 0.0002 | 0.00041 | 0.9995 | 8.3 | 12.0 |
| `random` | `no_similarity_index` (49) | `random_forest` | 0.9998 | 0.0001 | 0.00005 | 0.9999 | 1.0 | 3.7 |
| `random` | `no_similarity_index` (49) | `xgboost` | 0.9999 | 0.0001 | 0.00008 | 1.0000 | 1.7 | 2.0 |
| `random` | `no_derived` (45) | `logreg` | 0.9993 | 0.0002 | 0.00040 | 0.9994 | 8.0 | 14.0 |
| `random` | `no_derived` (45) | `random_forest` | 0.9998 | 0.0001 | 0.00008 | 0.9999 | 1.7 | 4.0 |
| `random` | `no_derived` (45) | `xgboost` | 0.9999 | 0.0001 | 0.00005 | 1.0000 | 1.0 | 1.3 |
| `random` | `url_lexical` (18) | `logreg` | 0.9961 | 0.0000 | 0.00030 | 0.9929 | 6.0 | 112.0 |
| `random` | `url_lexical` (18) | `random_forest` | 0.9972 | 0.0002 | 0.00069 | 0.9958 | 14.0 | 69.0 |
| `random` | `url_lexical` (18) | `xgboost` | 0.9977 | 0.0002 | 0.00021 | 0.9963 | 4.3 | 64.0 |
| `random` | `page_content` (27) | `logreg` | 0.9930 | 0.0007 | 0.00723 | 0.9686 | 146.3 | 66.3 |
| `random` | `page_content` (27) | `random_forest` | 0.9975 | 0.0002 | 0.00092 | 0.9963 | 18.7 | 58.0 |
| `random` | `page_content` (27) | `xgboost` | 0.9980 | 0.0004 | 0.00119 | 0.9974 | 24.0 | 37.3 |
| `domain_grouped` | `all` (50) | `logreg` | 0.9999 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 4.0 |
| `domain_grouped` | `all` (50) | `random_forest` | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.0 |
| `domain_grouped` | `all` (50) | `xgboost` | 1.0000 | 0.0000 | 0.00000 | 1.0000 | 0.0 | 1.0 |
| `domain_grouped` | `no_similarity_index` (49) | `logreg` | 0.9993 | 0.0001 | 0.00028 | 0.9995 | 5.7 | 14.7 |
| `domain_grouped` | `no_similarity_index` (49) | `random_forest` | 0.9999 | 0.0000 | 0.00005 | 0.9999 | 1.0 | 2.7 |
| `domain_grouped` | `no_similarity_index` (49) | `xgboost` | 0.9999 | 0.0000 | 0.00003 | 1.0000 | 0.7 | 1.7 |
| `domain_grouped` | `no_derived` (45) | `logreg` | 0.9991 | 0.0001 | 0.00050 | 0.9995 | 10.0 | 15.3 |
| `domain_grouped` | `no_derived` (45) | `random_forest` | 0.9998 | 0.0001 | 0.00008 | 0.9999 | 1.7 | 3.0 |
| `domain_grouped` | `no_derived` (45) | `xgboost` | 0.9999 | 0.0000 | 0.00003 | 1.0000 | 0.7 | 1.7 |
| `domain_grouped` | `url_lexical` (18) | `logreg` | 0.9959 | 0.0003 | 0.00050 | 0.9926 | 10.0 | 113.0 |
| `domain_grouped` | `url_lexical` (18) | `random_forest` | 0.9972 | 0.0001 | 0.00084 | 0.9957 | 17.0 | 67.3 |
| `domain_grouped` | `url_lexical` (18) | `xgboost` | 0.9976 | 0.0004 | 0.00031 | 0.9961 | 6.3 | 65.3 |
| `domain_grouped` | `page_content` (27) | `logreg` | 0.9925 | 0.0007 | 0.00751 | 0.9676 | 151.7 | 73.0 |
| `domain_grouped` | `page_content` (27) | `random_forest` | 0.9966 | 0.0003 | 0.00096 | 0.9945 | 19.3 | 81.3 |
| `domain_grouped` | `page_content` (27) | `xgboost` | 0.9974 | 0.0004 | 0.00122 | 0.9962 | 24.7 | 52.3 |

### Key Empirical Findings

1. **Validation-to-test consistency:** Held-out test F1 matches validation F1 within ±0.0005 across all 30 configurations, confirming that the validation findings are not overfit.
2. **Domain leakage is negligible:** Moving from `random` to `domain_grouped` reduces mean F1 by at most **0.0007** on validation (`random_forest` on `page_content`: 0.9975 → 0.9968) and **0.0009** on the held-out test set (`random_forest` on `page_content`: 0.9975 → 0.9966). Across `all`, `no_similarity_index`, and `no_derived`, test F1 changes by ≤ 0.0002.
3. **Removing derived features does not break the models:** Dropping `URLSimilarityIndex` (`no_similarity_index`) or all five derived features (`no_derived`) leaves `xgboost` at **1.0000 validation F1** and **0.9999 test F1** (mean 0.7 FP and 1.7 FN out of 35,060 test URLs on `domain_grouped`) and `random_forest` at **0.9998–0.9999 test F1**. Even linear `logreg` retains **0.9991 domain-grouped test F1** on `no_derived`.
4. **Univariate signal is heavily redundant:** Running `python -m src.analysis univariate` (saved to `results/full/univariate_auc.csv`) explains why ablation has so little effect: while `URLSimilarityIndex` alone achieves a folded ROC-AUC of **0.996**, raw page-content features `LineOfCode` (**0.990**) and `NoOfExternalRef` (**0.988**) are nearly as discriminative on their own.
5. **URL-only vs. Page-content tradeoffs:** Restricting to `url_lexical` (18 features, no page fetch) yields **0.9976 domain-grouped test F1** for `xgboost`, with a very low false-positive rate (**0.00031**, ~6.3 FP and ~65.3 FN) and **0.9961** recall at 0.1% FPR. Conversely, `page_content` (27 features) achieves comparable `xgboost` domain-grouped test F1 (**0.9974**) and `recall_at_fpr_0.1pct` (**0.9962**), but at a ~4× higher default-threshold FPR (**0.00122**, ~24.7 FP). For linear `logreg`, `page_content` suffers a notable drop in strict-FPR recall (**0.9676** at 0.1% FPR, 151.7 FP on test), showing that nonlinear tree splits are far more effective at exploiting DOM features without triggering false alarms.

### Iteration, Engineering Refinements, and Unsuccessful/Diagnostic Attempts

Several iterative refinements shaped the final pipeline:
- **From single-split baseline to multi-seed ablation harness:** An initial prototype (`src/baseline.py`) evaluated only `logreg` and `random_forest` on a single random split. Recognizing that a single split could neither measure variance nor test domain leakage, we refactored the workflow into `src/experiments.py` with multi-seed (`[42, 43, 44]`) random and domain-grouped splits and strict leakage assertions.
- **Hypothesis falsification (ablation as a "negative" result):** Our initial hypothesis—that removing `URLSimilarityIndex` and other derived features would substantially degrade performance and expose shortcut reliance—was **not supported**. Instead of a collapse, `xgboost` maintained 0.9999–1.0000 F1 on `no_derived`. Rather than treating this as a failure, we added `src/analysis.py` (`univariate` and `errors` subcommands) to diagnose *why* performance remained near-perfect, uncovering the multi-feature redundancy (`LineOfCode`, `NoOfExternalRef`).
- **Portability and numerical-warning handling:** On macOS ARM64 without Homebrew `libomp`, `xgboost` failed to import during early sample runs, causing `results/sample/run_config.json` to exercise the `HistGradientBoostingClassifier` fallback (8.0s runtime). Installing `libomp` enabled native `xgboost==2.1.4` for the full experiment. We also verified that `RuntimeWarning`s emitted by NumPy 2.0.x during scikit-learn matrix multiplication occurred on strictly finite feature matrices and documented the suppression in `src/experiments.py`.

---

## 7. Discussion

### Answering the Research Question

The evidence provides a clear, nuanced answer to our central question: **nearly all of the published near-perfect performance on PhiUSIIL survives both derived-feature ablation and strict domain-grouped splitting—confirmed on both validation and held-out test sets.** Neither `URLSimilarityIndex` nor the ~7.6% domain overlap in random splits is solely responsible for 0.999+ F1 scores. Instead, the class boundary in PhiUSIIL is redundantly encoded across multiple independent feature families—both URL-string structure and HTML DOM richness.

### Error Analysis

Inspecting individual misclassifications via `python -m src.analysis errors --feature-set url_lexical` (saved in `results/full/errors_xgboost_url_lexical.csv`) reveals a striking asymmetry. On seed 42 (random validation split), `xgboost` using only the 18 URL-lexical features makes **87 errors out of 35,305 URLs**: **86 false negatives (missed phishing)** and only **1 false positive (false alarm)**. Across all three seeds on the `domain_grouped` test set, the exact same pattern holds (mean **65.3 FN vs. 6.3 FP**).

This asymmetry makes operational sense: legitimate URLs in PhiUSIIL follow clean, predictable structural norms (standard HTTPS, short paths, low obfuscation), so the lexical model rarely flags them falsely. The ~65–80 missed phishing URLs per split are structurally "clean" phishing URLs—ones that use HTTPS, lack obfuscation characters, and resemble normal domains—making them indistinguishable from legitimate URLs without inspecting the page content or external reputation signals.

### Practical Tradeoffs

Comparing `url_lexical` and `page_content` on the domain-grouped test set highlights a concrete deployment tradeoff:
- **`url_lexical` (18 features)** requires zero network requests, runs in milliseconds, and achieves a ~4× lower default-threshold FPR than `page_content` for `xgboost` on unseen domains (`0.00031` vs. `0.00122`), while still catching **99.61%** of phishing URLs at a 0.1% FPR cap.
- **`page_content` (27 features)** reduces false negatives (52.3 vs. 65.3) because even cleanly formatted phishing URLs often host sparse HTML pages, but it requires fetching untrusted pages and introduces higher false-positive rates at the default 0.5 threshold.

### Limitations and What These Results Do *Not* Establish

Crucially, **0.997–1.000 F1 on PhiUSIIL does not establish that these models would achieve similar accuracy in production.** Three major limitations bound our conclusions:
1. **Benchmark leniency and collection artifacts:** The fact that a single raw feature (`LineOfCode`) achieves 0.990 ROC-AUC indicates that legitimate and phishing pages in PhiUSIIL were sampled from starkly different populations (e.g., full corporate/popular homepages vs. minimal phishing kits). Real-world phishing increasingly abuses compromised legitimate domains, cloud-hosted SaaS forms, and URL shorteners, which blur both lexical and DOM boundaries.
2. **Absence of temporal evaluation:** PhiUSIIL lacks collection timestamps. Phishing tactics evolve rapidly (concept drift), and a random or domain-grouped split of a static snapshot cannot measure forward-in-time generalization.
3. **Unrealistic class prior:** The 42.7% phishing prevalence in PhiUSIIL is orders of magnitude higher than real-world web traffic, meaning precision and false-alarm volumes in production would be substantially worse at the same FPR.

### Lessons Learned and Next Steps

The primary lesson of this investigation is that **high accuracy surviving basic leakage checks can still signal a lenient benchmark rather than a solved problem.

---

## 8. Conclusion

This project stress-tested near-perfect phishing URL detection on the PhiUSIIL dataset (235,370 unique URLs) through systematic feature ablation and domain-grouped splitting across logistic regression, random forest, and XGBoost, confirmed on a held-out test set. Eliminating the ~7.6% domain overlap present in random splits changed F1 by at most 0.0007 on validation and 0.0009 on test, and removing `URLSimilarityIndex` alongside all derived features left XGBoost at 0.9999–1.0000 F1 due to redundant signal in raw page-content features (`LineOfCode`, `NoOfExternalRef`). Even an 18-feature, zero-fetch URL-lexical XGBoost model achieved 0.9976 domain-grouped test F1 with 0.9961 recall at 0.1% FPR, with errors concentrated heavily in structurally clean phishing URLs (false negatives). Collectively, these findings demonstrate that PhiUSIIL's near-perfect scores are not caused by a single leaking feature or domain overlap, but rather by broad, redundant separability inherent to the benchmark—underscoring the need for temporal and cross-dataset evaluation before drawing real-world deployment conclusions.

---

## 9. References

- Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. *Computers & Security*, 136, 103545.
- Prasad, A., & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55D0V

---

## 10. Contributions and AI Assistance

**Individual Contributions:** This is an individual project completed by Vishal Shukla (`vshukla2`), covering problem formulation, dataset acquisition and cleaning, pipeline implementation (`main.py`, `config.py`, `src/`), experimental execution, and analysis.

**AI Assistance Disclosure:** AI coding and writing assistants (including Claude and Gemini) were used to assist with structuring and drafting sections of `report.md`, refining Markdown tables, and brainstorming/debugging code patterns (such as the `libomp` fallback and multi-seed experiment harness). All experimental code was executed locally by the author, and every numerical result, sample count, domain-overlap figure, and configuration detail in this report was verified directly against the committed repository artifacts (`results/full/report_tables.md`, `results/full/run_config.json`, `results/sample/run_config.json`, and `results/full/comparison_f1.png`).