# Leakage-Aware Phishing URL Detection on PhiUSIIL
 
Vishal Shukla (NetID vshukla2) · EAS 510 Project 2 

**Question.** Published models report >99% accuracy on the PhiUSIIL phishing-URL dataset. How much of that survives when suspected leaky features are removed and when URLs from the same domain are kept out of both training and evaluation data?
 
**Answer.** Nearly all of it. Logistic regression, random forest and XGBoost stay above F1 0.99 under every ablation and under a domain-grouped split. The signal is spread across many features, so removing the suspected leaky feature changes little. This shows the benchmark is easy, not that a deployed detector would be this accurate.
 
## Results
 
Validation F1 (phishing class), mean of 3 seeds, full data (235,370 URLs). Each cell is *random split / domain-grouped split*. Higher is better.
 
| Features | Logistic regression | Random forest | XGBoost |
|---|---|---|---|
| all (50) | 0.9999 / 0.9999 | 1.0000 / 1.0000 | 1.0000 / 0.9999 |
| without URLSimilarityIndex (49) | 0.9991 / 0.9992 | 0.9999 / 0.9999 | 1.0000 / 1.0000 |
| without derived features (45) | 0.9990 / 0.9992 | 0.9999 / 0.9999 | 1.0000 / 1.0000 |
| URL-string features only (18) | 0.9955 / 0.9956 | 0.9970 / 0.9968 | 0.9972 / 0.9971 |
| page-content features only (27) | 0.9928 / 0.9928 | 0.9975 / 0.9968 | 0.9979 / 0.9974 |
 
- **Domain overlap is not inflating scores.** 7.6% of random-split validation rows share a domain with the training data (0% in the grouped split), yet F1 changes by at most 0.0007.
- **The signal is redundant.** URLSimilarityIndex alone has ROC-AUC 0.996, but LineOfCode (0.990) and NoOfExternalRef (0.988) are almost as strong, so dropping one feature leaves others.
- **Models separate only on weaker features.** On page-content features alone, logistic regression's false-positive rate is 0.0078 versus at most 0.0015 for the tree models.
- **A URL-only detector works.** XGBoost on the 18 URL features (no page fetch) makes 87 errors on 35,305 validation URLs: 86 missed phishing, 1 false alarm (seed 42).
 
Limits: one dataset, no timestamps (drift untestable), F1 near ceiling. Held-out test results and limitations are in [report.md](report.md).
 
## Run
 
Tested: Python 3.9.6, macOS. On macOS, XGBoost needs `brew install libomp`; without it the code falls back to scikit-learn's HistGradientBoostingClassifier, prints a warning, and records the model used in `run_config.json`.
 
```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```
 
Full experiment: download `PhiUSIIL_Phishing_URL_Dataset.csv` from the [UCI page](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset), place it in `data/`, then:
 
```bash
python main.py --full           # validation results -> results/full/
python main.py --full --test    # also scores the held-out test set (run once, at the end)
python -m src.analysis tables   # also: univariate, errors
```
 
## Expected output
 
- `python main.py` prints a validation F1 table and writes `comparison_raw.csv`, `comparison_summary.csv`, `comparison_f1.png` and `run_config.json` to `results/sample/`. Reference values are committed there. Tolerance: F1 within ±0.005, about three URLs on the 750-row sample validation set.
- `--full` writes the same files to `results/full/`, plus `report_tables.md`, `univariate_auc.csv` and `errors_*.csv` from the analysis commands.
- Runtime on a laptop CPU: sample under 1 minute; full about 1–2 minutes (65 s observed for the validation run). No GPU or network is needed after the download. Peak memory was not profiled.
 
## Data
 
PhiUSIIL Phishing URL Dataset (Prasad & Chandra, 2024), UCI dataset 967, CC BY 4.0. 235,795 rows reduce to 235,370 after dropping 425 duplicate URLs (134,850 legitimate, 100,520 phishing); no missing values. Each row is one URL with 50 numeric features plus text columns.
 
Sample: `data/sample/phiusiil_sample.csv`, 5,000 rows drawn by `src/make_sample.py` after deduplication, stratified by label (seed 42, 42.7% phishing). It checks that the pipeline runs; it is not used for conclusions.
 
## Reproducibility
 
`config.py` holds seeds (42 for the sample; 42, 43, 44 for the full run), split settings and hyperparameters. `run_config.json` records the configuration, package versions and runtime for each run. Safeguards: duplicate URLs removed, scaling fitted on training data only, domain-grouped split with a no-overlap check, test set untouched unless `--test` is passed. Multithreaded tree training and library versions can change the last decimals.
 
## Layout
 
`main.py` entry point · `config.py` settings · `src/` code · `data/sample/` bundled sample · `results/sample/`, `results/full/` outputs · `report.md` full report
 
Contributions and AI assistance: see the final section of [report.md](report.md).
 
Dataset: Prasad, A., & Chandra, S. (2024). PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning. *Computers & Security*, 136, 103545.
 