"""Experiment grid: models x feature sets x split strategies x seeds.

For every combination the models are fit on the training part and scored on the validation set
(and, only with final_test=True, on the held-out test set). Hyperparameters are fixed in config.py;
nothing is tuned on the test set.
"""
import json
import platform
import sys
import time
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from src.data import clean, feature_matrix, load_raw
from src.features import FEATURE_SETS

# Spurious matmul RuntimeWarnings from NumPy 2.0.x on macOS; the features were verified to be finite.
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn")

METRIC_COLS = ["precision", "recall", "f1", "pr_auc", "roc_auc", "fpr", "recall_at_fpr_0.1pct"]
_warned_boosted = False


def make_boosted(seed):
    """XGBoost if it loads; otherwise sklearn's histogram gradient boosting (e.g. missing libomp on macOS)."""
    global _warned_boosted
    try:
        from xgboost import XGBClassifier
        return "xgboost", XGBClassifier(
            n_estimators=config.XGB_TREES, max_depth=config.XGB_DEPTH, learning_rate=config.XGB_LR,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", tree_method="hist",
            n_jobs=-1, random_state=seed)
    except Exception as exc:
        if not _warned_boosted:
            print(f"[warn] xgboost unavailable ({type(exc).__name__}); using HistGradientBoostingClassifier")
            _warned_boosted = True
        from sklearn.ensemble import HistGradientBoostingClassifier
        return "hist_gradient_boosting", HistGradientBoostingClassifier(
            max_iter=config.XGB_TREES, learning_rate=config.XGB_LR, random_state=seed)


def build_models(seed):
    boosted_name, boosted = make_boosted(seed)
    return {
        "logreg": make_pipeline(StandardScaler(),   # scaler is fit on training data only
                                LogisticRegression(max_iter=1000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=config.RF_TREES, n_jobs=-1, random_state=seed),
        boosted_name: boosted,
    }


def make_splits(df, split, seed):
    """Return positional index arrays (train, validation, test), roughly 70/15/15."""
    y = df["phishing"].to_numpy()
    idx = np.arange(len(df))
    if split == "random":
        tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
        val, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)
    elif split == "domain_grouped":
        groups = df[config.GROUP_COL].to_numpy()
        tr, tmp = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed).split(idx, y, groups))
        v, t = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed).split(tmp, y[tmp], groups[tmp]))
        val, te = tmp[v], tmp[t]
        # No domain may appear in more than one part.
        assert not set(groups[tr]) & set(groups[val]) and not set(groups[tr]) & set(groups[te]) \
            and not set(groups[val]) & set(groups[te]), "domain leakage between splits"
    else:
        raise ValueError(f"unknown split: {split}")
    return tr, val, te


def domain_overlap(df, train_idx, eval_idx):
    """Share of evaluation rows whose domain also appears in the training set."""
    train_domains = set(df[config.GROUP_COL].iloc[train_idx])
    return float(df[config.GROUP_COL].iloc[eval_idx].isin(train_domains).mean())


def metrics(y_true, prob, thr=config.THRESHOLD):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    fpr_arr, tpr_arr, _ = roc_curve(y_true, prob)
    recall_at = float(tpr_arr[np.searchsorted(fpr_arr, 0.001, side="right") - 1])
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "pr_auc": average_precision_score(y_true, prob),
        "roc_auc": roc_auc_score(y_true, prob),
        "fpr": fp / (fp + tn),
        "recall_at_fpr_0.1pct": recall_at,   # detection rate when at most 0.1% of legitimate URLs are flagged
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def plot_summary(summary, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    val = summary[summary["eval_set"] == "validation"].fillna(0)
    splits = list(config.SPLITS)
    models = list(val["model"].unique())
    feature_sets = list(FEATURE_SETS)
    fig, axes = plt.subplots(1, len(splits), figsize=(5.5 * len(splits), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.8 / len(models)
    low = max(0.0, val["f1_mean"].min() - 0.02)
    for ax, split in zip(axes, splits):
        for j, model in enumerate(models):
            sub = val[(val["split"] == split) & (val["model"] == model)].set_index("feature_set")
            sub = sub.reindex(feature_sets)
            ax.bar(np.arange(len(feature_sets)) + j * width, sub["f1_mean"], width,
                   yerr=sub["f1_std"], label=model, capsize=2)
        ax.set_xticks(np.arange(len(feature_sets)) + width * (len(models) - 1) / 2)
        ax.set_xticklabels(feature_sets, rotation=25, ha="right")
        ax.set_title(f"{split} split")
        ax.set_ylim(low, 1.005)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Validation F1, phishing class (higher is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(models), fontsize=8, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "comparison_f1.png", dpi=150)
    plt.close(fig)


def package_versions():
    out = {}
    for name in ["numpy", "pandas", "scikit-learn", "xgboost", "matplotlib"]:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def run(full=False, final_test=False):
    path = Path(config.FULL_CSV if full else config.SAMPLE_CSV)
    out_dir = Path("results/full" if full else "results/sample")
    seeds = config.FULL_SEEDS if full else config.SAMPLE_SEEDS
    if not path.exists():
        raise SystemExit(f"Data file not found: {path}. For --full, put the PhiUSIIL CSV there "
                         "(see data/download.py or the README).")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df, report = clean(load_raw(path))
    df = df.reset_index(drop=True)
    X_all = feature_matrix(df)
    unknown = set(X_all.columns) ^ set(FEATURE_SETS["all"])
    if unknown:
        raise SystemExit(f"Feature groups in src/features.py do not match the data columns: {sorted(unknown)}")
    y = df["phishing"].to_numpy()
    print(f"Data: {path} | rows {report['rows_raw']} -> {report['rows_clean']} after dropping duplicate URLs "
          f"| phishing {report['phishing_rows']}, legitimate {report['legitimate_rows']}")

    rows = []
    for seed in seeds:
        for split in config.SPLITS:
            tr, val, te = make_splits(df, split, seed)
            eval_sets = [("validation", val)] + ([("test", te)] if final_test else [])
            overlaps = {name: domain_overlap(df, tr, ev) for name, ev in eval_sets}
            for fs_name, cols in FEATURE_SETS.items():
                X_tr = X_all.iloc[tr][cols]
                for model_name, model in build_models(seed).items():
                    model.fit(X_tr, y[tr])
                    for ev_name, ev in eval_sets:
                        prob = model.predict_proba(X_all.iloc[ev][cols])[:, 1]
                        rows.append({"seed": seed, "split": split, "feature_set": fs_name,
                                     "n_features": len(cols), "model": model_name, "eval_set": ev_name,
                                     "n_train": len(tr), "n_eval": len(ev),
                                     "domain_overlap_with_train": overlaps[ev_name],
                                     **metrics(y[ev], prob)})
                last = [r for r in rows if r["feature_set"] == fs_name and r["split"] == split
                        and r["seed"] == seed and r["eval_set"] == "validation"]
                print(f"[seed {seed}] {split:14s} {fs_name:20s} validation F1: " +
                      ", ".join(f"{r['model']}={r['f1']:.4f}" for r in last))

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / "comparison_raw.csv", index=False)

    keys = ["eval_set", "split", "feature_set", "model"]
    agg = raw.groupby(keys, sort=False)[METRIC_COLS + ["domain_overlap_with_train"]].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    summary = agg.reset_index()
    summary.to_csv(out_dir / "comparison_summary.csv", index=False)
    plot_summary(summary, out_dir)

    boosted = [m for m in raw["model"].unique() if m not in ("logreg", "random_forest")][0]
    run_config = {
        "mode": "full" if full else "sample", "data_file": str(path), **report,
        "seeds": seeds, "splits": config.SPLITS, "threshold": config.THRESHOLD,
        "final_test_evaluated": final_test,
        "feature_sets": {k: len(v) for k, v in FEATURE_SETS.items()},
        "hyperparameters": {"rf_trees": config.RF_TREES, "boosted_model": boosted,
                            "boosted_trees": config.XGB_TREES, "boosted_depth": config.XGB_DEPTH,
                            "boosted_lr": config.XGB_LR},
        "python": sys.version.split()[0], "platform": platform.platform(),
        "packages": package_versions(), "runtime_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))

    show = summary[summary["eval_set"] == "validation"].pivot_table(
        index="feature_set", columns=["split", "model"], values="f1_mean", sort=False)
    print("\nValidation F1 (mean over seeds):")
    print(show.round(4).to_string())
    print(f"\nSaved to {out_dir}/: comparison_raw.csv, comparison_summary.csv, comparison_f1.png, run_config.json "
          f"({time.time() - t0:.0f}s)")
