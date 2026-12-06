
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from src.data import clean, feature_matrix, load_raw
from src.experiments import build_models, make_splits
from src.features import DERIVED, FEATURE_SETS, PAGE_CONTENT, URL_LEXICAL


def md_table(df, formats=None):
    formats = formats or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(formats[c].format(v) if c in formats and pd.notna(v) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def tables(out_dir):
    raw = pd.read_csv(out_dir / "comparison_raw.csv")
    order = list(FEATURE_SETS)
    fmt = {"f1": "{:.4f}", "f1_std": "{:.4f}", "fpr": "{:.5f}", "recall_at_fpr_0_1pct": "{:.4f}",
           "fp": "{:.1f}", "fn": "{:.1f}", "n_eval": "{:.0f}"}
    parts = []
    for ev in raw["eval_set"].unique():
        sub = raw[raw["eval_set"] == ev]
        t = (sub.groupby(["split", "feature_set", "model"], sort=False)
                .agg(f1=("f1", "mean"), f1_std=("f1", "std"), fpr=("fpr", "mean"),
                     recall_at_fpr_0_1pct=("recall_at_fpr_0.1pct", "mean"),
                     fp=("fp", "mean"), fn=("fn", "mean"), n_eval=("n_eval", "mean"))
                .reset_index())
        t["feature_set"] = pd.Categorical(t["feature_set"], order, ordered=True)
        t = t.sort_values(["split", "feature_set", "model"])
        parts.append(f"### Results on the {ev} set (mean over seeds; fp and fn are mean error counts)\n\n"
                     + md_table(t, fmt))
        ov = sub.groupby("split")["domain_overlap_with_train"].mean().reset_index()
        parts.append(f"### Share of {ev} rows whose domain also appears in the training set\n\n"
                     + md_table(ov, {"domain_overlap_with_train": "{:.4f}"}))
    text = "\n\n".join(parts)
    (out_dir / "report_tables.md").write_text(text)
    print(text)
    print(f"\nSaved to {out_dir / 'report_tables.md'}")


def univariate(path, out_dir):
    df, _ = clean(load_raw(path))
    X, y = feature_matrix(df), df["phishing"]
    group = {**{c: "url_lexical" for c in URL_LEXICAL}, **{c: "derived" for c in DERIVED},
             **{c: "page_content" for c in PAGE_CONTENT}}
    rows = []
    for c in X.columns:
        auc = roc_auc_score(y, X[c])
        rows.append({"feature": c, "group": group.get(c, "?"), "auc_raw": auc,
                     "auc_folded": max(auc, 1 - auc)})   # folded: 0.5 = no signal, 1.0 = perfect either direction
    res = pd.DataFrame(rows).sort_values("auc_folded", ascending=False)
    res.to_csv(out_dir / "univariate_auc.csv", index=False)
    print(res.head(15).round(4).to_string(index=False))
    print(f"\nSaved to {out_dir / 'univariate_auc.csv'}")


def errors(path, out_dir, feature_set, seed=42):
    df, _ = clean(load_raw(path))
    df = df.reset_index(drop=True)
    X, y = feature_matrix(df), df["phishing"].to_numpy()
    tr, val, _ = make_splits(df, "random", seed)
    cols = FEATURE_SETS[feature_set]
    models = build_models(seed)
    name = [m for m in models if m not in ("logreg", "random_forest")][0]
    model = models[name]
    model.fit(X.iloc[tr][cols], y[tr])
    prob = model.predict_proba(X.iloc[val][cols])[:, 1]
    pred = (prob >= config.THRESHOLD).astype(int)

    out = df.iloc[val][["URL", "Domain"]].copy()
    out["true_label"] = np.where(y[val] == 1, "phishing", "legitimate")
    out["phishing_prob"] = prob
    wrong = out[pred != y[val]].copy().sort_values("phishing_prob")
    wrong["error_type"] = np.where(wrong["true_label"] == "phishing",
                                   "missed phishing (FN)", "false alarm (FP)")
    path_out = out_dir / f"errors_{name}_{feature_set}.csv"
    wrong.to_csv(path_out, index=False)
    print(f"{name} on '{feature_set}' (seed {seed}, random split): {len(wrong)} errors "
          f"out of {len(val)} validation rows")
    print(wrong["error_type"].value_counts().to_string())
    for etype, g in wrong.groupby("error_type"):
        print(f"\n{etype}, first 8:")
        print(g.head(8)[["URL", "phishing_prob"]].to_string(index=False))
    print(f"\nSaved to {path_out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["tables", "univariate", "errors"])
    p.add_argument("--sample", action="store_true", help="use the bundled sample instead of the full data")
    p.add_argument("--feature-set", default="url_lexical", choices=list(FEATURE_SETS),
                   help="feature set for the errors command")
    a = p.parse_args()
    path = Path(config.SAMPLE_CSV if a.sample else config.FULL_CSV)
    out_dir = Path("results/sample" if a.sample else "results/full")
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.command == "tables":
        tables(out_dir)
    elif a.command == "univariate":
        univariate(path, out_dir)
    else:
        errors(path, out_dir, a.feature_set)


if __name__ == "__main__":
    main()
