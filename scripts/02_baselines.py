"""Step 2: three baselines, evaluated on repositories the model has never seen."""
import os

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common import FOLDS, bootstrap_ci, load, metrics


def log_length(texts):
    """One feature per issue: log(1 + number of words)."""
    n_words = np.array([len(t.split()) for t in texts])
    return np.log1p(n_words).reshape(-1, 1)


# Hyper-parameters are fixed in advance and NOT tuned on the held-out repos.
# class_weight="balanced" makes the 38% bounce class count as much as the rest.
MODELS = {
    "majority": DummyClassifier(strategy="most_frequent"),
    "length_only": make_pipeline(
        FunctionTransformer(log_length),
        StandardScaler(),
        LogisticRegression(class_weight="balanced"),
    ),
    "tfidf_lr": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000),
    ),
}

df = load()
y = df["bounce"].to_numpy()
texts = df["problem_statement"]

print("Folds (each one is held out in turn; training uses the other three):")
for name in FOLDS:
    m = (df["fold"] == name).to_numpy()
    print("  %-28s n=%4d  bounce rate=%.3f" % (name, m.sum(), y[m].mean()))

out = df[["instance_id", "repo", "fold", "bounce"]].copy()
pooled_rows, fold_rows = [], []

for model_name, model in MODELS.items():
    pred = np.zeros(len(df), dtype=int)
    score = np.zeros(len(df))
    for fold in FOLDS:
        test = (df["fold"] == fold).to_numpy()
        m = clone(model).fit(texts[~test], y[~test])  # train on the other repos only
        pred[test] = m.predict(texts[test])
        score[test] = m.predict_proba(texts[test])[:, 1]
        r = metrics(y[test], pred[test], score[test])
        fold_rows.append({"model": model_name, "fold": fold, **r})
    out["pred_" + model_name] = pred
    out["score_" + model_name] = score

    r = metrics(y, pred, score)  # every issue was predicted once, by a model that never saw its repo
    lo, hi = bootstrap_ci(y, pred, score)
    row = {"model": model_name}
    for k in r:
        row[k] = "%.3f [%.3f, %.3f]" % (r[k], lo[k], hi[k])
    pooled_rows.append(row)

os.makedirs("results", exist_ok=True)
out.to_csv("results/oof_baselines.csv", index=False)
pd.DataFrame(fold_rows).to_csv("results/baselines_per_fold.csv", index=False)
pd.DataFrame(pooled_rows).to_csv("results/baselines_pooled.csv", index=False)

print("\nPOOLED over the 4 held-out folds, value [95% bootstrap interval]:")
print(pd.DataFrame(pooled_rows).to_string(index=False))
print("\nPER FOLD:")
print(pd.DataFrame(fold_rows).round(3).to_string(index=False))
print("\nsaved -> results/oof_baselines.csv, baselines_pooled.csv, baselines_per_fold.csv")
