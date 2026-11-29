"""Step 11: evaluate the LLM zero-shot ratings on ALL issues, with the same metrics as the other models.

Reads results/llm/<model>.jsonl (written by 10_llm_zero_shot.py), results/oof_baselines.csv and data/dataset.csv.
Sends nothing anywhere and costs nothing.

- PRIMARY rule, fixed before any LLM result: predicted bounce = rating 2 or 3 (like the human label).
- The rating itself (0-3) is the score for AUROC. It has only 4 levels, so there are many ties.
- The rule "rating 1, 2 or 3" is POST-HOC (chosen after seeing that the model answers 1 for most issues).
  It is printed separately and labelled; it is never the headline.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import FOLDS, bootstrap_ci, metrics

MODEL = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
PRICE_IN, PRICE_OUT = 0.10, 0.50  # USD per million tokens, only to print the total cost
NAMES = ["macro_f1", "auroc", "kappa", "recall_bounce"]

base = pd.read_csv("results/oof_baselines.csv").set_index("instance_id")
human = pd.read_csv("data/dataset.csv", usecols=["instance_id", "underspecified"]).set_index("instance_id")
with open("results/llm/%s.jsonl" % MODEL) as f:
    led = pd.DataFrame([json.loads(line) for line in f]).drop_duplicates("instance_id", keep="last").set_index("instance_id")

# ---- 1) coverage ----
print("model %s | issues in the study: %d | issues with a reply: %d" % (MODEL, len(base), len(led)))
print("missing (no reply at all): %d | reply but no parseable digit: %d | stop reasons: %s" % (
    len(base.index.difference(led.index)), led["rating"].isna().sum(), led["stop_reason"].value_counts().to_dict()))
print("tokens in %d, out %d, cost at $%.2f/$%.2f per million: $%.3f (the replies in the file, including the first 200)" % (
    led["in"].sum(), led["out"].sum(), PRICE_IN, PRICE_OUT, led["in"].sum() / 1e6 * PRICE_IN + led["out"].sum() / 1e6 * PRICE_OUT))
use = base.index.intersection(led.index[led["rating"].notna()])
d = base.loc[use].copy()
d["rating"] = led.loc[use, "rating"].astype(int)
d["human"] = human.loc[use, "underspecified"].astype(int)
print("issues used below: %d (the same issues are used for TF-IDF in every comparison)" % len(d))
y = d["bounce"].to_numpy()
score = d["rating"].to_numpy().astype(float)
tf_pred, tf_score = d["pred_tfidf_lr"].to_numpy(), d["score_tfidf_lr"].to_numpy()

# ---- 2) what the model says versus the humans ----
print("\nRows: human label (max of 3 annotators, 0-3). Columns: LLM rating 0-3. Cells: number of issues.")
print(pd.crosstab(d["human"], d["rating"]).to_string())
print("LLM rating counts:", d["rating"].value_counts().sort_index().to_dict(), "| human label counts:", d["human"].value_counts().sort_index().to_dict())
print("share of issues the LLM rates 0/1/2/3 among HUMAN-fine (bounce=0) and HUMAN-bounce (bounce=1):")
print(pd.crosstab(d["bounce"], d["rating"], normalize="index").round(3).to_string())


def paired_diff(pred_a, score_a, n_boot=1000, seed=0):
    """(LLM minus TF-IDF) on the same resamples of issues; returns the 2.5% and 97.5% quantiles."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        a, b = metrics(y[i], pred_a[i], score_a[i]), metrics(y[i], tf_pred[i], tf_score[i])
        rows.append({k: a[k] - b[k] for k in a})
    t = pd.DataFrame(rows)
    return t.quantile(0.025), t.quantile(0.975)


def report(title, pred):
    print("\n" + title)
    r, lo, hi = metrics(y, pred, score), *bootstrap_ci(y, pred, score)
    t = metrics(y, tf_pred, tf_score)
    dlo, dhi = paired_diff(pred, score)
    print("  pooled over all used issues; share predicted bounce %.3f (true share %.3f)" % (pred.mean(), y.mean()))
    print("  %-14s %-24s %-8s %s" % ("", "LLM [95% interval]", "TF-IDF", "LLM minus TF-IDF [95% paired interval]"))
    rows = []
    for k in NAMES:
        print("  %-14s %.3f [%.3f, %.3f]        %.3f    %+.3f [%+.3f, %+.3f]" % (k, r[k], lo[k], hi[k], t[k], r[k] - t[k], dlo[k], dhi[k]))
        rows.append({"rule": title, "metric": k, "llm": r[k], "llm_lo": lo[k], "llm_hi": hi[k], "tfidf": t[k], "diff": r[k] - t[k], "diff_lo": dlo[k], "diff_hi": dhi[k]})
    print("  per held-out fold (macro_f1 / auroc / kappa / recall | share predicted bounce vs true):")
    for fold in FOLDS:
        m = (d["fold"] == fold).to_numpy()
        f = metrics(y[m], pred[m], score[m])
        print("    %-26s n=%-4d %.3f / %.3f / %.3f / %.3f | %.3f vs %.3f" % (
            fold, m.sum(), f["macro_f1"], f["auroc"], f["kappa"], f["recall_bounce"], pred[m].mean(), y[m].mean()))
    return rows


rows = report("PRIMARY (fixed in advance): bounce = rating 2 or 3", (d["rating"].to_numpy() >= 2).astype(int))
rows += report("POST-HOC (chosen after seeing the rating counts; not the headline): bounce = rating 1, 2 or 3", (d["rating"].to_numpy() >= 1).astype(int))

fold_auc = [roc_auc_score(y[(d["fold"] == f).to_numpy()], score[(d["fold"] == f).to_numpy()]) for f in FOLDS]
print("\nAUROC needs no threshold (rating used as the score, many ties): pooled %.3f | mean of the 4 fold AUROCs %.3f" % (roc_auc_score(y, score), np.mean(fold_auc)))
print("(for TF-IDF on the same issues: pooled %.3f)" % metrics(y, tf_pred, tf_score)["auroc"])
print("Intervals resample issues, not repositories, so they are optimistic.")

pd.DataFrame(rows).to_csv("results/llm_eval_%s.csv" % MODEL, index=False)
print("saved results/llm_eval_%s.csv" % MODEL)
