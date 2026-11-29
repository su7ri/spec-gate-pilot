"""Step 6 (POST-HOC diagnostic, not a change of the protocol):
does a shift in the LEVEL of the scores between repo groups explain the low pooled AUROC?"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import FOLDS

base = pd.read_csv("results/oof_baselines.csv").set_index("instance_id")
y = base["bounce"].to_numpy()
fold = base["fold"].to_numpy()

# Scores of every model, one value per issue, in the same order as `base`.
scores = {"tfidf_lr": base["score_tfidf_lr"].to_numpy()}
for seed in (0, 1, 2):
    parts = [pd.read_csv("results/ft/distilroberta_fold%d_seed%d.csv" % (f, seed)) for f in range(len(FOLDS))]
    d = pd.concat(parts).set_index("instance_id").loc[base.index]
    scores["finetune seed %d" % seed] = d["score"].to_numpy()


def auroc_variants(score):
    pooled_raw = roc_auc_score(y, score)
    # Replace each score by its rank INSIDE its own fold (0..1). This removes any difference
    # in the score level between folds, and keeps only the ordering within each fold.
    ranked = np.zeros(len(y))
    for f in FOLDS:
        m = fold == f
        ranked[m] = pd.Series(score[m]).rank(pct=True).to_numpy()
    pooled_ranked = roc_auc_score(y, ranked)
    mean_of_folds = np.mean([roc_auc_score(y[fold == f], score[fold == f]) for f in FOLDS])
    return pooled_raw, pooled_ranked, mean_of_folds


rows = []
for name, s in scores.items():
    a, b, c = auroc_variants(s)
    rows.append({"model": name, "pooled AUROC (raw)": a, "pooled AUROC (within-fold ranks)": b,
                 "mean of the 4 fold AUROCs": c})
print("AUROC three ways:")
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\nShare of issues predicted 'bounce' (score >= 0.5) vs the TRUE bounce rate, per fold:")
rows = []
for f in FOLDS:
    m = fold == f
    row = {"fold": f, "true rate": y[m].mean()}
    for name, s in scores.items():
        row[name] = (s[m] >= 0.5).mean()
    rows.append(row)
print(pd.DataFrame(rows).round(3).to_string(index=False))
