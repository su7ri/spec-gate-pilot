"""Step 5: aggregate the 12 fine-tune runs and compare them with the TF-IDF baseline."""
import numpy as np
import pandas as pd

from common import FOLDS, bootstrap_ci, metrics

TAG = "distilroberta"
SEEDS = (0, 1, 2)
METRIC_NAMES = ["macro_f1", "auroc", "kappa", "recall_bounce"]

base = pd.read_csv("results/oof_baselines.csv").set_index("instance_id")
y = base["bounce"].to_numpy()

# 1) Collect: for each seed, the 4 held-out folds together give one prediction per issue.
runs = {}
for seed in SEEDS:
    parts = [pd.read_csv("results/ft/%s_fold%d_seed%d.csv" % (TAG, f, seed)) for f in range(len(FOLDS))]
    d = pd.concat(parts).set_index("instance_id")
    assert d.index.is_unique and len(d) == len(base), "seed %d does not cover every issue once" % seed
    d = d.loc[base.index]  # same order as the baselines
    assert (d["bounce"].to_numpy() == y).all()
    runs[seed] = d

# 2) Per seed, pooled over the 4 held-out folds.
seed_rows = []
for seed, d in runs.items():
    seed_rows.append({"run": "seed %d" % seed, **metrics(y, d["pred"].to_numpy(), d["score"].to_numpy())})
seed_tab = pd.DataFrame(seed_rows)
print("FINE-TUNE, pooled over the 4 held-out folds, one row per seed:")
print(seed_tab.round(3).to_string(index=False))
vals = seed_tab[METRIC_NAMES]
print("\nmean +- sd over 3 seeds:")
for k in METRIC_NAMES:
    print("  %-14s %.3f +- %.3f" % (k, vals[k].mean(), vals[k].std(ddof=1)))

# 3) The average of the 3 seeds' probabilities (one "ensemble" prediction per issue).
ens_score = np.mean([d["score"].to_numpy() for d in runs.values()], axis=0)
ens_pred = (ens_score >= 0.5).astype(int)
r = metrics(y, ens_pred, ens_score)
lo, hi = bootstrap_ci(y, ens_pred, ens_score)
print("\n3-seed average, value [95% bootstrap interval]:")
for k in METRIC_NAMES:
    print("  %-14s %.3f [%.3f, %.3f]" % (k, r[k], lo[k], hi[k]))

# 4) Per held-out fold, averaged over seeds.
fold_rows = []
for fold in FOLDS:
    m = (base["fold"] == fold).to_numpy()
    per_seed = [metrics(y[m], d["pred"].to_numpy()[m], d["score"].to_numpy()[m]) for d in runs.values()]
    fold_rows.append({"fold": fold, **pd.DataFrame(per_seed).mean().to_dict()})
print("\nPER FOLD (mean over 3 seeds):")
print(pd.DataFrame(fold_rows).round(3).to_string(index=False))

# 5) Paired bootstrap: is (fine-tune minus TF-IDF) different from 0? Same resamples for both models.
tfidf_pred, tfidf_score = base["pred_tfidf_lr"].to_numpy(), base["score_tfidf_lr"].to_numpy()


def paired_diff(pred_a, score_a, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        a = metrics(y[i], pred_a[i], score_a[i])
        b = metrics(y[i], tfidf_pred[i], tfidf_score[i])
        rows.append({k: a[k] - b[k] for k in a})
    d = pd.DataFrame(rows)
    return d.quantile(0.025), d.quantile(0.975)


print("\nFINE-TUNE minus TF-IDF (difference [95% paired bootstrap interval]):")
candidates = {"seed %d" % s: (d["pred"].to_numpy(), d["score"].to_numpy()) for s, d in runs.items()}
candidates["3-seed avg"] = (ens_pred, ens_score)
t_rows = []
for name, (p, s) in candidates.items():
    full_a, full_b = metrics(y, p, s), metrics(y, tfidf_pred, tfidf_score)
    lo, hi = paired_diff(p, s)
    row = {"run": name}
    for k in ["macro_f1", "auroc", "kappa"]:
        row[k] = "%+.3f [%+.3f, %+.3f]" % (full_a[k] - full_b[k], lo[k], hi[k])
    t_rows.append(row)
print(pd.DataFrame(t_rows).to_string(index=False))

seed_tab.to_csv("results/ft_per_seed.csv", index=False)
pd.DataFrame(t_rows).to_csv("results/ft_vs_tfidf.csv", index=False)
print("\nsaved -> results/ft_per_seed.csv, results/ft_vs_tfidf.csv")
