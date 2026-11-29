"""Step 17: four checks added AFTER two outside reviews of the report (post-hoc).

Nothing is retrained, no API is called, no earlier number changes. Aggregates only: the per-issue
files stay in the git-ignored folders.

Usage (repo root, venv active):
    python scripts/17_review_checks.py <path to the OpenAI annotation zip> | tee results/review_checks_log.txt

A  Precision and share flagged for every model, from the SAME predictions as Table 1.
B  Majority-rule label (at least 2 of the 3 annotators rate 2 or 3) instead of "at least one":
   positive rate, and the AUROC / precision / recall of the fixed predictions against each rule.
C  Fine-tune versus TF-IDF on issues that the encoder sees in full (<= 512 tokens) and issues it cuts.
D  Agent outcomes with a coverage-aware denominator (an issue that a system never ran is not a failure).
"""
import glob
import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ZIP = sys.argv[1]
N_BOOT = 1000
os.makedirs("results", exist_ok=True)

# ---------------------------------------------------------------- inputs (same files as scripts 05 and 11)
base = pd.read_csv("results/oof_baselines.csv").set_index("instance_id")
ids = base.index
y = base["bounce"].to_numpy()
ft = {}
for seed in (0, 1, 2):
    d = pd.concat([pd.read_csv("results/ft/distilroberta_fold%d_seed%d.csv" % (f, seed)) for f in range(4)])
    d = d.set_index("instance_id").loc[ids]
    assert (d["bounce"].to_numpy() == y).all(), "labels differ between files"
    ft[seed] = d
ens_score = np.mean([ft[s]["score"].to_numpy() for s in ft], axis=0)
ens_pred = (ens_score >= 0.5).astype(int)  # same rule as scripts 05 (threshold 0.5 on the averaged probability)

led = pd.DataFrame([json.loads(line) for line in open("results/llm/claude-haiku-5-5.jsonl")])
led = led.drop_duplicates("instance_id", keep="last").set_index("instance_id")
rating = led["rating"].reindex(ids)
assert rating.notna().all(), "some issues have no Haiku rating"
rating = rating.to_numpy().astype(int)

MODELS = {  # name -> (0/1 prediction, score)
    "length_only": (base["pred_length_only"].to_numpy(), base["score_length_only"].to_numpy()),
    "tfidf_lr": (base["pred_tfidf_lr"].to_numpy(), base["score_tfidf_lr"].to_numpy()),
    "finetune seed 0": (ft[0]["pred"].to_numpy(), ft[0]["score"].to_numpy()),
    "finetune seed 1": (ft[1]["pred"].to_numpy(), ft[1]["score"].to_numpy()),
    "finetune seed 2": (ft[2]["pred"].to_numpy(), ft[2]["score"].to_numpy()),
    "finetune 3-seed ensemble": (ens_pred, ens_score),
    "haiku primary (rating>=2)": ((rating >= 2).astype(int), rating.astype(float)),
    "haiku post-hoc (rating>=1)": ((rating >= 1).astype(int), rating.astype(float)),
}
rng = np.random.default_rng(0)
BOOT = [rng.integers(0, len(y), len(y)) for _ in range(N_BOOT)]  # the same resamples everywhere


def auroc_ci(yy, ss, boot):
    pt = roc_auc_score(yy, ss)
    v = [roc_auc_score(yy[i], ss[i]) for i in boot if len(set(yy[i])) == 2]
    return pt, np.quantile(v, 0.025), np.quantile(v, 0.975)


# ---------------------------------------------------------------- A
print("=" * 78)
print("A. Precision and share flagged (pooled over the 4 held-out folds; true share %.3f, n=%d)" % (y.mean(), len(y)))
rows = []
for name, (p, s) in MODELS.items():
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    rows.append({"model": name, "flagged_share": p.mean(), "precision": precision_score(y, p, zero_division=0),
                 "recall": recall_score(y, p, zero_division=0), "f1_bounce": f1_score(y, p, zero_division=0),
                 "tp": tp, "fp": fp, "fn": fn, "tn": tn})
A = pd.DataFrame(rows)
print(A.round(3).to_string(index=False))
A.round(4).to_csv("results/review_precision_flagged.csv", index=False)
print("(precision = share of the flagged issues that the annotators rated 2 or 3; the true share is the 'no skill' level)")

# ---------------------------------------------------------------- B
print("\n" + "=" * 78)
print("B. Majority-rule label. POST-HOC; nothing retrained; the scores and predictions are the ones above.")
with zipfile.ZipFile(ZIP) as z:
    raw = pd.read_csv(z.open("samples_with_3_annotations_public.csv"), usecols=["instance_id", "underspecified"])
raw = raw.dropna(subset=["underspecified"])
cnt = raw.groupby("instance_id").size()
raw = raw[raw["instance_id"].isin(cnt[cnt == 3].index)]
r3 = raw.assign(k=raw.groupby("instance_id").cumcount()).pivot(index="instance_id", columns="k", values="underspecified")
n_yes = (r3 >= 2).sum(axis=1)
keep = ids.isin(n_yes.index)
print("issues with three ratings that are also in the study: %d of %d" % (keep.sum(), len(ids)))
ny = n_yes.reindex(ids[keep]).to_numpy()
yk = y[keep]
mism = int(((ny >= 1).astype(int) != yk).sum())
print("check: 'at least 1 of 3' equals the study label for all of them? mismatches = %d" % mism)
boot_k = [rng.integers(0, keep.sum(), keep.sum()) for _ in range(N_BOOT)]
rules = [("at least 1 of 3 (the study's label)", 1), ("at least 2 of 3 (majority)", 2), ("3 of 3 (unanimous)", 3)]
rowsB = []
for rname, k in rules:
    yr = (ny >= k).astype(int)
    print("\nRule: %s | positives %d of %d (%.1f%%)" % (rname, yr.sum(), len(yr), 100 * yr.mean()))
    print("  %-28s %-26s %-9s %-9s %s" % ("model", "AUROC [95% interval]", "flagged", "precision", "recall"))
    for name in ["length_only", "tfidf_lr", "finetune 3-seed ensemble", "haiku primary (rating>=2)"]:
        p, s = MODELS[name][0][keep], MODELS[name][1][keep]
        a, lo, hi = auroc_ci(yr, s, boot_k)
        prec, rec = precision_score(yr, p, zero_division=0), recall_score(yr, p, zero_division=0)
        print("  %-28s %.3f [%.3f, %.3f]        %.3f     %.3f     %.3f" % (name, a, lo, hi, p.mean(), prec, rec))
        rowsB.append({"rule": rname, "positives": int(yr.sum()), "n": len(yr), "model": name, "auroc": a, "auroc_lo": lo,
                      "auroc_hi": hi, "flagged_share": p.mean(), "precision": prec, "recall": rec})
pd.DataFrame(rowsB).round(4).to_csv("results/review_majority_rule.csv", index=False)
print("\n(Thresholded precision/recall use predictions made for the 'at least 1' label, so a stricter rule is expected to")
print(" lower precision. AUROC does not depend on the threshold. Intervals resample issues, not repositories.)")

# ---------------------------------------------------------------- C
print("\n" + "=" * 78)
print("C. Issues the encoder sees in full (<= 512 tokens) versus issues it cuts (> 512). Descriptive; long and short")
print("   issues also differ in other ways, so this does not isolate the effect of truncation.")
try:
    from transformers import AutoTokenizer
    text = pd.read_csv("data/dataset.csv", usecols=["instance_id", "problem_statement"]).set_index("instance_id").loc[ids, "problem_statement"]
    tok = AutoTokenizer.from_pretrained("distilroberta-base")
    n_tok = np.array([len(x) for x in tok(text.tolist(), truncation=False)["input_ids"]])
    rowsC = []
    for gname, g in [("<= 512 tokens (seen in full)", n_tok <= 512), ("> 512 tokens (cut)", n_tok > 512)]:
        yg = y[g]
        idx_g = np.where(g)[0]
        bt = [rng.integers(0, len(idx_g), len(idx_g)) for _ in range(N_BOOT)]
        out = {"group": gname, "n": int(g.sum()), "true_share": yg.mean()}
        sc_t, sc_f = MODELS["tfidf_lr"][1][g], MODELS["finetune 3-seed ensemble"][1][g]
        for tag, (p, s) in {"tfidf": MODELS["tfidf_lr"], "ft_ens": MODELS["finetune 3-seed ensemble"]}.items():
            p, s = p[g], s[g]
            out[tag + "_auroc"] = roc_auc_score(yg, s)
            out[tag + "_macro_f1"] = f1_score(yg, p, average="macro", zero_division=0)
            out[tag + "_flagged"] = p.mean()
        diffs = [roc_auc_score(yg[i], sc_f[i]) - roc_auc_score(yg[i], sc_t[i]) for i in bt if len(set(yg[i])) == 2]
        out["auroc_ft_minus_tfidf"] = out["ft_ens_auroc"] - out["tfidf_auroc"]
        out["diff_lo"], out["diff_hi"] = np.quantile(diffs, 0.025), np.quantile(diffs, 0.975)
        rowsC.append(out)
    C = pd.DataFrame(rowsC)
    print(C.round(3).to_string(index=False))
    C.round(4).to_csv("results/review_truncation_split.csv", index=False)
except ImportError:
    print("transformers is not installed here; C skipped")

# ---------------------------------------------------------------- D
print("\n" + "=" * 78)
print("D. Agent outcomes: what does 'not resolved' mean? (script 15 counts every issue that is not listed as resolved)")
lab = pd.read_csv("data/dataset.csv", usecols=["instance_id", "underspecified"]).set_index("instance_id").loc[ids, "underspecified"].to_numpy()
names, R, full = [], {}, {}
for p in sorted(glob.glob("data/agents/*.json")):
    j = json.load(open(p))
    name = os.path.basename(p)[:-5]
    names.append(name)
    res = set(j["resolved"])
    col = ids.isin(res).astype(float)
    if "generated" in j:  # the file lists every status, so an issue with NO status was never run or never reported
        status = set()
        for v in j.values():
            if isinstance(v, list):
                status |= set(x for x in v if isinstance(x, str))
        full[name] = status
        col = np.where(ids.isin(status), col, np.nan)
    R[name] = col
R = pd.DataFrame(R, index=ids)[names]
print("%d systems: %d files list every status (generated, applied, resolved, ...); %d list only resolved (+ no_generation, no_logs)" % (
    len(names), len(full), len(names) - len(full)))
print("\nAnnotated issues with NO status at all, per system that lists every status (counted as 'not resolved' by script 15):")
miss = R[list(full)].isna().sum()
print(miss[miss > 0].to_string() if (miss > 0).any() else "  none")
print("systems with no missing issue: %d of %d" % ((miss == 0).sum(), len(full)))
any_missing = R.isna().any(axis=1)
print("annotated issues with at least one missing status: %d of %d (%.1f%%)" % (any_missing.sum(), len(R), 100 * any_missing.mean()))

old_share = R.fillna(0).mean(axis=1).to_numpy()  # what script 15 computed
new_share = R.mean(axis=1).to_numpy()  # mean over the systems that have a status for the issue
assert not np.isnan(new_share).any()


def rho_ci(x, z, boot):
    v = [spearmanr(x[i], z[i])[0] for i in boot]
    return spearmanr(x, z)[0], np.quantile(v, 0.025), np.quantile(v, 0.975)


print("\nSpearman rho, human label vs share of systems that resolved the issue:")
rD = [("script 15 (missing counted as not resolved)", old_share, np.ones(len(R), bool)),
      ("coverage-aware (mean over systems that have a status)", new_share, np.ones(len(R), bool)),
      ("only issues with a status in every system", new_share, ~any_missing.to_numpy())]
rowsD = []
for tag, sh, m in rD:
    idx = np.where(m)[0]
    bt = [rng.integers(0, len(idx), len(idx)) for _ in range(N_BOOT)]
    rho, lo, hi = rho_ci(lab[m], sh[m], bt)
    print("  %-56s n=%-5d rho %.3f [%.3f, %.3f]" % (tag, m.sum(), rho, lo, hi))
    rowsD.append({"variant": tag, "n": int(m.sum()), "rho": rho, "lo": lo, "hi": hi})
print("\nMean coverage-aware share by human label 0/1/2/3:", {int(k): round(float(new_share[lab == k].mean()), 3) for k in (0, 1, 2, 3)})

fine, bounce = lab <= 1, lab >= 2
diff = R[fine].mean() - R[bounce].mean()  # column means skip NaN
print("systems with a higher resolve rate on fine (0-1) than on bounce (2-3) issues, coverage-aware: %d of %d" % ((diff > 0).sum(), len(diff)))
pd.DataFrame(rowsD).round(4).to_csv("results/review_agent_coverage.csv", index=False)
print("\nsaved results/review_precision_flagged.csv, review_majority_rule.csv, review_truncation_split.csv, review_agent_coverage.csv")
