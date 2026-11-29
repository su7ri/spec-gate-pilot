"""Step 14: four-level agreement, human label (0-3) vs LLM rating (0-3). Added AFTER seeing the literature (not pre-specified). Free, no API call."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

MODEL = sys.argv[1] if len(sys.argv) > 1 else "claude-haiku-5-5"
hum = pd.read_csv("data/dataset.csv", usecols=["instance_id", "underspecified"]).set_index("instance_id")["underspecified"]
led = pd.DataFrame([json.loads(line) for line in open("results/llm/%s.jsonl" % MODEL)])
led = led.drop_duplicates("instance_id", keep="last").set_index("instance_id")["rating"].dropna()
ids = led.index.intersection(hum.index)
h, r = hum.loc[ids].astype(int).to_numpy(), led.loc[ids].astype(int).to_numpy()
print("model %s | issues with a rating and a human label: %d" % (MODEL, len(ids)))


def stats(h, r):
    lv = [0, 1, 2, 3]
    return {"raw_agreement": float(np.mean(h == r)),
            "kappa_4level": cohen_kappa_score(h, r, labels=lv),
            "spearman_rho": spearmanr(h, r)[0],
            "kappa_quadratic_weighted (extra)": cohen_kappa_score(h, r, labels=lv, weights="quadratic")}


rng = np.random.default_rng(0)
boot = pd.DataFrame([stats(h[i], r[i]) for i in (rng.integers(0, len(h), len(h)) for _ in range(1000))])
out = pd.DataFrame([{"measure": k, "value": v, "lo": boot[k].quantile(0.025), "hi": boot[k].quantile(0.975)} for k, v in stats(h, r).items()])
print(out.round(3).to_string(index=False))
print("lo/hi = 95% bootstrap interval over issues (optimistic: repos are not resampled).")
out.to_csv("results/llm_fourlevel_%s.csv" % MODEL, index=False)
print("saved results/llm_fourlevel_%s.csv" % MODEL)
