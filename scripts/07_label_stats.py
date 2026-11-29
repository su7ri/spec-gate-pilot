"""Step 7: how much do the human annotators agree? (the ceiling for any classifier)

Reads the zip directly; nothing is extracted. Usage: python scripts/07_label_stats.py <zip>
"""
import itertools
import sys
import zipfile

import numpy as np
import pandas as pd

with zipfile.ZipFile(sys.argv[1]) as z:
    ens = pd.read_csv(z.open("ensembled_annotations_public.csv"), usecols=["instance_id", "underspecified"])
    raw = pd.read_csv(z.open("samples_with_3_annotations_public.csv"), usecols=["instance_id", "underspecified"])

# 1) Keep only issues with all three ratings present.
raw = raw.dropna(subset=["underspecified"])
counts = raw.groupby("instance_id").size()
raw = raw[raw["instance_id"].isin(counts[counts == 3].index)]
ratings = raw.assign(k=raw.groupby("instance_id").cumcount()).pivot(
    index="instance_id", columns="k", values="underspecified")  # one row per issue, 3 columns (arbitrary order)
r = ratings.to_numpy()
print("issues with 3 ratings:", len(r), "(of", len(ens), ")")

# 2) The label we use is the HIGHEST of the three ratings. Check that this is what the file contains.
check = ens.set_index("instance_id").loc[ratings.index, "underspecified"].to_numpy()
print("ensembled label == max of the 3 ratings for", int((check == r.max(axis=1)).sum()), "of", len(r), "issues")

# 3) Agreement on the binary label "bounce" (rating 2 or 3), for 3 raters.
b = (r >= 2).astype(int)
n_yes = b.sum(axis=1)  # how many of the 3 raters say bounce, per issue
k_raters = 3
p_i = (n_yes * (n_yes - 1) + (k_raters - n_yes) * (k_raters - n_yes - 1)) / (k_raters * (k_raters - 1))
p_bar = p_i.mean()  # observed agreement
p_yes = n_yes.sum() / (len(r) * k_raters)
p_exp = p_yes ** 2 + (1 - p_yes) ** 2  # agreement expected by chance
print("\nFleiss kappa (binary bounce, 3 raters): %.3f" % ((p_bar - p_exp) / (1 - p_exp)))
print("mean pairwise raw agreement: %.3f" % p_bar)
print("all 3 raters agree: %.3f" % np.isin(n_yes, [0, 3]).mean())
print("number of raters saying bounce -> issues:", {int(k): int(v) for k, v in zip(*np.unique(n_yes, return_counts=True))})


# 4) One rater against the HIGHEST of the other two (this mimics how our label is built).
def kappa(a, c):
    po = (a == c).mean()
    pe = sum((a == v).mean() * (c == v).mean() for v in (0, 1))
    return (po - pe) / (1 - pe)


ks = []
for i in range(3):
    others_max = np.delete(r, i, axis=1).max(axis=1)
    ks.append(kappa(b[:, i], (others_max >= 2).astype(int)))
print("\nkappa, one rater vs max of the other two:", [round(float(x), 3) for x in ks], "mean %.3f" % np.mean(ks))
print("exact agreement on the 4-level scale (mean over rater pairs): %.3f" % np.mean(
    [(r[:, i] == r[:, j]).mean() for i, j in itertools.combinations(range(3), 2)]))
print("\n(the order of the 3 columns is arbitrary: there are 93 annotators, so these are not per-person numbers)")
