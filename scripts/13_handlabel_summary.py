"""Step 13: DESCRIPTIVE summary of the 20 labelled issues. n = 20, so no tests and no p-values, only counts.

Usage: python scripts/13_handlabel_summary.py [labels.csv]   (default data/handlabel_template.csv)
Reads the 0/1 category labels (columns item + 6 categories), data/handlabel_key.csv (the hidden human labels),
results/oof_baselines.csv (TF-IDF out-of-fold score) and results/llm/<model>.jsonl (the LLM rating).
Sends nothing anywhere and costs nothing. Run it only AFTER you have labelled all 20 items.
"""
import json
import sys

import pandas as pd

MODEL = "claude-haiku-5-5"
CATS = ["error_info", "expected_behaviour", "implementation_details", "external_references", "reproduction_steps", "version_environment"]

LABELS = sys.argv[1] if len(sys.argv) > 1 else "data/handlabel_template.csv"
print("category labels read from:", LABELS, "(who made them must be stated in the report)\n")
lab = pd.read_csv(LABELS)
key = pd.read_csv("data/handlabel_key.csv")
assert len(lab) == 20 and lab["item"].is_unique, "expected 20 distinct items"
for c in CATS:
    assert lab[c].isin([0, 1]).all(), "column %s must contain only 0 or 1 (no blanks)" % c
d = lab.merge(key, on="item", validate="one_to_one")

base = pd.read_csv("results/oof_baselines.csv").set_index("instance_id")
with open("results/llm/%s.jsonl" % MODEL) as f:
    led = pd.DataFrame([json.loads(line) for line in f]).drop_duplicates("instance_id", keep="last").set_index("instance_id")
d["tfidf_score"] = base.loc[d["instance_id"], "score_tfidf_lr"].to_numpy()
d["llm_rating"] = led.loc[d["instance_id"], "rating"].to_numpy()
d["n_cats"] = d[CATS].sum(axis=1)
d["group"] = d["bounce"].map({0: "fine (human 0 or 1)", 1: "bounce (human 2 or 3)"})

print("Counts only; 10 items per group, 5 per human label. With n = 20 these are descriptions, not findings.\n")
print("How many items have each category (labels from the file named above):")
tab = d.groupby("group")[CATS].sum().T
tab["all 20"] = d[CATS].sum()
print(tab.to_string())
print("\nBy human label (5 items each):")
print(d.groupby("underspecified")[CATS].sum().T.to_string())
print("\nNumber of categories present per item (0 to 6): mean by group")
print(d.groupby("group")["n_cats"].agg(["mean", "min", "max"]).round(2).to_string())

print("\nItem table (human label, LLM rating, TF-IDF out-of-fold score, categories present):")
d["present"] = d[CATS].apply(lambda r: ",".join(c.split("_")[0] for c in CATS if r[c] == 1) or "-", axis=1)
out = d.sort_values(["underspecified", "item"])[["item", "repo", "words", "underspecified", "llm_rating", "tfidf_score", "n_cats", "present"]]
print(out.round(2).to_string(index=False))
print("\n(present: error, expected, implementation, external, reproduction, version)")
print("TF-IDF score is the out-of-fold probability of 'bounce'; the TF-IDF threshold is 0.5.")

out.drop(columns=["repo"]).to_csv("results/handlabel_summary.csv", index=False)
print("saved results/handlabel_summary.csv (ids and labels only, no issue texts)")
