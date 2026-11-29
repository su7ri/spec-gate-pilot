"""Step 12: pick 20 issues for hand-labelling with the 6 content categories, WITHOUT showing the human or model labels.

Writes (all in data/, which is git-ignored because it holds issue texts):
  data/handlabel_issues.txt     the 20 texts in a shuffled order, with the category definitions at the top
  data/handlabel_template.csv   one row per item; you fill each category with 1 (clearly present) or 0 (not)
  data/handlabel_key.csv        the hidden key (instance id, human label). Do NOT open it until you finished labelling.

Selection (fixed, seed 0): issues with at most 400 words (about 90% of all issues; very long ones would
make labelling too slow), 5 issues for each human label 0, 1, 2, 3. So 10 are 'fine' and 10 are 'bounce'.
"""
import os

import pandas as pd

df = pd.read_csv("data/dataset.csv")
df["words"] = df["problem_statement"].str.split().str.len()
eligible = df[df["words"] <= 400]
print("issues with at most 400 words: %d of %d" % (len(eligible), len(df)))

parts = []
for level in (0, 1, 2, 3):
    pool = eligible[eligible["underspecified"] == level]
    assert len(pool) >= 5, "not enough issues with human label %d" % level
    parts.append(pool.sample(n=5, random_state=0))
sample = pd.concat(parts).sample(frac=1, random_state=1).reset_index(drop=True)  # shuffled order
sample["item"] = ["H%02d" % (i + 1) for i in range(len(sample))]

CATEGORIES = ["error_info", "expected_behaviour", "implementation_details", "external_references", "reproduction_steps", "version_environment"]
HEADER = """HAND-LABELLING: for each item, decide for each of the 6 categories: 1 = clearly present in the issue text, 0 = not.
Judge the TEXT ONLY. Do not look anything else up. Do not open data/handlabel_key.csv until you have finished all 20.
These definitions are my working definitions for this pilot (not copied from a paper); write them in the report as such.

  error_info              the text quotes an error message, a traceback, a warning, or an obviously wrong output
  expected_behaviour      the text says what SHOULD happen instead (the wanted result or behaviour)
  implementation_details  the text names code to change (a file, function, class, line) or suggests how to fix it
  external_references     the text links or refers to something outside itself (another issue or PR, docs, a discussion, a URL)
  reproduction_steps      the text gives steps or a code snippet that make the problem happen
  version_environment     the text gives versions, an operating system, or a setup (e.g. 'Python 3.8', 'Django 3.1')

Fill data/handlabel_template.csv (open it in a text editor, VS Code or Numbers). Use the notes column for anything odd.
Aim for about 3 minutes per item.
"""
os.makedirs("data", exist_ok=True)
with open("data/handlabel_issues.txt", "w") as f:
    f.write(HEADER + "\n")
    for _, r in sample.iterrows():
        f.write("\n" + "=" * 78 + "\n%s | repo: %s | %d words\n" % (r["item"], r["repo"], r["words"]) + "=" * 78 + "\n")
        f.write(r["problem_statement"].strip() + "\n")

pd.DataFrame({"item": sample["item"], **{c: "" for c in CATEGORIES}, "notes": ""}).to_csv("data/handlabel_template.csv", index=False)
sample[["item", "instance_id", "underspecified", "bounce", "repo", "words"]].to_csv("data/handlabel_key.csv", index=False)

print("wrote data/handlabel_issues.txt, data/handlabel_template.csv, data/handlabel_key.csv (the key: do not open yet)")
print("words per item: min %d, median %d, max %d; total about %d words to read" % (
    sample["words"].min(), sample["words"].median(), sample["words"].max(), sample["words"].sum()))
print("repos in the sample:", sample["repo"].nunique())
