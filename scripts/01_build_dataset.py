"""Step 1: join OpenAI's SWE-bench annotations (labels) with the issue texts."""
import sys
import zipfile

import pandas as pd
from datasets import load_dataset

zip_path, out_path = sys.argv[1], sys.argv[2]

# 1) Labels: read one CSV straight from the zip (nothing is extracted to disk).
with zipfile.ZipFile(zip_path) as z:
    with z.open("ensembled_annotations_public.csv") as f:
        labels = pd.read_csv(f)
labels = labels[["instance_id", "underspecified"]].copy()
labels["bounce"] = (labels["underspecified"] >= 2).astype(int)  # severity 2 or 3
labels["repo"] = (
    labels["instance_id"].str.rsplit("-", n=1).str[0].str.replace("__", "/", regex=False)
)

# 2) Issue texts: SWE-bench test split from Hugging Face (needs internet).
swe = load_dataset("princeton-nlp/SWE-bench", split="test").to_pandas()
swe = swe[["instance_id", "repo", "problem_statement"]]
swe = swe.rename(columns={"repo": "repo_swebench"})

# 3) Join on instance_id; validate="one_to_one" fails loudly on duplicate ids.
df = labels.merge(swe, on="instance_id", how="left", validate="one_to_one")

# 4) Sanity checks, printed so we can see them (never silently dropped).
missing = df["problem_statement"].isna()
print("label rows:", len(labels), "| SWE-bench test rows:", len(swe))
print("labels without issue text:", int(missing.sum()))
if missing.any():
    print("  first missing ids:", df.loc[missing, "instance_id"].head(10).tolist())
df = df[~missing].copy()
print("repo name mismatches (our parse vs SWE-bench):", int((df["repo"] != df["repo_swebench"]).sum()))
print("empty texts:", int((df["problem_statement"].str.strip() == "").sum()))
print("rows kept:", len(df), "| bounce rate: %.4f" % df["bounce"].mean())
words = df["problem_statement"].str.split().str.len()
print("issue length in words:")
print(words.describe(percentiles=[0.5, 0.9, 0.99]).round(0).to_string())

df.drop(columns=["repo_swebench"]).to_csv(out_path, index=False)
print("saved ->", out_path)
