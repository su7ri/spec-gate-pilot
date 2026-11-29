"""Step 8 (descriptive): which words push TF-IDF + logistic regression towards 'bounce'?

This fits the same baseline on ALL 1,699 issues, only to LOOK at the weights.
It is not an evaluation and gives no performance number.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import load

df = load()
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
X = vec.fit_transform(df["problem_statement"])
clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, df["bounce"])

names = np.array(vec.get_feature_names_out())
w = clf.coef_[0]
order = np.argsort(w)
print("Top 25 features pushing towards BOUNCE (weight):")
for i in order[::-1][:25]:
    print("  %-32s %+.2f" % (names[i], w[i]))
print("\nTop 25 features pushing towards FINE (weight):")
for i in order[:25]:
    print("  %-32s %+.2f" % (names[i], w[i]))

# Simple surface facts, to see what a model could pick up without 'understanding' anything.
words = df["problem_statement"].str.split().str.len()
df["length quarter"] = pd.qcut(words, 4, labels=["Q1 shortest", "Q2", "Q3", "Q4 longest"])
print("\nBounce rate by length quarter (words):")
print(df.groupby("length quarter", observed=True)["bounce"].agg(n="size", bounce_rate="mean").round(3).to_string())
for label, pattern in [("contains 'Traceback'", "Traceback"), ("contains a ``` code fence", "```")]:
    has = df["problem_statement"].str.contains(pattern, regex=False)
    print("\n%s: yes n=%d bounce rate %.3f | no n=%d bounce rate %.3f" % (
        label, has.sum(), df.loc[has, "bounce"].mean(), (~has).sum(), df.loc[~has, "bounce"].mean()))
