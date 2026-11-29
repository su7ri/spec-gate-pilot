"""Step 9 (descriptive): which TF-IDF features stay at the top when one repo group is left out of training?

Same baseline, refitted four times (once per training split). No performance number is produced.
"""
import itertools
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common import FOLDS, load

df = load()
TOP = 50
tops = {"bounce": {}, "fine": {}}  # side -> fold -> set of the TOP strongest feature names

for fold in FOLDS:
    train = df[df["fold"] != fold]  # the same training set as in the evaluation of that fold
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    X = vec.fit_transform(train["problem_statement"])
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit(X, train["bounce"])
    names = np.array(vec.get_feature_names_out())
    order = np.argsort(clf.coef_[0])  # from the strongest 'fine' weight to the strongest 'bounce' weight
    tops["bounce"][fold] = set(names[order[::-1][:TOP]])
    tops["fine"][fold] = set(names[order[:TOP]])

for side in ("bounce", "fine"):
    counts = Counter(name for s in tops[side].values() for name in s)
    print("\n=== %s side: features inside the top %d, counted over the 4 training splits ===" % (side.upper(), TOP))
    print("in all 4 splits:", sorted(n for n, c in counts.items() if c == 4))
    print("in exactly 3   :", sorted(n for n, c in counts.items() if c == 3))
    overlaps = [len(tops[side][a] & tops[side][b]) / len(tops[side][a] | tops[side][b])
                for a, b in itertools.combinations(FOLDS, 2)]
    print("mean overlap (Jaccard) of the top-%d sets of two splits: %.2f" % (TOP, np.mean(overlaps)))

print("\nNote: any two training splits share two of their three folds, so some overlap is expected.")
