"""Shared pieces: data loading, the fixed repo folds, and the metrics."""
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score, roc_auc_score

# Fixed BEFORE looking at any result: 4 folds grouped by repository.
# Django is 38% of the data, so it is a fold by itself.
FOLDS = {
    "django": ["django/django"],
    "sympy+small": ["sympy/sympy", "psf/requests", "mwaskom/seaborn", "pallets/flask"],
    "sklearn+pytest+xarray": [
        "scikit-learn/scikit-learn", "pytest-dev/pytest", "pydata/xarray",
    ],
    "sphinx+mpl+astropy+pylint": [
        "sphinx-doc/sphinx", "matplotlib/matplotlib", "astropy/astropy", "pylint-dev/pylint",
    ],
}


def load(path="data/dataset.csv"):
    """Read the dataset and add a 'fold' column from the repo."""
    df = pd.read_csv(path)
    assert df["problem_statement"].notna().all(), "some issue texts are empty"
    repo_to_fold = {repo: name for name, repos in FOLDS.items() for repo in repos}
    df["fold"] = df["repo"].map(repo_to_fold)
    assert df["fold"].notna().all(), "a repo is missing from FOLDS"
    return df


def metrics(y, pred, score):
    """y: true 0/1, pred: predicted 0/1, score: probability of class 1."""
    return {
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "auroc": roc_auc_score(y, score),
        "kappa": cohen_kappa_score(y, pred),
        "recall_bounce": recall_score(y, pred, pos_label=1, zero_division=0),
    }


def bootstrap_ci(y, pred, score, n_boot=1000, seed=0):
    """95% interval: resample the instances with replacement n_boot times."""
    rng = np.random.default_rng(seed)
    y, pred, score = np.asarray(y), np.asarray(pred), np.asarray(score)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if len(set(y[idx])) < 2:  # AUROC needs both classes
            continue
        rows.append(metrics(y[idx], pred[idx], score[idx]))
    boot = pd.DataFrame(rows)
    return boot.quantile(0.025), boot.quantile(0.975)
