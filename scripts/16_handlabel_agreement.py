import numpy as np, pandas as pd

C = ["error_info", "expected_behaviour", "implementation_details", "external_references", "reproduction_steps", "version_environment"]
a = pd.read_csv("data/handlabel_author_blind.csv").set_index("item")[C].sort_index()  # author, labelled blind
b = pd.read_csv("data/handlabel_claude.csv").set_index("item")[C].sort_index()       # Claude (an LLM)
assert list(a.index) == list(b.index) and len(a) == 20


def kappa(x, y):
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (np.mean(x == y) - pe) / (1 - pe)


def row(name, x, y):
    return {"category": name, "decisions": len(x), "agree": int((x == y).sum()), "kappa": kappa(x, y), "author_yes": int(x.sum()), "claude_yes": int(y.sum())}


rows = [row(c, a[c].to_numpy(), b[c].to_numpy()) for c in C] + [row("ALL", a.to_numpy().ravel(), b.to_numpy().ravel())]
out = pd.DataFrame(rows)
print(out.round(3).to_string(index=False))
print("\nDisagreements (item, category): author vs Claude")
for i in a.index:
    for c in C:
        if a.loc[i, c] != b.loc[i, c]:
            print("  %s %-24s author %d, Claude %d" % (i, c, a.loc[i, c], b.loc[i, c]))
out.round(4).to_csv("results/handlabel_agreement.csv", index=False)
print("\nsaved results/handlabel_agreement.csv (counts only, no texts)")
