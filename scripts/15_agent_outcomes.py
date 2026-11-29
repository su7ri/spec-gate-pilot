import json, os, subprocess
import numpy as np, pandas as pd
from scipy.stats import spearmanr

COMMIT = "40f164d5b8f1d249bf95a6df8b74b577fd8e519d"  # pinned state of github.com/SWE-bench/experiments
SYSTEMS = """20231010_rag_claude2 20231010_rag_gpt35 20231010_rag_swellama13b 20231010_rag_swellama7b
20240402_rag_claude3opus 20240402_rag_gpt4 20240402_sweagent_claude3opus 20240402_sweagent_gpt4
20240509_amazon-q-developer-agent-20240430-dev 20240615_appmap-navie_gpt4o 20240617_factory_code_droid
20240620_sweagent_claude3.5sonnet 20240628_autocoderover-v20240620 20240721_amazon-q-developer-agent-20240719-dev
20240728_sweagent_gpt4o 20240820_honeycomb 20241103_OpenHands-CodeAct-2.1-sonnet-20241022
20241121_autocoderover-v2.0-claude-3-5-sonnet-20241022 20250131_amazon-q-developer-agent-20241202-dev
20250227_sweagent-claude-3-7-20250219 20250522_amazon-q-developer-agent-20250405-dev 20250605_atlassian-rovo-dev
20251027_salesforce_SAGE 20251219_sonar-foundation-agent_claude-opus-4-5""".split()
URL = "https://raw.githubusercontent.com/SWE-bench/experiments/%s/evaluation/test/%s/results/results.json"

os.makedirs("data/agents", exist_ok=True)
resolved = {}
for s in SYSTEMS:
    path = "data/agents/%s.json" % s
    if not os.path.exists(path):
        subprocess.run(["curl", "-sSfL", "-o", path, URL % (COMMIT, s)], check=True)
    resolved[s] = set(json.load(open(path))["resolved"])

d = pd.read_csv("data/dataset.csv", usecols=["instance_id", "underspecified"])
d["bounce"] = (d["underspecified"] >= 2).astype(int)
d["repo"] = d["instance_id"].str.rsplit("-", n=1).str[0].str.replace("__", "/")
M = pd.DataFrame({s: d["instance_id"].isin(resolved[s]) for s in SYSTEMS}).astype(int)
d["share"] = M.mean(axis=1)  # share of the 24 systems that resolved this issue
print("%d systems, %d annotated issues; resolve rate per system from %.3f to %.3f" % (len(SYSTEMS), len(d), M.mean().min(), M.mean().max()))

def rho_ci(x, y):
    rng = np.random.default_rng(0)
    b = [spearmanr(x[i], y[i])[0] for i in (rng.integers(0, len(x), len(x)) for _ in range(1000))]
    return spearmanr(x, y)[0], np.quantile(b, 0.025), np.quantile(b, 0.975)

print("\nBy human label (0 = well specified ... 3): share of systems that resolve the issue")
lv = d.groupby("underspecified")["share"].agg(n="size", mean_share="mean", resolved_by_none=lambda x: (x == 0).mean())
print(lv.round(3).to_string())
r = rho_ci(d["underspecified"].to_numpy(), d["share"].to_numpy())
print("Spearman rho (human label vs share resolved) %.3f [%.3f, %.3f]  (negative = underspecified issues are resolved less)" % r)

print("\nPer system: resolve rate on fine (human 0 or 1) vs bounce (human 2 or 3) issues")
ps = pd.DataFrame({"fine": M[d.bounce == 0].mean(), "bounce": M[d.bounce == 1].mean()})
ps["diff"] = ps["fine"] - ps["bounce"]
print(ps.round(3).to_string())
print("systems with a higher rate on fine issues: %d of %d" % ((ps["diff"] > 0).sum(), len(ps)))

print("\nWithin repository (repos with at least 50 issues): Spearman rho human label vs share resolved")
for repo, g in d.groupby("repo"):
    if len(g) >= 50:
        print("  %-28s n=%-4d rho %.3f" % (repo, len(g), spearmanr(g["underspecified"], g["share"])[0]))

print("\nDo the model scores track agent failure? Spearman rho with share resolved")
sc = pd.read_csv("results/oof_baselines.csv").set_index("instance_id")["score_tfidf_lr"]
hk = pd.DataFrame([json.loads(l) for l in open("results/llm/claude-haiku-5-5.jsonl")]).drop_duplicates("instance_id", keep="last").set_index("instance_id")["rating"]
for name, s in [("TF-IDF out-of-fold score", sc), ("Haiku rating", hk)]:
    x = d["instance_id"].map(s)
    k = x.notna().to_numpy()
    print("  %-26s rho %.3f [%.3f, %.3f]  (n=%d)" % ((name,) + rho_ci(x[k].to_numpy(), d["share"][k].to_numpy()) + (k.sum(),)))

lv.round(4).to_csv("results/agent_outcomes_by_label.csv")
ps.round(4).to_csv("results/agent_outcomes_by_system.csv")
print("\nsaved results/agent_outcomes_by_label.csv and results/agent_outcomes_by_system.csv (no per-issue rows)")
