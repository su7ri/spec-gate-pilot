"""Step 3a: how many tokens do the issues have? (decides max_len for the encoder)"""
import numpy as np
from transformers import AutoTokenizer

from common import load

df = load()
tok = AutoTokenizer.from_pretrained("distilroberta-base")

# Tokenize everything WITHOUT truncation, just to count the tokens.
ids = tok(df["problem_statement"].tolist(), truncation=False)["input_ids"]
n_tokens = np.array([len(x) for x in ids])  # includes the 2 special tokens

print("issues:", len(n_tokens))
print("tokens per issue: median %d | 75%% %d | 90%% %d | 95%% %d | 99%% %d | max %d" % (
    np.median(n_tokens), *np.percentile(n_tokens, [75, 90, 95, 99]), n_tokens.max()))
for limit in (128, 256, 384, 512):
    print("longer than %3d tokens (would be cut): %5.1f%%" % (limit, 100 * (n_tokens > limit).mean()))
