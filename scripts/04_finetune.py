"""Step 4: fine-tune a small encoder on issue texts. One run = one held-out fold + one seed.

Plain PyTorch loop (no Trainer), so every line is visible.
Hyper-parameters are fixed in advance and are NOT tuned on the held-out repos.
"""
import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import FOLDS, load, metrics

parser = argparse.ArgumentParser()
parser.add_argument("--fold", type=int, required=True, help="0..3, index into FOLDS")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--model", default="distilroberta-base")
parser.add_argument("--epochs", type=int, default=4)
parser.add_argument("--lr", type=float, default=2e-5)
parser.add_argument("--batch_size", type=int, default=16)
parser.add_argument("--max_len", type=int, default=512)
parser.add_argument("--limit", type=int, default=0, help="smoke test: use only N train and N test issues")
parser.add_argument("--tag", default="distilroberta")
args = parser.parse_args()

# 1) Seeds: the same seed gives (nearly) the same run. MPS is not 100% deterministic.
random.seed(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
rng = np.random.default_rng(args.seed)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# 2) Train on three folds, test on the held-out fold (a group of repos never seen in training).
df = load()
fold_name = list(FOLDS)[args.fold]
is_test = (df["fold"] == fold_name).to_numpy()
train_df, test_df = df[~is_test], df[is_test]
if args.limit:
    train_df = train_df.sample(n=args.limit, random_state=args.seed)
    test_df = test_df.sample(n=args.limit, random_state=args.seed)
print("device:", device, "| held-out fold:", fold_name, "| train n=%d test n=%d" % (len(train_df), len(test_df)))

train_texts = train_df["problem_statement"].tolist()
train_y = train_df["bounce"].to_numpy()

# 3) Model: pre-trained encoder + a new, randomly initialised 2-class output layer.
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(device)

# 4) Loss: class weights make the 38% bounce class count as much as the rest (like the baselines).
n0, n1 = (train_y == 0).sum(), (train_y == 1).sum()
class_w = torch.tensor([len(train_y) / (2 * n0), len(train_y) / (2 * n1)], dtype=torch.float32).to(device)
loss_fn = nn.CrossEntropyLoss(weight=class_w)

# 5) Optimiser and learning-rate schedule: 10% linear warm-up, then linear decay to 0.
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps_per_epoch = int(np.ceil(len(train_texts) / args.batch_size))
total_steps = steps_per_epoch * args.epochs
warmup_steps = max(1, int(0.1 * total_steps))


def lr_factor(step):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    return max(0.0, (total_steps - step) / (total_steps - warmup_steps))


sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)


def encode(texts):
    """Texts -> padded tensors on the device. Texts longer than max_len are cut at the end."""
    return tok(texts, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(device)


# 6) Training loop.
t0 = time.time()
for epoch in range(args.epochs):
    model.train()
    order = rng.permutation(len(train_texts))  # new shuffle every epoch
    epoch_loss = 0.0
    for start in range(0, len(order), args.batch_size):
        idx = order[start:start + args.batch_size]
        batch = encode([train_texts[i] for i in idx])
        labels = torch.tensor(train_y[idx], dtype=torch.long).to(device)

        logits = model(**batch).logits  # shape (batch, 2)
        loss = loss_fn(logits, labels)
        loss.backward()  # gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # stops rare huge updates
        opt.step()  # update the weights
        sched.step()  # update the learning rate
        opt.zero_grad()  # clear gradients for the next batch
        epoch_loss += loss.item() * len(idx)
    print("epoch %d/%d | mean train loss %.4f | elapsed %.0fs (%.2fs per step)" % (
        epoch + 1, args.epochs, epoch_loss / len(order), time.time() - t0,
        (time.time() - t0) / ((epoch + 1) * steps_per_epoch)))

# 7) Predict the held-out fold.
model.eval()
test_texts = test_df["problem_statement"].tolist()
scores = []
with torch.no_grad():  # no gradients needed at test time
    for start in range(0, len(test_texts), 32):
        logits = model(**encode(test_texts[start:start + 32])).logits
        scores.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())  # probability of "bounce"
scores = np.concatenate(scores)
pred = (scores >= 0.5).astype(int)

out = test_df[["instance_id", "repo", "fold", "bounce"]].copy()
out["seed"] = args.seed
out["score"] = scores
out["pred"] = pred
os.makedirs("results/ft", exist_ok=True)
path = "results/ft/%s_fold%d_seed%d.csv" % (args.tag, args.fold, args.seed)
out.to_csv(path, index=False)

y_test = test_df["bounce"].to_numpy()
try:
    print("held-out metrics:", {k: round(v, 3) for k, v in metrics(y_test, pred, scores).items()})
except ValueError:
    print("held-out metrics: only one class in this test sample")
print("predicted bounce rate: %.3f | saved -> %s | total %.0fs" % (pred.mean(), path, time.time() - t0))
