# Fine-tunes DistilBERT on 1.2k, 5k, 20k and 50k NLBSE'23 issues, with the same settings as in nlbse24 (run: python -m models.transformer).

import argparse
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.utils import logging as hf_logging

from src.common import PRED_DIR, SCORES_DIR, SEED, SIZES, load_test, load_train

# Same training settings as the NLBSE'24 DistilBERT: max 512 tokens, 3 epochs, batch 16, learning rate 2e-5, 3 seeds.
MODEL = "distilbert-base-uncased"
MAX_LEN = 512
EPOCHS = 3
BATCH_SIZE = 16
LR = 2e-5
WARMUP = 0.1
WEIGHT_DECAY = 0.01
SEEDS = [SEED, SEED + 1, SEED + 2]

# Use the GPU if there is one.
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
# Results files (each finished run is added to them).
OUT = os.path.join(SCORES_DIR, "transformer_distilbert.csv")
PRED_OUT = os.path.join(PRED_DIR, "transformer_distilbert.csv")

# Hide library warnings and progress bars.
hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


# Fix all random seeds so a run can be repeated.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Turn texts into tokens the model can read (long issues are cut at 512 tokens).
def encode(tok, texts, labels=None):
    enc = tok(list(texts), truncation=True, max_length=MAX_LEN)
    items = [{k: enc[k][i] for k in enc} for i in range(len(texts))]
    if labels is not None:
        for item, y in zip(items, labels):
            item["labels"] = y
    return items


# Pad each batch so all texts have the same length.
def collate(tok):
    return lambda batch: tok.pad(batch, return_tensors="pt")


# Fine-tune once on one training set, then test it on the NLBSE'24 test set.
def run_once(tr, te, labels, seed, epochs):
    set_seed(seed)
    lab2id = {l: i for i, l in enumerate(labels)}
    # Load the pre-trained model with 3 output labels.
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=lab2id).to(DEVICE)

    # Prepare the training and test data in batches.
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(encode(tok, tr.text, tr.label.map(lab2id)), batch_size=BATCH_SIZE,
                          shuffle=True, generator=g, collate_fn=collate(tok))
    test_dl = DataLoader(encode(tok, te.text), batch_size=64, collate_fn=collate(tok))

    # Optimiser and learning-rate schedule.
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    steps = epochs * len(train_dl)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * steps), steps)

    # Training loop.
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        for batch in train_dl:
            loss = model(**{k: v.to(DEVICE) for k, v in batch.items()}).loss
            loss.backward()
            opt.step()
            sched.step()
            opt.zero_grad()
    train_time = time.perf_counter() - t0

    # Predict the test issues and keep the probabilities.
    t0 = time.perf_counter()
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in test_dl:
            logits = model(**{k: v.to(DEVICE) for k, v in batch.items()}).logits
            probs.append(torch.softmax(logits, -1).cpu())
    probs = torch.cat(probs).numpy()
    predict_ms = (time.perf_counter() - t0) / len(te) * 1000
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    # Save every prediction with its probabilities.
    preds = pd.DataFrame(probs, columns=[f"p_{l}" for l in labels])
    preds.insert(0, "pred", [labels[i] for i in probs.argmax(1)])
    preds.insert(0, "label", te.label.values)
    preds.insert(0, "repo", te.repo.values)

    # Scores for each test project.
    rows = [{"repo": r,
             "macro_f1": f1_score(g.label, g.pred, average="macro"),
             "accuracy": accuracy_score(g.label, g.pred),
             "train_time_s": train_time,
             "predict_ms_per_issue": predict_ms,
             "model_size_mb": size_mb} for r, g in preds.groupby("repo")]
    return rows, preds


# Run every seed and training size, skipping runs already saved (so a stopped run can carry on).
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1,200 issues, 1 epoch, 1 seed; saves nothing")
    args = ap.parse_args()

    test = load_test()
    labels = sorted(test.label.unique())
    print(f"Model: {MODEL} | device: {DEVICE}")

    # --quick: a short check with 1,200 issues and 1 epoch.
    if args.quick:
        rows, _ = run_once(load_train(SIZES[0]), test, labels, SEED, epochs=1)
        f1 = np.mean([r["macro_f1"] for r in rows])
        print(f"[quick] {SIZES[0]} issues, 1 epoch: macro_f1={f1:.3f}, train {rows[0]['train_time_s']:.0f}s")
        return

    os.makedirs(SCORES_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        done = set(pd.read_csv(OUT)[["train_size", "seed"]].itertuples(index=False, name=None))

    # Full run: 3 seeds x 4 training sizes; each result is saved as soon as it is done.
    for seed in SEEDS:
        for n in SIZES:
            if (n, seed) in done:
                print(f"seed {seed} | {n:>6,} issues | already done, skipping")
                continue
            rows, preds = run_once(load_train(n), test, labels, seed, EPOCHS)
            df = pd.DataFrame([{"model": "DistilBERT", "train_size": n, "seed": seed, **r} for r in rows])
            preds = preds.assign(train_size=n, seed=seed)
            df.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            preds.to_csv(PRED_OUT, mode="a", header=not os.path.exists(PRED_OUT), index=False)
            print(f"seed {seed} | {n:>6,} issues | macro_f1={df.macro_f1.mean():.3f} "
                  f"| train {rows[0]['train_time_s'] / 60:.1f} min", flush=True)

    # Print the average score per training size.
    df = pd.read_csv(OUT)
    print("\nMacro F1 (mean ± std over seeds):")
    per_seed = df.groupby(["train_size", "seed"]).macro_f1.mean()
    print(per_seed.groupby("train_size").agg(["mean", "std", "count"]).round(3))
    print(f"\nSaved to {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
