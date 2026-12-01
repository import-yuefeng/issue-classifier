# Fine-tunes DistilBERT on the same data, cleaning and setups as the TF-IDF models (run: python -m models.transformer).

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

from src.common import PRED_DIR, SCORES_DIR, SEED, SETUPS, load_data, train_split

# Training settings, fixed before the first run: max 512 tokens, 3 epochs, batch 16, learning rate 2e-5.
MAX_LEN = 512
EPOCHS = 3
BATCH_SIZE = 16
LR = 2e-5
WARMUP = 0.1
WEIGHT_DECAY = 0.01
# Three seeds; we report the average.
SEEDS = [SEED, SEED + 1, SEED + 2]

DISPLAY_NAMES = {"distilbert": "DistilBERT", "bert": "BERT"}

# Use the GPU if there is one.
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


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


# Fine-tune once on one training set, then test it.
def run_once(model_name, tr, te, labels, seed, epochs):
    set_seed(seed)
    lab2id = {l: i for i, l in enumerate(labels)}
    # Load the pre-trained model with 3 output labels.
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id=lab2id).to(DEVICE)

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

    # Pick the most likely label for each issue, and measure the model size.
    pred = [labels[i] for i in probs.argmax(1)]
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6

    # Scores for this run.
    res = {
        "macro_f1": f1_score(te.label, pred, average="macro"),
        "accuracy": accuracy_score(te.label, pred),
        "train_time_s": train_time,
        "predict_ms_per_issue": predict_ms,
        "model_size_mb": size_mb,
    }
    # Save every prediction with its probabilities.
    preds = pd.DataFrame(probs, columns=[f"p_{l}" for l in labels])
    preds.insert(0, "pred", pred)
    preds.insert(0, "label", te.label.values)
    preds.insert(0, "repo", te.repo.values)
    return res, preds


# Run DistilBERT on every seed, setup and test project, then save the results.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="distilbert-base-uncased")
    ap.add_argument("--quick", action="store_true", help="1 split, 1 epoch, 1 seed; saves nothing")
    ap.add_argument("--setups", nargs="+", default=list(SETUPS), choices=SETUPS,
                    help="run only these setups; results for other setups already on disk are kept")
    args = ap.parse_args()

    train, test = load_data()
    labels = sorted(train.label.unique())
    repos = sorted(train.repo.unique())
    short = args.model.split("/")[-1].split("-")[0]
    print(f"Model: {args.model} | device: {DEVICE}")

    # --quick: a 1-minute check on one project only.
    if args.quick:
        r = repos[0]
        res, _ = run_once(args.model, train[train.repo == r], test[test.repo == r], labels, SEED, epochs=1)
        print(f"[quick] within {r}, 1 epoch: " + ", ".join(f"{k}={v:.3f}" for k, v in res.items()))
        return

    # Full run: 3 seeds x 3 setups x 5 test projects.
    rows, all_preds = [], []
    for seed in SEEDS:
        for setup in args.setups:
            for r in repos:
                tr, te = train_split(train, setup, r), test[test.repo == r]
                res, preds = run_once(args.model, tr, te, labels, seed, EPOCHS)
                rows.append({"model": DISPLAY_NAMES.get(short, short),
                             "setup": setup, "repo": r, "seed": seed, **res})
                all_preds.append(preds.assign(setup=setup, seed=seed))
                print(f"seed {seed} | {setup:6} | {r:22} | macro_f1={res['macro_f1']:.3f} "
                      f"| train {res['train_time_s']:.0f}s", flush=True)

    # Save scores and predictions (keeping saved results for setups not re-run).
    df, preds = pd.DataFrame(rows), pd.concat(all_preds)
    os.makedirs(SCORES_DIR, exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    out = os.path.join(SCORES_DIR, f"transformer_{short}.csv")
    pred_out = os.path.join(PRED_DIR, f"transformer_{short}.csv")
    if os.path.exists(out):
        old, old_preds = pd.read_csv(out), pd.read_csv(pred_out)
        df = pd.concat([old[~old.setup.isin(args.setups)], df])
        preds = pd.concat([old_preds[~old_preds.setup.isin(args.setups)], preds])
    df.to_csv(out, index=False)
    preds.to_csv(pred_out, index=False)

    # Print the average score per setup.
    print("\nMacro F1 (mean ± std over seeds):")
    per_seed = df.groupby(["setup", "seed"]).macro_f1.mean()
    print(per_seed.groupby("setup").agg(["mean", "std"]).round(3))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
