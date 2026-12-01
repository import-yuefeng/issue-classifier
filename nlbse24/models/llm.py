# LLM baseline: Llama 3.1 8B, run locally with Ollama, labels each test issue with no training (zero-shot).
# Run: ollama serve, then python -m models.llm --backend ollama (about 45 minutes).

import argparse
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.common import PRED_DIR, RESULTS_DIR, SCORES_DIR, SEED, SETUPS, load_data

LABELS = ["bug", "feature", "question"]
# Very long issue bodies are cut at 4,000 characters.
MAX_BODY_CHARS = 4000
# Answers are saved here, so a stopped run can carry on.
CACHE_DIR = os.path.join(RESULTS_DIR, "llm_cache")

# The instructions given to the LLM: what each label means.
SYSTEM = """You label GitHub issues from open-source software projects.

Choose exactly one label:
- bug: the reporter describes something that does not work as intended: an error, crash, \
wrong output, regression, or broken behaviour.
- feature: a request for new functionality or for a change or improvement to existing behaviour \
(including enhancements, performance or usability improvements, and API changes).
- question: the reporter asks for help, clarification, or how to do something, or the issue is \
a support request or discussion rather than a report of a defect or a request for a change.

Judge by the content of the issue, not by the template the reporter filled in: issue templates \
sometimes push users into the wrong category. Reply with the label only."""

# The LLM must answer in this format: one of the three labels.
SCHEMA = {"type": "object",
          "properties": {"label": {"type": "string", "enum": LABELS}},
          "required": ["label"], "additionalProperties": False}


# Build the issue text for the LLM: title + body, without template comments.
def issue_text(title, body):
    body = re.sub(r"<!--.*?-->", " ", body or "", flags=re.S)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n[truncated]"
    return f"Title: {title}\n\nBody:\n{body}"


# Optional: add a few labelled examples from other projects (not used in our results).
def few_shot_block(train, repo, shots):
    if shots == 0:
        return ""
    pool = train[train.repo != repo]
    parts = []
    for l in LABELS:
        cand = pool[pool.label == l].sample(n=shots * 4, random_state=SEED)
        cand = cand.assign(n=cand.body.fillna("").str.len()).nsmallest(shots, "n")
        parts += [(issue_text(r.title, r.body), l) for r in cand.itertuples()]
    order = np.random.default_rng(SEED).permutation(len(parts))
    examples = "\n\n".join(f"<example>\n{parts[i][0]}\nLabel: {parts[i][1]}\n</example>" for i in order)
    return f"\n\nLabelled examples from other projects:\n\n{examples}"


def system_prompt(train, repo, shots):
    return SYSTEM + few_shot_block(train, repo, shots)


# Address of the local Ollama server.
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


# Send one issue to the LLM and read back its label and how long it took.
def classify_ollama(model, system, text):
    body = {"model": model, "stream": False, "format": SCHEMA,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            # Temperature 0 and a fixed seed so the answers are repeatable.
            "options": {"temperature": 0, "seed": SEED, "num_ctx": 8192}}
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())
    latency_ms = (time.perf_counter() - t0) * 1000
    out = resp["message"]["content"]
    # Read the label from the reply.
    try:
        pred = json.loads(out)["label"]
    except (ValueError, KeyError, TypeError):
        pred = next((l for l in LABELS if l in out.lower()), "unparsed")
    return {"pred": pred, "latency_ms": latency_ms, "served_model": resp.get("model", model),
            "stop_reason": resp.get("done_reason"), "input_tokens": resp.get("prompt_eval_count", 0),
            "output_tokens": resp.get("eval_count", 0), "cache_read_tokens": 0, "cache_write_tokens": 0}


def main():
    # Command-line options; the defaults are the settings we used.
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ollama"], default="ollama")
    ap.add_argument("--model", default="llama3.1:8b", help="any model pulled into Ollama")
    ap.add_argument("--shots", type=int, default=0, help="examples per label (0 = zero-shot)")
    ap.add_argument("--limit", type=int, help="only the first N test issues per repo (pilot run)")
    ap.add_argument("--workers", type=int, default=4, help="parallel requests (the reported run used 4)")
    ap.add_argument("--dry-run", action="store_true", help="no model calls: show a prompt")
    args = ap.parse_args()
    run = f"llm_{re.sub(r'[^A-Za-z0-9.-]', '-', args.model)}_{args.shots}shot"

    # Load the test issues and build the prompt and text for each one.
    train, test = load_data()
    test = pd.concat(test[test.repo == r].head(args.limit) if args.limit else test[test.repo == r]
                     for r in sorted(test.repo.unique())).reset_index(drop=True)
    systems = {r: system_prompt(train, r, args.shots) for r in test.repo.unique()}
    texts = [issue_text(t, b) for t, b in zip(test.title.fillna(""), test.body.fillna(""))]

    # --dry-run: only show the prompt, without calling the LLM.
    if args.dry_run:
        r0 = test.repo.iloc[0]
        print(f"--- system prompt for {r0} ---\n{systems[r0][:3000]}\n...\n--- first issue ---\n{texts[0][:1500]}\n")
        chars = sum(len(systems[r]) + len(t) for r, t in zip(test.repo, texts))
        print(f"{len(test):,} issues, ~{chars / 3.5 / len(test):,.0f} input tokens per issue (rough estimate)")
        return

    # Load answers already saved, so only missing issues are sent.
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{run}.jsonl")
    done = {}
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec
    keys = [f"{r}|{i}|{t[:40]}" for r, i, t in
            zip(test.repo, test.groupby("repo").cumcount(), test.title.fillna(""))]
    todo = [i for i, k in enumerate(keys) if k not in done]
    print(f"{run}: {len(test) - len(todo):,} cached, {len(todo):,} to classify", flush=True)

    # Send the remaining issues, 4 at a time, and save each answer as it arrives.
    lock = threading.Lock()
    t_start = time.perf_counter()
    with open(cache_file, "a") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(classify_ollama, args.model, systems[test.repo[i]], texts[i]): i for i in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            i = futures[fut]
            try:
                rec = {"key": keys[i], **fut.result()}
            except OSError as e:
                print(f"issue {i} failed: {e}; rerun to retry it", flush=True)
                continue
            with lock:
                done[keys[i]] = rec
                out.write(json.dumps(rec) + "\n")
                out.flush()
            if n % 100 == 0:
                print(f"  {n:,}/{len(todo):,}", flush=True)

    # Time per issue for the whole run (only measured on a full run).
    tp_file = cache_file.replace(".jsonl", ".throughput.json")
    if todo and len(todo) == len(test) and len(done) == len(test):
        with open(tp_file, "w") as f:
            json.dump({"ms_per_issue": (time.perf_counter() - t_start) / len(todo) * 1000,
                       "workers": args.workers, "issues": len(todo)}, f)
    throughput = json.load(open(tp_file))["ms_per_issue"] if os.path.exists(tp_file) else None

    # Stop if some issues failed; running again finishes them.
    missing = [k for k in keys if k not in done]
    if missing:
        raise SystemExit(f"{len(missing)} issues failed; rerun the same command to finish them")

    # Turn the answers into predictions and scores per project.
    res = pd.DataFrame([done[k] for k in keys])
    preds = test[["repo", "label"]].assign(**{c: res[c].values for c in
                                               ["pred", "latency_ms", "input_tokens", "output_tokens",
                                                "cache_read_tokens", "cache_write_tokens", "served_model"]})
    preds["usd"] = 0.0
    name = f"{args.model} local ({args.shots}-shot)"
    if args.limit:
        run += f"_pilot{args.limit}"
    rows = []
    for r, g in preds.groupby("repo"):
        rows.append({"model": name, "repo": r, "macro_f1": f1_score(g.label, g.pred, average="macro"),
                     "accuracy": accuracy_score(g.label, g.pred), "train_time_s": 0.0,
                     "predict_ms_per_issue": throughput if throughput else g.latency_ms.mean(),
                     "latency_ms_per_request": g.latency_ms.mean(), "model_size_mb": np.nan,
                     "input_tokens_per_issue": (g.input_tokens + g.cache_read_tokens + g.cache_write_tokens).mean(),
                     "output_tokens_per_issue": g.output_tokens.mean(),
                     "usd_per_1k_issues": g.usd.mean() * 1000,
                     "refusals": (g.pred == "refusal").sum(),
                     "served_by_fallback": (g.served_model != args.model).sum()})
    # The LLM is not trained, so the same score is used for all three setups.
    scores = pd.concat(pd.DataFrame(rows).assign(setup=s) for s in SETUPS)
    scores_dir, pred_dir = ((os.path.join(RESULTS_DIR, "llm_pilot"),) * 2 if args.limit else (SCORES_DIR, PRED_DIR))
    os.makedirs(scores_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    scores.to_csv(os.path.join(scores_dir, f"{run}{'_scores' if args.limit else ''}.csv"), index=False)
    pd.concat(preds.assign(setup=s) for s in SETUPS).to_csv(
        os.path.join(pred_dir, f"{run}{'_predictions' if args.limit else ''}.csv"), index=False)

    # Print a short summary.
    s = scores[scores.setup == SETUPS[0]]
    print(f"\n===== {name} =====")
    print(s[["repo", "macro_f1", "accuracy"]].round(3).to_string(index=False))
    print(f"\nmacro-F1 (mean of repos): {s.macro_f1.mean():.3f}")
    print(f"latency: {preds.latency_ms.mean():,.0f} ms per request ({args.workers} requests in parallel)"
          + (f"; throughput: {throughput:,.0f} ms per issue" if throughput else ""))
    print(f"tokens per issue: {s.input_tokens_per_issue.mean():,.0f} in, {s.output_tokens_per_issue.mean():,.0f} out")
    print(f"refusals: {(preds.pred == 'refusal').sum()}, served by fallback model: "
          f"{(preds.served_model != args.model).sum()}")


if __name__ == "__main__":
    main()
