# LLM baseline: an LLM classifies each test issue zero-shot or few-shot (no training).
# Two backends: Claude through the Anthropic API (paid), or an open model running locally and
# for free through Ollama (https://ollama.com), e.g. Llama 3.1 8B.
#
# This is the "expensive" side of RQ1: same 1,497 test issues, same per-repo macro-F1, plus the
# cost per issue in tokens, dollars and latency, measured from the API's own usage numbers.
#
# The LLM never sees the test project's training issues: few-shot examples are drawn only from
# the OTHER 4 repos, so it is always an "unseen project" model. Its predictions do not depend on
# the setup, so the same predictions are written under within / mixed / unseen, which lets the
# analysis scripts compare it with every setup and use it as the last step of a cascade.
#
# Input: title + body, HTML template comments removed, body cut to MAX_BODY_CHARS (marked as
# "[truncated]"), the same kind of limit DistilBERT has with 512 tokens. No lowercasing: the LLM
# reads the issue as written.
#
#   # free, local (needs `ollama serve` running and `ollama pull llama3.1:8b`):
#   python -m models.llm --backend ollama                  # Llama 3.1 8B, zero-shot
#   python -m models.llm --backend ollama --shots 3
#
#   # Claude (paid):
#   export ANTHROPIC_API_KEY=...                          # or: ant auth login
#   python -m models.llm --dry-run                         # no API calls: prompt preview + cost estimate
#   python -m models.llm --limit 10                        # pilot: 10 issues per repo
#   python -m models.llm                                   # zero-shot, all 1,497 issues
#   python -m models.llm --shots 3                         # few-shot: 3 examples per label
#   python -m models.llm --model claude-haiku-5-5          # cheaper model
#
# Results are cached per issue in results/llm_cache/ so a stopped run resumes where it left off.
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
MAX_BODY_CHARS = 4000
CACHE_DIR = os.path.join(RESULTS_DIR, "llm_cache")

# USD per million tokens (input, output), Anthropic first-party API list prices as of Oct 2026.
# Check https://platform.claude.com/docs/en/about-claude/pricing before quoting; override with
# --price-in / --price-out. Cache reads are billed at 0.1x and cache writes at 1.25x input.
PRICES = {"claude-opus-5-5": (4.00, 20.00),
          "claude-sonnet-5-5": (2.00, 10.00),
          "claude-haiku-5-5": (0.10, 0.50)}
# Models that support server-side refusal fallbacks (fallbacks="default").
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-1"}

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

SCHEMA = {"type": "object",
          "properties": {"label": {"type": "string", "enum": LABELS}},
          "required": ["label"], "additionalProperties": False}


def issue_text(title, body):
    body = re.sub(r"<!--.*?-->", " ", body or "", flags=re.S)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS] + "\n[truncated]"
    return f"Title: {title}\n\nBody:\n{body}"


def few_shot_block(train, repo, shots):
    """`shots` examples per label from the other repos (fixed seed), shortest-first within a random draw."""
    if shots == 0:
        return ""
    pool = train[train.repo != repo]
    parts = []
    for l in LABELS:
        cand = pool[pool.label == l].sample(n=shots * 4, random_state=SEED)
        cand = cand.assign(n=cand.body.fillna("").str.len()).nsmallest(shots, "n")   # keep the prompt short
        parts += [(issue_text(r.title, r.body), l) for r in cand.itertuples()]
    order = np.random.default_rng(SEED).permutation(len(parts))
    examples = "\n\n".join(f"<example>\n{parts[i][0]}\nLabel: {parts[i][1]}\n</example>" for i in order)
    return f"\n\nLabelled examples from other projects:\n\n{examples}"


def system_prompt(train, repo, shots):
    return SYSTEM + few_shot_block(train, repo, shots)


def classify(client, model, system, text):
    kwargs = dict(model=model, max_tokens=2048,
                  system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                  messages=[{"role": "user", "content": text}],
                  output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}})
    t0 = time.perf_counter()
    if model in FALLBACK_MODELS:
        resp = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
    else:
        resp = client.messages.create(**kwargs)
    latency_ms = (time.perf_counter() - t0) * 1000
    pred = "refusal"
    if resp.stop_reason != "refusal":
        text_out = next((b.text for b in resp.content if b.type == "text"), "")
        try:
            pred = json.loads(text_out)["label"]
        except (ValueError, KeyError, TypeError):
            pred = next((l for l in LABELS if l in text_out.lower()), "unparsed")
    u = resp.usage
    return {"pred": pred, "latency_ms": latency_ms, "served_model": resp.model, "stop_reason": resp.stop_reason,
            "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0}


OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


def classify_ollama(model, system, text):
    """Same prompt through a local Ollama server. temperature 0 + fixed seed = deterministic;
    `format` constrains the reply to the same JSON schema as the Claude backend."""
    body = {"model": model, "stream": False, "format": SCHEMA,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}],
            "options": {"temperature": 0, "seed": SEED, "num_ctx": 8192}}
    req = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read())
    latency_ms = (time.perf_counter() - t0) * 1000
    out = resp["message"]["content"]
    try:
        pred = json.loads(out)["label"]
    except (ValueError, KeyError, TypeError):
        pred = next((l for l in LABELS if l in out.lower()), "unparsed")
    return {"pred": pred, "latency_ms": latency_ms, "served_model": resp.get("model", model),
            "stop_reason": resp.get("done_reason"), "input_tokens": resp.get("prompt_eval_count", 0),
            "output_tokens": resp.get("eval_count", 0), "cache_read_tokens": 0, "cache_write_tokens": 0}


def usd(rows, price_in, price_out):
    return (rows.input_tokens * price_in + rows.cache_read_tokens * price_in * 0.1
            + rows.cache_write_tokens * price_in * 1.25 + rows.output_tokens * price_out) / 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["anthropic", "ollama"], default="anthropic")
    ap.add_argument("--model", help="default: claude-opus-5-5 (anthropic) or llama3.1:8b (ollama)")
    ap.add_argument("--shots", type=int, default=0, help="examples per label (0 = zero-shot)")
    ap.add_argument("--limit", type=int, help="only the first N test issues per repo (pilot run)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="no API calls: show a prompt and estimate cost")
    ap.add_argument("--price-in", type=float)
    ap.add_argument("--price-out", type=float)
    args = ap.parse_args()
    local = args.backend == "ollama"
    args.model = args.model or ("llama3.1:8b" if local else "claude-opus-5-5")
    price_in, price_out = (0.0, 0.0) if local else PRICES.get(args.model, (None, None))   # local = no API bill
    price_in = args.price_in if args.price_in is not None else price_in
    price_out = args.price_out if args.price_out is not None else price_out
    run = f"llm_{re.sub(r'[^A-Za-z0-9.-]', '-', args.model)}_{args.shots}shot"

    train, test = load_data()
    # same row order as every other prediction file: sorted repos, test-file order within a repo
    test = pd.concat(test[test.repo == r].head(args.limit) if args.limit else test[test.repo == r]
                     for r in sorted(test.repo.unique())).reset_index(drop=True)
    systems = {r: system_prompt(train, r, args.shots) for r in test.repo.unique()}
    texts = [issue_text(t, b) for t, b in zip(test.title.fillna(""), test.body.fillna(""))]

    if args.dry_run:
        r0 = test.repo.iloc[0]
        print(f"--- system prompt for {r0} ---\n{systems[r0][:3000]}\n...\n--- first issue ---\n{texts[0][:1500]}\n")
        chars = sum(len(systems[r]) + len(t) for r, t in zip(test.repo, texts))
        tok_in = chars / 3.5               # rough: ~3.5 characters per token for English + code
        tok_out = 30 * len(test)           # label JSON + short low-effort thinking, rough
        print(f"{len(test):,} issues, ~{tok_in / len(test):,.0f} input tokens per issue (rough estimate)")
        if price_in is not None:
            cost = (tok_in * price_in + tok_out * price_out) / 1e6
            print(f"estimated cost for {args.model}: ~${cost:,.2f} "
                  f"(without prompt caching; real usage is logged per issue on a real run)")
        return

    if local:
        client, call, api_error = None, lambda c, m, sy, t: classify_ollama(m, sy, t), OSError
    else:
        import anthropic
        client, call, api_error = anthropic.Anthropic(), classify, anthropic.APIStatusError
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{run}.jsonl")
    done = {}
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            for line in f:
                rec = json.loads(line)
                done[rec["key"]] = rec
    # an issue's key: repo + position within the repo's test file + start of the title (guards against reordering)
    keys = [f"{r}|{i}|{t[:40]}" for r, i, t in
            zip(test.repo, test.groupby("repo").cumcount(), test.title.fillna(""))]
    todo = [i for i, k in enumerate(keys) if k not in done]
    print(f"{run}: {len(test) - len(todo):,} cached, {len(todo):,} to classify", flush=True)

    lock = threading.Lock()
    t_start = time.perf_counter()
    with open(cache_file, "a") as out, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(call, client, args.model, systems[test.repo[i]], texts[i]): i for i in todo}
        for n, fut in enumerate(as_completed(futures), 1):
            i = futures[fut]
            try:
                rec = {"key": keys[i], **fut.result()}
            except api_error as e:      # (Claude: rate limits and 5xx are already retried by the SDK)
                print(f"issue {i} failed: {e}; rerun to retry it", flush=True)
                continue
            with lock:
                done[keys[i]] = rec
                out.write(json.dumps(rec) + "\n")
                out.flush()
            if n % 100 == 0:
                print(f"  {n:,}/{len(todo):,}", flush=True)

    # throughput (wall-clock time / issues) is the fair cost per issue when requests run in parallel;
    # it is only measured when the whole set is classified in one go (not resumed)
    tp_file = cache_file.replace(".jsonl", ".throughput.json")
    if todo and len(todo) == len(test) and len(done) == len(test):
        with open(tp_file, "w") as f:
            json.dump({"ms_per_issue": (time.perf_counter() - t_start) / len(todo) * 1000,
                       "workers": args.workers, "issues": len(todo)}, f)
    throughput = json.load(open(tp_file))["ms_per_issue"] if os.path.exists(tp_file) else None

    missing = [k for k in keys if k not in done]
    if missing:
        raise SystemExit(f"{len(missing)} issues failed; rerun the same command to finish them")

    res = pd.DataFrame([done[k] for k in keys])
    preds = test[["repo", "label"]].assign(**{c: res[c].values for c in
                                               ["pred", "latency_ms", "input_tokens", "output_tokens",
                                                "cache_read_tokens", "cache_write_tokens", "served_model"]})
    preds["usd"] = usd(preds, price_in, price_out) if price_in is not None else np.nan
    name = (f"{args.model} local ({args.shots}-shot)" if local
            else f"Claude {args.model.replace('claude-', '')} ({args.shots}-shot)")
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
    scores = pd.concat(pd.DataFrame(rows).assign(setup=s) for s in SETUPS)
    # pilot runs cover only part of the test set, so they must stay out of the folders the analysis reads
    scores_dir, pred_dir = ((os.path.join(RESULTS_DIR, "llm_pilot"),) * 2 if args.limit else (SCORES_DIR, PRED_DIR))
    os.makedirs(scores_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    scores.to_csv(os.path.join(scores_dir, f"{run}{'_scores' if args.limit else ''}.csv"), index=False)
    pd.concat(preds.assign(setup=s) for s in SETUPS).to_csv(
        os.path.join(pred_dir, f"{run}{'_predictions' if args.limit else ''}.csv"), index=False)

    s = scores[scores.setup == SETUPS[0]]
    print(f"\n===== {name} =====")
    print(s[["repo", "macro_f1", "accuracy"]].round(3).to_string(index=False))
    print(f"\nmacro-F1 (mean of repos): {s.macro_f1.mean():.3f}")
    print(f"latency: {preds.latency_ms.mean():,.0f} ms per request ({args.workers} requests in parallel)"
          + (f"; throughput: {throughput:,.0f} ms per issue" if throughput else ""))
    print(f"tokens per issue: {s.input_tokens_per_issue.mean():,.0f} in, {s.output_tokens_per_issue.mean():,.0f} out")
    if price_in is not None:
        print(f"cost: ${preds.usd.sum():,.2f} total, ${preds.usd.mean() * 1000:,.2f} per 1,000 issues")
    print(f"refusals: {(preds.pred == 'refusal').sum()}, served by fallback model: "
          f"{(preds.served_model != args.model).sum()}")


if __name__ == "__main__":
    main()
