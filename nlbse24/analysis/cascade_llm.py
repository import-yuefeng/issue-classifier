# Three-level cascade: Logistic Regression -> DistilBERT -> LLM, with a budget on LLM calls.
#
# Each issue is labelled by LR if LR's (temperature-scaled) confidence is >= t1; otherwise by
# DistilBERT if its confidence is >= t2; otherwise by the LLM. Also the two-level LR -> LLM cascade.
#
# For each LLM budget (the share of issues allowed to reach the LLM) the thresholds are chosen
# leave-one-repo-out, exactly like analysis/routing_cv.py: for repo r, the best (t1, t2) on the
# other 4 repos whose LLM share there stays within the budget, applied once to r.
#
# Cost per issue: local models in ms (results/scores/), the LLM in ms and USD from the tokens it
# actually used (results/predictions/llm_*.csv). Needs models/llm.py to have been run first.
#
# Paired bootstrap tests (cascade_llm_tests.csv): the LLM alone vs DistilBERT and vs the Linear SVM,
# and the honest three-level cascade at a few budgets vs DistilBERT alone and vs the LLM alone.
#
#   python -m analysis.cascade_llm                 # every results/predictions/llm_*.csv
#   python -m analysis.cascade_llm --llm FILE      # one specific LLM prediction file
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from analysis.routing_cv import calibrate_loro, load, paired_bootstrap
from src.common import PRED_DIR, SCORES_DIR, SETUPS, STATS_DIR

GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)      # t = 0: never escalate past this level
BUDGETS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
TEST_BUDGETS = [0.1, 0.3, 0.5]          # three-level cascade budgets that get a significance test


def per_repo(df, col="pred"):
    return {r: f1_score(g.label, g[col], average="macro") for r, g in df.groupby("repo")}


def run(llm_file):
    llm = pd.read_csv(llm_file)
    llm_name = os.path.basename(llm_file)[:-4]
    cost = {m: pd.read_csv(os.path.join(SCORES_DIR, f"{m}.csv")).groupby("setup").predict_ms_per_issue.mean()
            for m in ("tfidf_logistic_regression", "transformer_distilbert")}
    lr_all, bert_all = load("tfidf_logistic_regression"), load("transformer_distilbert")
    svm_all = load("tfidf_linear_svm")
    llm_scores = os.path.join(SCORES_DIR, f"{llm_name}.csv")
    rng = np.random.default_rng(42)
    rows, tests = [], []
    for setup in SETUPS:
        lr = calibrate_loro(lr_all[lr_all.setup == setup].reset_index(drop=True))
        L = llm[llm.setup == setup].reset_index(drop=True)
        assert (L.label.values == lr.label.values).all(), f"{llm_name}: rows are not aligned with the other models"
        # cost per issue: measured throughput from the scores file (requests run in parallel), else latency
        llm_ms = (pd.read_csv(llm_scores).predict_ms_per_issue.mean() if os.path.exists(llm_scores)
                  else L.latency_ms.mean())
        llm_usd = L.usd.mean()
        repos = sorted(lr.repo.unique())
        honest = {b: [] for b in TEST_BUDGETS}
        bert_frames = []
        for seed, b in bert_all[bert_all.setup == setup].groupby("seed"):
            bert = calibrate_loro(b.reset_index(drop=True))
            assert (bert.label.values == lr.label.values).all()
            bert_frames.append(bert)
            # every (t1, t2): per-repo F1, per-repo share reaching DistilBERT and the LLM
            table = {}
            for t1 in GRID:
                to_bert = (lr.conf_cal < t1).to_numpy()
                for t2 in (GRID if t1 > 0 else [0.0]):
                    to_llm = to_bert & (bert.conf_cal < t2).to_numpy()
                    pred = np.where(to_llm, L.pred, np.where(to_bert, bert.pred, lr.pred))
                    d = lr[["repo", "label"]].assign(pred=pred, b=to_bert, l=to_llm)
                    table[(t1, t2)] = {r: (f1_score(g.label, g.pred, average="macro"), g.b.mean(), g.l.mean())
                                       for r, g in d.groupby("repo")}
            # two-level LR -> LLM: DistilBERT never answers (t2 = 1.01 sends all its issues on)
            for t1 in GRID:
                to_llm = (lr.conf_cal < t1).to_numpy()
                d = lr[["repo", "label"]].assign(pred=np.where(to_llm, L.pred, lr.pred), l=to_llm)
                table[("lr_llm", t1)] = {r: (f1_score(g.label, g.pred, average="macro"), 0.0, g.l.mean())
                                         for r, g in d.groupby("repo")}
            for cascade in ("LR -> DistilBERT -> LLM", "LR -> LLM"):
                keys = [k for k in table if (k[0] == "lr_llm") == (cascade == "LR -> LLM")]
                for budget in BUDGETS:
                    f1s, bshare, lshare = [], [], []
                    pred = lr.pred.to_numpy().copy()
                    for r in repos:
                        others = [q for q in repos if q != r]
                        ok = [k for k in keys if np.mean([table[k][q][2] for q in others]) <= budget + 1e-9]
                        k = max(ok, key=lambda k: (np.mean([table[k][q][0] for q in others]),
                                                   -np.mean([table[k][q][2] for q in others])))
                        f1, sb, sl = table[k][r]
                        if cascade == "LR -> DistilBERT -> LLM" and budget in honest:
                            t1, t2 = k
                            in_r = (lr.repo == r).to_numpy()
                            to_b = in_r & (lr.conf_cal < t1).to_numpy()
                            to_l = to_b & (bert.conf_cal < t2).to_numpy()
                            pred[to_b] = bert.pred.to_numpy()[to_b]
                            pred[to_l] = L.pred.to_numpy()[to_l]
                        f1s.append(f1)
                        bshare.append(sb)
                        lshare.append(sl)
                    if cascade == "LR -> DistilBERT -> LLM" and budget in honest:
                        honest[budget].append(lr[["repo", "label"]].assign(pred=pred))
                    rows.append({"llm": llm_name, "setup": setup, "seed": seed, "cascade": cascade,
                                 "llm_budget": budget, "macro_f1": np.mean(f1s),
                                 "share_to_distilbert": np.mean(bshare), "share_to_llm": np.mean(lshare)})
        # significance tests
        svm = svm_all[svm_all.setup == setup].reset_index(drop=True)
        comparisons = [("LLM alone", [L], "DistilBERT alone", bert_frames),
                       ("LLM alone", [L], "Linear SVM alone", [svm])]
        for b in TEST_BUDGETS:
            name = f"LR -> DistilBERT -> LLM (budget {b:.0%})"
            comparisons += [(name, honest[b], "DistilBERT alone", bert_frames), (name, honest[b], "LLM alone", [L])]
        for a_name, a, b_name, b_frames in comparisons:
            d, lo, hi, p = paired_bootstrap(a, b_frames, rng)
            tests.append({"llm": llm_name, "setup": setup, "model_a": a_name, "model_b": b_name,
                          "diff": d, "ci_low": lo, "ci_high": hi, "p_value": p})
        # reference points
        for name, f1 in [("LR alone", np.mean(list(per_repo(lr).values()))),
                         ("DistilBERT alone", np.mean([np.mean(list(per_repo(b).values()))
                                                       for _, b in bert_all[bert_all.setup == setup].groupby("seed")])),
                         ("LLM alone", np.mean(list(per_repo(L).values())))]:
            rows.append({"llm": llm_name, "setup": setup, "seed": -1, "cascade": name, "llm_budget": np.nan,
                         "macro_f1": f1, "share_to_distilbert": float(name == "DistilBERT alone"),
                         "share_to_llm": float(name == "LLM alone")})
        for r in rows:
            if r["setup"] == setup and r["llm"] == llm_name:
                lr_runs = r["cascade"] not in ("DistilBERT alone", "LLM alone")    # LR always runs first in a cascade
                local = cost["tfidf_logistic_regression"][setup] if lr_runs else 0
                r["ms_per_issue"] = (local + r["share_to_distilbert"] * cost["transformer_distilbert"][setup]
                                     + r["share_to_llm"] * llm_ms)
                r["usd_per_1k_issues"] = r["share_to_llm"] * llm_usd * 1000
    df = pd.DataFrame(rows)
    return (df.groupby(["llm", "setup", "cascade", "llm_budget"], dropna=False, sort=False)
              .mean(numeric_only=True).drop(columns="seed").reset_index(), pd.DataFrame(tests))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", help="an LLM prediction file (default: every results/predictions/llm_*.csv)")
    args = ap.parse_args()
    files = [args.llm] if args.llm else sorted(glob.glob(os.path.join(PRED_DIR, "llm_*.csv")))
    if not files:
        print("No LLM predictions found. Run models/llm.py first (Ollama locally, or an Anthropic API key).")
        return
    results = [run(f) for f in files]
    out, tests = pd.concat(r[0] for r in results), pd.concat(r[1] for r in results)
    if not args.llm:
        os.makedirs(STATS_DIR, exist_ok=True)
        out.to_csv(os.path.join(STATS_DIR, "cascade_llm.csv"), index=False)
        tests.to_csv(os.path.join(STATS_DIR, "cascade_llm_tests.csv"), index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    print("\n===== paired bootstrap tests =====")
    print(tests.round(3).to_string(index=False))
    if not args.llm:
        print(f"\nSaved to {STATS_DIR}/cascade_llm.csv and cascade_llm_tests.csv")


if __name__ == "__main__":
    main()
