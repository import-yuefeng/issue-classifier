# RQ3 main method: the 3-level cascade LR -> DistilBERT -> LLM (and a shorter LR -> LLM).
# Each model answers when it is sure enough, otherwise it passes the issue on.
# Cut-offs are chosen on the other 4 projects, with a limit (budget) on how many issues may reach the LLM.

import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from analysis.routing_cv import calibrate_loro, load, paired_bootstrap
from src.common import PRED_DIR, SCORES_DIR, SETUPS, STATS_DIR

# Cut-off values to try (0 = never pass the issue on).
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
# LLM budgets: the most issues allowed to reach the LLM.
BUDGETS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
# Budgets that also get significance tests.
TEST_BUDGETS = [0.1, 0.3, 0.5]


# Macro-F1 for each project.
def per_repo(df, col="pred"):
    return {r: f1_score(g.label, g[col], average="macro") for r, g in df.groupby("repo")}


# Run every cascade for one LLM prediction file.
def run(llm_file):
    llm = pd.read_csv(llm_file)
    llm_name = os.path.basename(llm_file)[:-4]
    # Time per issue of LR and DistilBERT, used to work out the cascade's cost.
    cost = {m: pd.read_csv(os.path.join(SCORES_DIR, f"{m}.csv")).groupby("setup").predict_ms_per_issue.mean()
            for m in ("tfidf_logistic_regression", "transformer_distilbert")}
    lr_all, bert_all = load("tfidf_logistic_regression"), load("transformer_distilbert")
    svm_all = load("tfidf_linear_svm")
    llm_scores = os.path.join(SCORES_DIR, f"{llm_name}.csv")
    rng = np.random.default_rng(42)
    rows, tests = [], []
    # For each setup: calibrate LR, load the LLM answers and its time per issue.
    for setup in SETUPS:
        lr = calibrate_loro(lr_all[lr_all.setup == setup].reset_index(drop=True))
        L = llm[llm.setup == setup].reset_index(drop=True)
        assert (L.label.values == lr.label.values).all(), f"{llm_name}: rows are not aligned with the other models"
        # LLM time per issue (measured throughput if saved, otherwise the average request time).
        llm_ms = (pd.read_csv(llm_scores).predict_ms_per_issue.mean() if os.path.exists(llm_scores)
                  else L.latency_ms.mean())
        llm_usd = L.usd.mean()
        repos = sorted(lr.repo.unique())
        honest = {b: [] for b in TEST_BUDGETS}
        bert_frames = []
        # Repeat for each of the 3 DistilBERT seeds.
        for seed, b in bert_all[bert_all.setup == setup].groupby("seed"):
            bert = calibrate_loro(b.reset_index(drop=True))
            assert (bert.label.values == lr.label.values).all()
            bert_frames.append(bert)
            # Try every pair of cut-offs (t1 for LR, t2 for DistilBERT) and record F1 and how many issues reach each model.
            table = {}
            for t1 in GRID:
                to_bert = (lr.conf_cal < t1).to_numpy()
                for t2 in (GRID if t1 > 0 else [0.0]):
                    to_llm = to_bert & (bert.conf_cal < t2).to_numpy()
                    pred = np.where(to_llm, L.pred, np.where(to_bert, bert.pred, lr.pred))
                    d = lr[["repo", "label"]].assign(pred=pred, b=to_bert, l=to_llm)
                    table[(t1, t2)] = {r: (f1_score(g.label, g.pred, average="macro"), g.b.mean(), g.l.mean())
                                       for r, g in d.groupby("repo")}
            # Also try the shorter cascade LR -> LLM.
            for t1 in GRID:
                to_llm = (lr.conf_cal < t1).to_numpy()
                d = lr[["repo", "label"]].assign(pred=np.where(to_llm, L.pred, lr.pred), l=to_llm)
                table[("lr_llm", t1)] = {r: (f1_score(g.label, g.pred, average="macro"), 0.0, g.l.mean())
                                         for r, g in d.groupby("repo")}
            # For each test project, pick the best cut-offs on the other 4 projects that stay within the LLM budget.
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
                        # Keep the actual predictions for the budgets that get significance tests.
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
        # Significance tests: LLM vs DistilBERT and SVM, and the cascade vs DistilBERT and vs the LLM.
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
        # Add the single models as reference rows.
        for name, f1 in [("LR alone", np.mean(list(per_repo(lr).values()))),
                         ("DistilBERT alone", np.mean([np.mean(list(per_repo(b).values()))
                                                       for _, b in bert_all[bert_all.setup == setup].groupby("seed")])),
                         ("LLM alone", np.mean(list(per_repo(L).values())))]:
            rows.append({"llm": llm_name, "setup": setup, "seed": -1, "cascade": name, "llm_budget": np.nan,
                         "macro_f1": f1, "share_to_distilbert": float(name == "DistilBERT alone"),
                         "share_to_llm": float(name == "LLM alone")})
        # Cost per issue: LR always runs, DistilBERT and the LLM only on the issues passed to them.
        for r in rows:
            if r["setup"] == setup and r["llm"] == llm_name:
                lr_runs = r["cascade"] not in ("DistilBERT alone", "LLM alone")
                local = cost["tfidf_logistic_regression"][setup] if lr_runs else 0
                r["ms_per_issue"] = (local + r["share_to_distilbert"] * cost["transformer_distilbert"][setup]
                                     + r["share_to_llm"] * llm_ms)
                r["usd_per_1k_issues"] = r["share_to_llm"] * llm_usd * 1000
    # Average over seeds.
    df = pd.DataFrame(rows)
    return (df.groupby(["llm", "setup", "cascade", "llm_budget"], dropna=False, sort=False)
              .mean(numeric_only=True).drop(columns="seed").reset_index(), pd.DataFrame(tests))


# Run the cascade for every saved LLM prediction file, then save and print the results.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", help="an LLM prediction file (default: every results/predictions/llm_*.csv)")
    args = ap.parse_args()
    files = [args.llm] if args.llm else sorted(glob.glob(os.path.join(PRED_DIR, "llm_*.csv")))
    if not files:
        print("No LLM predictions found. Run models/llm.py first (Ollama, locally).")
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
