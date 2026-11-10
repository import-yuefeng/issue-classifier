# Figures for the report / slides, from the committed result files (no models are run).
#
#   1. cost_vs_quality.png   macro-F1 vs prediction cost per issue (log scale), one panel per setup
#   2. learning_curve.png    unseen-project F1 vs amount of training data from other projects (NLBSE'23)
#   3. adaptation.png        F1 vs number of labelled issues from the new project (models/tfidf_adapt.py)
#   4. per_repo_drop.png     per-repo F1 when the project is seen (mixed) vs unseen
#
#   python -m analysis.figures          -> results/figures/
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common import RESULTS_DIR, SCORES_DIR, SETUPS, STATS_DIR  # noqa: E402

FIG_DIR = os.path.join(RESULTS_DIR, "figures")
NLBSE23 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "nlbse23", "results")

# Reference categorical palette, first three slots (validated colour-blind safe as a set),
# plus neutral inks. Text never uses series colours.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#fcfcfb"
LLM_BUDGET = 0.3        # which three-level cascade budget to show in cost_vs_quality.png

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 7,
})

SHORT = {"Logistic Regression": "LR", "Linear SVM": "SVM", "Linear SVM (word+char)": "SVM char",
         "Logistic Regression (word+char)": "LR char", "Random Forest (word+char)": "RF char",
         "Random Forest": "RF", "DistilBERT": "DistilBERT",
         "llama3.1:8b local (0-shot)": "Llama 3.1 8B", "llama3.1:8b local (3-shot)": "Llama 3.1 8B 3-shot"}


def short_name(model):
    """'llama3.1:8b local (3-shot)' -> 'llama3.1:8b 3-shot'; 'Claude opus-5-5 (0-shot)' -> 'opus-5-5 0-shot'."""
    if model in SHORT:
        return SHORT[model]
    return model.replace("Claude ", "").replace(" local", "").replace(" (", " ").rstrip(")")


def place_labels(ax, points, color=INK_2):
    """Direct labels to the right of each point; a label that would collide with one already
    placed (close in log-x and y) is moved below its point instead."""
    placed = []
    for x, y, text in sorted(points, key=lambda p: -p[1]):
        lx = np.log10(x)
        clash = any(abs(lx - px) < 0.45 and abs(y - py) < 0.012 for px, py in placed)
        ax.annotate(text, (x, y), xytext=(6, -13 if clash else -3), textcoords="offset points",
                    fontsize=8, color=color)
        placed.append((lx, y - (0.012 if clash else 0)))


def save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {os.path.join(FIG_DIR, name)}")


def mean_scores(files):
    rows = []
    for f in files:
        s = pd.read_csv(f)
        by = ["model", "setup"] + (["seed"] if "seed" in s else [])
        s = s.groupby(by)[["macro_f1", "predict_ms_per_issue"]].mean().groupby(["model", "setup"]).mean()
        rows.append(s.reset_index())
    return pd.concat(rows)


# ---------- 1. cost vs quality ----------
def cost_vs_quality():
    s = mean_scores(sorted(glob.glob(os.path.join(SCORES_DIR, "*.csv"))))
    s["kind"] = np.where(s.model.str.contains(r"-shot\)"), "llm",
                         np.where(s.model == "DistilBERT", "transformer", "tfidf"))
    c3_file = os.path.join(STATS_DIR, "cascade_llm.csv")
    c3 = pd.read_csv(c3_file) if os.path.exists(c3_file) else None
    casc_file = os.path.join(STATS_DIR, "cascade_cv.csv")
    casc = pd.read_csv(casc_file) if os.path.exists(casc_file) else None

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, setup in zip(axes, SETUPS):
        d = s[s.setup == setup]
        for kind, color, label in [("tfidf", MUTED, "TF-IDF models"), ("transformer", ORANGE, "DistilBERT"),
                                   ("llm", AQUA, "LLM (no training)")]:
            k = d[d.kind == kind]
            if len(k):
                ax.scatter(k.predict_ms_per_issue, k.macro_f1, s=46, color=color, label=label,
                           edgecolor=SURFACE, linewidth=1.5, zorder=3)
        place_labels(ax, [(m.predict_ms_per_issue, m.macro_f1, short_name(m.model))
                          for m in d.itertuples() if m.kind != "llm"])
        for m in d[d.kind == "llm"].itertuples():          # rightmost points: label on the left
            ax.annotate(short_name(m.model), (m.predict_ms_per_issue, m.macro_f1), xytext=(-2, -9),
                        textcoords="offset points", fontsize=8, color=INK_2, ha="right", va="top")
        if casc is not None:
            c = casc[(casc.setup == setup) & (casc.lr_confidence == "temperature-scaled")].iloc[0]
            ax.scatter(c.cost_ms_per_issue, c.cascade_loro, s=70, marker="D", color=BLUE, edgecolor=SURFACE,
                       linewidth=1.5, zorder=4, label="Cascade LR → DistilBERT")
            xy, ha, va = {"mixed": ((-9, 0), "right", "center")}.get(setup, ((0, -12), "center", "top"))
            sep = " " if setup == "mixed" else "\n"
            ax.annotate(f"cascade ({c.escalated_share:.0%} sent{sep}to DistilBERT)", (c.cost_ms_per_issue, c.cascade_loro),
                        xytext=xy, textcoords="offset points", fontsize=8, color=INK, ha=ha, va=va)
        if c3 is not None:
            c = c3[(c3.setup == setup) & (c3.cascade == "LR -> DistilBERT -> LLM") & (c3.llm_budget == LLM_BUDGET)]
            for r in c.itertuples():
                ax.scatter(r.ms_per_issue, r.macro_f1, s=80, marker="^", color=BLUE, edgecolor=SURFACE,
                           linewidth=1.5, zorder=4, label=f"Cascade LR → DistilBERT → LLM (≤{LLM_BUDGET:.0%} to LLM)")
                ax.annotate(f"+ LLM ({r.share_to_llm:.0%} sent)", (r.ms_per_issue, r.macro_f1), xytext=(0, 8),
                            textcoords="offset points", fontsize=8, color=INK, ha="center")
        ax.set_xscale("log")
        ax.set_ylim(0.48, 0.82)
        ax.set_title({"within": "Within project", "mixed": "Project seen (mixed)",
                      "unseen": "Unseen project"}[setup], loc="left")
        ax.set_xlabel("prediction cost per issue (ms, log scale)")
    axes[0].set_ylabel("macro-F1 (mean of 5 repos)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.09))
    fig.suptitle("Quality vs cost: higher and further left is better", x=0.01, ha="left", y=1.17,
                 fontsize=12, fontweight="bold")
    save(fig, "cost_vs_quality.png")


# ---------- 2. learning curve ----------
def learning_curve():
    parts = []
    for f in glob.glob(os.path.join(NLBSE23, "scores", "*.csv")):
        s = pd.read_csv(f)
        by = ["model", "train_size"] + (["seed"] if "seed" in s else [])
        parts.append(s.groupby(by).macro_f1.mean().groupby(["model", "train_size"]).mean().reset_index())
    large = os.path.join(NLBSE23, "large", "scores.csv")
    if os.path.exists(large):
        parts.append(pd.read_csv(large).query("class_weight == 'none'")[["model", "train_size", "macro_f1"]])
    curve = pd.concat(parts)
    seen = mean_scores([os.path.join(SCORES_DIR, f) for f in
                        ("tfidf_linear_svm.csv", "transformer_distilbert.csv")]).query("setup == 'mixed'")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for model, color in [("Linear SVM", BLUE), ("Logistic Regression", AQUA), ("DistilBERT", ORANGE)]:
        c = curve[curve.model == model].sort_values("train_size")
        ax.plot(c.train_size, c.macro_f1, marker="o", color=color, label=model)
        last = c.iloc[-1]
        dy = {"Linear SVM": 7, "Logistic Regression": -7}.get(model, 0)
        ax.annotate(f"{last.macro_f1:.3f}", (last.train_size, last.macro_f1), xytext=(7, dy),
                    textcoords="offset points", fontsize=8, color=INK_2, va="center")
    for model, ls, dy in [("Linear SVM", "--", -11), ("DistilBERT", ":", 4)]:
        y = seen[seen.model == model].macro_f1.iloc[0]
        ax.axhline(y, color=MUTED, linestyle=ls, linewidth=1.2)
        ax.annotate(f"{model} when the project is seen (mixed, 1.5k issues incl. 300 from it): {y:.3f}",
                    (1_150, y), xytext=(0, dy), textcoords="offset points", fontsize=8, color=INK_2)
    ax.set_ylim(top=0.80)
    ax.set_xscale("log")
    ax.set_xlabel("training issues from OTHER projects (NLBSE'23, log scale)")
    ax.set_ylabel("macro-F1 on unseen NLBSE'24 projects")
    ax.set_title("More data from other projects helps, then flattens,\nstill far below having seen the project",
                 loc="left", pad=10)
    ax.legend(loc="lower right")
    save(fig, "learning_curve.png")


# ---------- 3. adaptation ----------
def adaptation():
    f = os.path.join(RESULTS_DIR, "adaptation", "scores.csv")
    if not os.path.exists(f):
        print("skip adaptation.png (run models/tfidf_adapt.py first)")
        return
    df = pd.read_csv(f)
    df = df.groupby(["model", "strategy", "weight", "k", "repo"]).macro_f1.mean() \
           .groupby(["model", "strategy", "weight", "k"]).mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, model in zip(axes, ["Logistic Regression", "Linear SVM"]):
        d = df[df.model == model]
        unseen = d[(d.k == 0) & (d.strategy == "random") & (d.weight == 1)].macro_f1.iloc[0]
        mixed = d[(d.k == 300) & (d.strategy == "random") & (d.weight == 1)].macro_f1.iloc[0]
        for (strategy, w), color, label in [(("random", 5), BLUE, "other projects + k random (weight 5)"),
                                            (("uncertainty", 5), ORANGE, "other projects + k most uncertain (weight 5)"),
                                            (("target_only", 1), AQUA, "only the k new-project issues")]:
            c = d[(d.strategy == strategy) & (d.weight == w)].sort_values("k")
            ax.plot(c.k, c.macro_f1, marker="o", color=color, label=label)
        ax.axhline(unseen, color=MUTED, linestyle="--", linewidth=1.2)
        ax.axhline(mixed, color=MUTED, linestyle=":", linewidth=1.2)
        ax.annotate(f"unseen (k = 0): {unseen:.3f}", (300, unseen), xytext=(0, -11), textcoords="offset points",
                    fontsize=8, color=INK_2, ha="right")
        ax.annotate(f"project seen (mixed): {mixed:.3f}", (0, mixed), xytext=(0, 4),
                    textcoords="offset points", fontsize=8, color=INK_2, ha="left")
        ax.set_title(model, loc="left")
        ax.set_xlabel("labelled issues from the new project (k)")
    axes[0].set_ylabel("macro-F1 on the new project (mean of 5 repos)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05))
    fig.suptitle("How many labelled issues does a new project need?", x=0.01, ha="left", y=1.11,
                 fontsize=12, fontweight="bold")
    save(fig, "adaptation.png")


# ---------- 4. per-repo drop ----------
def per_repo_drop():
    p = pd.read_csv(os.path.join(STATS_DIR, "per_repo_f1.csv"))
    models = [m for m in ["Linear SVM", "DistilBERT"] if m in set(p.model)]
    fig, axes = plt.subplots(1, len(models), figsize=(11, 3.6), sharey=True, sharex=True)
    order = p[p.model == models[0]].pivot_table(index="repo", columns="setup", values="macro_f1") \
        .sort_values("mixed").index
    for ax, model in zip(np.atleast_1d(axes), models):
        d = p[p.model == model].pivot_table(index="repo", columns="setup", values="macro_f1").loc[order]
        y = np.arange(len(d))
        ax.hlines(y, d.unseen, d.mixed, color=GRID, linewidth=3, zorder=1)
        ax.scatter(d.mixed, y, color=BLUE, s=50, zorder=3, label="project seen (mixed)", edgecolor=SURFACE)
        ax.scatter(d.unseen, y, color=ORANGE, s=50, zorder=3, label="unseen project", edgecolor=SURFACE)
        for i, (m, u) in enumerate(zip(d.mixed, d.unseen)):
            ax.annotate(f"−{m - u:.2f}", (m, i), xytext=(8, 0), textcoords="offset points",
                        fontsize=8, color=INK_2, ha="left", va="center")
        ax.set_yticks(y, [r.split("/")[1] for r in d.index])
        ax.set_title(model, loc="left")
        ax.set_xlabel("macro-F1")
        ax.grid(axis="y", visible=False)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.suptitle("Every project loses accuracy when it is unseen", x=0.01, ha="left", y=1.12,
                 fontsize=12, fontweight="bold")
    save(fig, "per_repo_drop.png")


if __name__ == "__main__":
    cost_vs_quality()
    learning_curve()
    adaptation()
    per_repo_drop()
