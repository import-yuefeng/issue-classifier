# GitHub Issue Classification: Lightweight Models vs LLMs Across Unseen Projects

CS6501 Machine Learning research project (University of Limerick) by Dhruv Punj, Yuefeng Zhu and Snehal Patil.

## Deliverables

| | |
|---|---|
| **Final report** | [reports/final_report.pdf](reports/final_report.pdf) (IEEE format; LaTeX source in [reports/final_report/](reports/final_report/)) |
| **Presentation** | [reports/final_presentation.pdf](reports/final_presentation.pdf) (17 slides, about 10 minutes) |
| **Code** | this repository: [nlbse24/](nlbse24/) (main study) and [nlbse23/](nlbse23/) (more training data) |

**Research question:** can lightweight NLP models classify GitHub issues (bug / feature / question)
as well as LLMs at a fraction of the cost, and does that hold on projects they have never seen?

- **RQ1 – Quality vs cost:** how do TF-IDF models, transformers and LLMs compare on F1, speed and size?
- **RQ2 – Unseen projects:** how much worse is each model on a project it was not trained on?
- **RQ3 – Confidence routing:** can confident predictions be auto-labelled and uncertain ones sent to a human or LLM?
- **RQ4 – Adapting to a new project:** how many labelled issues from a new project close the unseen-project gap?

## Repository layout

```
issue-classifier/
├── README.md            this file
├── requirements.txt     shared Python dependencies
├── nlbse24/             main study on the NLBSE'24 benchmark (3,000 issues, 5 repos)
├── nlbse23/             extension: train on a large NLBSE'23 subset, test on NLBSE'24
└── reports/             final report (PDF + LaTeX source) and presentation (PDF)
```

Each folder is self-contained (its own data, code and results) and has its own README.
Run commands from inside the folder, e.g.:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd nlbse24
python -m models.tfidf_svm
```

## How to reproduce

Each folder has one script that re-runs its experiments in order:

```bash
(cd nlbse24 && ./reproduce.sh --fast)   # from the repo root: TF-IDF + all analysis, about 15 minutes (drop --fast to include DistilBERT, about 1.5 hours)
(cd nlbse23 && ./reproduce.sh --fast)   # NLBSE'23 learning curve without DistilBERT, about 9 minutes
```

The LLM (Llama 3.1 8B through Ollama) is not re-run by these scripts: its predictions are stored in
`nlbse24/results/predictions/`, and `python -m models.llm --backend ollama` re-runs it (about 45 minutes).
Seeds and package versions are fixed; see the Reproducibility section of [nlbse24/README.md](nlbse24/README.md).

## Results

See the [final report](reports/final_report.pdf) for the full study, [nlbse24/README.md](nlbse24/README.md) for every
results table, confidence interval and cost figure, and `nlbse24/results/figures/` for the figures.

- **RQ1:** on a project the model has seen (mixed), TF-IDF (0.07 ms, 1.0 MB) matches DistilBERT (9.1 ms, 268 MB),
  and the SVM beats a zero-shot LLM (Llama 3.1 8B, run locally: 0.677) by 9.7 points at ~25,000× lower cost. On unseen
  projects the LLM is the best single model (0.677 vs 0.590 SVM), but not significantly better than DistilBERT.
- **RQ2:** every model loses 12.4–20.8 points on an unseen project. More data from other projects helps, then
  flattens: 214,875 NLBSE'23 issues reach 0.649 vs 0.761–0.774 when the project is seen.
- **RQ3:** a calibrated LR → DistilBERT cascade, with thresholds chosen on other repos, beats DistilBERT
  alone (0.793 vs 0.780, p = 0.008) while sending only 44% of issues to it. Adding the LLM as a third level:
  0.801 with only 7% of issues reaching the LLM (seen project); on unseen projects it matches the LLM
  using 28% of the LLM calls and beats it (0.700 vs 0.677, p = 0.012) using 44%.
- **RQ4:** 50 actively chosen labels from the new project recover 80% of the gap, 100 recover 98%;
  20 such labels already beat training on 214,875 issues from other projects.

## Data

The NLBSE'24 and NLBSE'23 issue datasets were created by the NLBSE tool competition organisers from public
GitHub issues and released for research ([NLBSE'24](https://github.com/nlbse2024/issue-report-classification)).
We use them only for this study; see `nlbse24/data/README.md` and `nlbse23/data/README.md` for details.
