# GitHub Issue Classification: Lightweight Models vs LLMs Across Unseen Projects

CS6501 Machine Learning research project (University of Limerick) by Dhruv, Tom and Snehal.

**Research question:** can lightweight NLP models classify GitHub issues (bug / feature / question)
as well as LLMs at a fraction of the cost, and does that hold on projects they have never seen?

- **RQ1 – Quality vs cost:** how do TF-IDF models, transformers and LLMs compare on F1, speed and size?
- **RQ2 – Unseen projects:** how much worse is each model on a project it was not trained on?
- **RQ3 – Confidence routing:** can confident predictions be auto-labelled and uncertain ones sent to a human or LLM? *(in progress)*

## Repository layout

```
issue-classifier/
├── README.md            this file
├── requirements.txt     shared Python dependencies
├── nlbse24/             main study on the NLBSE'24 benchmark (3,000 issues, 5 repos)
└── nlbse23/             extension: train on a large NLBSE'23 subset, test on NLBSE'24 (in progress)
```

Each folder is self-contained (its own data, code and results) and has its own README.
Run commands from inside the folder, e.g.:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd nlbse24
python -m models.tfidf_svm
```

## Results so far

See [nlbse24/README.md](nlbse24/README.md) for the full results table, confidence intervals and cost figures.
