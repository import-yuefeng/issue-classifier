# Final report (IEEE conference format)

`main.tex` is the full report: IEEEtran, with the references written inside the file (`thebibliography`), so there are no other files to keep in sync. The PDF is not committed, because the repo ignores `*.pdf`; build it yourself (see below).

## Who owns which section

| Person | Sections |
|---|---|
| Dhruv | III.B Pre-processing; IV.A Lightweight baselines; IV.B Strong modern model; IV.D Calibrated cascade; V.B RQ2; V.C RQ3; V.E Error analysis |
| Snehal | III.A Dataset; III.C Three test setups; IV.C LLM baseline; IV.F Evaluation protocol; V.A RQ1; VI.A–D Novelty, Significance, Impact, Relevance; VI.G Limitations |
| Tom | Abstract; I Introduction; II Related Work; IV.E Few-label adaptation; V.D RQ4; VI.E–F; VII Future Work; VIII Broader Impact and Ethics; IX Conclusion |

Edit only your own sections, so that changes don't conflict. Every number must come from a result file in `nlbse24/results/` or `nlbse23/results/`.

## How to edit

- **On github.com:** open `reports/final_report/main.tex`, click the pencil icon, make your change, and choose **Create a new branch** before committing. Then open a pull request.
- **On your laptop:** `git pull`, create a branch, edit `main.tex`, commit, push and open a pull request.

## How to build the PDF

Either of these works:

```bash
cd reports/final_report
tectonic main.tex        # or: latexmk -pdf main.tex
```

You can also upload `main.tex` to a blank Overleaf project and compile it there. Check that the PDF builds before you open a pull request.
