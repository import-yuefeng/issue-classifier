#!/usr/bin/env bash
# Re-runs every experiment in order. Use --fast to skip DistilBERT.
set -euo pipefail
cd "$(dirname "$0")"

# The three TF-IDF models: normal, with character pieces, and with title tags removed.
for model in tfidf_logreg tfidf_svm tfidf_random_forest; do
    python -m models.$model
    python -m models.$model --char
    python -m models.$model --strip-tags
done

# DistilBERT (slow, about 1.5 hours), skipped with --fast.
if [[ "${1:-}" != "--fast" ]]; then
    python -m models.transformer
fi

# Analysis: summary table, cascade, calibration, errors, augmented data, error examples, few labels.
python -m analysis.compare_results
python -m analysis.routing
python -m analysis.routing_cv
python -m analysis.errors
python -m src.build_augmented
python -m analysis.error_examples
python -m models.tfidf_adapt

# LLM cascade (uses the saved LLM predictions), statistics and figures.
python -m analysis.cascade_llm
python -m analysis.stats
python -m analysis.figures
