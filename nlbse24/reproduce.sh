#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

for model in tfidf_logreg tfidf_svm tfidf_random_forest; do
    python -m models.$model
    python -m models.$model --char
    python -m models.$model --strip-tags
done

if [[ "${1:-}" != "--fast" ]]; then
    python -m models.transformer
fi

python -m analysis.compare_results
python -m analysis.routing
python -m analysis.routing_cv
python -m analysis.errors
python -m src.build_augmented
python -m analysis.error_examples
python -m models.tfidf_adapt

python -m analysis.cascade_llm
python -m analysis.stats
python -m analysis.figures
