#!/usr/bin/env bash
# Re-runs every experiment and analysis in order. Run from the nlbse24/ folder:
#   ./reproduce.sh            # everything (DistilBERT takes ~1.5 h on an Apple M3 Max)
#   ./reproduce.sh --fast     # TF-IDF models + analysis only (~5 min)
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
python -m analysis.stats
python -m analysis.routing     # RQ3: calibration, selective labelling, cascade
python -m analysis.errors      # confusion matrices, per-class and per-repo F1
python -m src.build_augmented  # augmented training data (not used for training yet)
