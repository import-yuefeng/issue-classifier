#!/usr/bin/env bash
# Re-runs every NLBSE'23 experiment and analysis in order. Run from the nlbse23/ folder:
#   ./reproduce.sh            # everything (DistilBERT takes ~5 h on an Apple M3 Max)
#   ./reproduce.sh --fast     # TF-IDF models + analysis only (~9 min)
# Needs data/nlbse23_subset_50k.csv.gz (committed). To rebuild it from the raw data instead,
# see data/README.md and run: python -m src.build_subset
set -euo pipefail
cd "$(dirname "$0")"

python -m src.check_quality
for model in tfidf_logreg tfidf_svm tfidf_random_forest; do
    python -m models.$model
done

if [[ "${1:-}" != "--fast" ]]; then
    python -m models.transformer
fi

python -m analysis.compare_with_nlbse24
python -m src.build_augmented        # augmented training data (not used for training yet)
