#!/bin/sh
# vB2 on LoCoMo. Usage: PYTHON=env/bin/python sh scripts/vb2_benchmark.sh [dev|test]
cd "$(dirname "$0")/.." || exit 1
"${PYTHON:-python3}" -m evals.run --suite locomo --split "${1:-test}" --embedder model2vec \
  --windows 4096,8192,16384 --conditions limbo_v4 --text-rank bm25 --ctx-index prev \
  --set limbo_v4.speaker_bonus=0.2 --set limbo_v4.speaker_penalty=0.1 \
  --set limbo_v4.ltr_pool=100 --set 'limbo_v4.ltr_mode="rrf"' \
  --set 'limbo_v4.ltr_model="archive/vb2_model.json"' --jobs "${JOBS:-1}" --tag vB2
