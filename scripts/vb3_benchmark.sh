#!/bin/sh
# v7 and vB3 on LoCoMo. Usage: PYTHON=env/bin/python sh scripts/vb3_benchmark.sh [dev|test]
cd "$(dirname "$0")/.." || exit 1
export ARCHIVE_EMBED_CACHE="${ARCHIVE_EMBED_CACHE:-$PWD/gemma-cache.sqlite3}"
run() {
  "${PYTHON:-python3}" -m evals.run --suite locomo --split "$1" --embedder cache:gemma \
    --windows 4096,8192,16384 --conditions "$2" --text-rank "$3" --jobs 1 --tag "$4"
}
run "${1:-test}" limbo_v7 tfidf v7 && run "${1:-test}" limbo_vb3 bm25 vB3
