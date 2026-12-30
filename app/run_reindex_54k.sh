#!/bin/bash
set -u
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=
cd "/Users/hasan/Library/Application Support/nlp_academic_search/app"
exec /usr/bin/caffeinate -dims "/Users/hasan/Library/Application Support/nlp_academic_search/venv/bin/python" -u "/Users/hasan/Library/Application Support/nlp_academic_search/app/reindex_qdrant_54k.py"
