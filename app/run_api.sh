#!/bin/bash
set -u
export QDRANT_HOST=127.0.0.1
export QDRANT_PORT=6333
export ACADEMIC_DB_PATH="/Users/hasan/Library/Application Support/nlp_academic_search/processed_academic_data.sqlite3"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export HF_HUB_DISABLE_SYMLINKS_WARNING=1
export TOKENIZERS_PARALLELISM=false
cd "/Users/hasan/Library/Application Support/nlp_academic_search/app"
exec /usr/bin/caffeinate -dims "/Users/hasan/Library/Application Support/nlp_academic_search/venv/bin/python" -u "/Users/hasan/Library/Application Support/nlp_academic_search/app/main.py" --api
