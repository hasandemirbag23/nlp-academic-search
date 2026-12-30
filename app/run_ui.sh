#!/bin/bash
set -u
export QDRANT_HOST=127.0.0.1
export QDRANT_PORT=6333
export ACADEMIC_DB_PATH="/Users/hasan/Library/Application Support/nlp_academic_search/processed_academic_data.sqlite3"
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
cd "/Users/hasan/Library/Application Support/nlp_academic_search/app"
exec "/Users/hasan/Library/Application Support/nlp_academic_search/venv/bin/streamlit" run "/Users/hasan/Library/Application Support/nlp_academic_search/app/app.py" --server.port 8502 --server.address 127.0.0.1 --browser.gatherUsageStats false
