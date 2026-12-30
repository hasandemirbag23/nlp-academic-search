#!/bin/bash
set -u
cd "$HOME/Library/Application Support/nlp_academic_search/frontend"
exec /opt/homebrew/bin/node ./node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173
