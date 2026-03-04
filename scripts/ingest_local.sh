#!/usr/bin/env bash
set -e
FILE="${1:-}"
if [ -z "$FILE" ]; then
  echo "Usage: ./scripts/ingest_local.sh path/to/file.pdf"
  exit 1
fi

curl -s -X POST "http://localhost:8000/ingest" \
  -F "file=@${FILE}" | jq .