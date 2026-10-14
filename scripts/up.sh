#!/usr/bin/env bash
# One-shot local setup: Postgres in Docker, Python env, the Berakhot load, eval sets.
#   bash scripts/up.sh                         # demo license policy
#   bash scripts/up.sh --license-policy open   # extra args go to chavruta.load_kg
set -euo pipefail
cd "$(dirname "$0")/.."

[ -f .env ] || { echo "no .env: cp .env.example .env and set POSTGRES_PASSWORD"; exit 1; }
command -v docker >/dev/null || { echo "docker not found: install Docker Desktop"; exit 1; }
docker info >/dev/null 2>&1 || { echo "Docker is not running: start Docker Desktop, then re-run"; exit 1; }

echo "== postgres (pgvector/pgvector:pg16 on 127.0.0.1:${POSTGRES_PORT:-5434})"
docker compose up -d --wait

echo "== python env"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    PY="$c"; break
  fi
done
[ -n "$PY" ] || { echo "need Python 3.10+ (brew install python@3.12)"; exit 1; }
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/pip install -q -e '.[dev]'

echo "== migrations"
.venv/bin/python -m chavruta.migrate

echo "== load (first run downloads ~550 MB from the Sefaria export into .cache/)"
.venv/bin/python -m chavruta.load_kg "$@"

echo "== eval sets"
.venv/bin/python -m chavruta.eval.ground_truth
