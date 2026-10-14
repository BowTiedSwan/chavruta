"""Environment: repo .env, database URL, cache dir (same resolution order as morpheus-comms)."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def dotenv() -> dict[str, str]:
    path = REPO / ".env"
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip()] = v.strip().strip("'\"")
    return out


def env() -> dict[str, str]:
    return {**dotenv(), **os.environ}


def database_url(cli: str | None = None) -> str:
    """--database-url > DATABASE_URL > POSTGRES_* (env or repo .env) on 127.0.0.1."""
    if cli:
        return cli
    e = env()
    if e.get("DATABASE_URL"):
        return e["DATABASE_URL"]
    pw = e.get("POSTGRES_PASSWORD")
    if not pw:
        raise SystemExit("no database url: pass --database-url or set DATABASE_URL / POSTGRES_PASSWORD in .env")
    user = e.get("POSTGRES_USER", "chavruta")
    name = e.get("POSTGRES_DB", "chavruta")
    host = e.get("POSTGRES_HOST", "127.0.0.1")
    port = e.get("POSTGRES_PORT", "5434")
    return f"postgresql://{user}:{pw}@{host}:{port}/{name}"


def cache_dir() -> Path:
    p = Path(env().get("SEFARIA_CACHE_DIR", ".cache/sefaria"))
    if not p.is_absolute():
        p = REPO / p
    p.mkdir(parents=True, exist_ok=True)
    return p
