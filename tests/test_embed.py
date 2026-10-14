"""chavruta.embed against a fake endpoint and a scratch database (TEST_DATABASE_URL)."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fake_embeddings import Handler, serve  # noqa: E402
from test_load_db import META, count, tiny_rows  # noqa: E402

from chavruta.load_kg import write  # noqa: E402
from chavruta.migrate import migrate  # noqa: E402

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture()
def env(monkeypatch):
    import psycopg
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("drop schema if exists kg cascade")
        c.execute("drop table if exists public.chavruta_migrations")
        migrate(c)
    srv, port = serve()
    monkeypatch.setenv("EMBED_BASE_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("EMBED_API_KEY", "test")
    monkeypatch.setenv("EMBED_MODEL", "fake")
    with psycopg.connect(URL) as c:
        write(c, tiny_rows(), META)
        c.commit()
    yield
    srv.shutdown()


def test_embed_is_resumable_and_hash_checked(env):
    import psycopg

    from chavruta.embed import main
    Handler.calls = 0
    assert main(["--database-url", URL, "--batch-size", "1"]) == 0
    assert Handler.calls == 2
    with psycopg.connect(URL) as c:
        assert count(c, "embeddings") == 2
    assert main(["--database-url", URL]) == 0        # nothing pending
    assert Handler.calls == 2
    rows = tiny_rows()
    rows.segments[0]["en"] = "changed text"
    with psycopg.connect(URL) as c:
        write(c, rows, META)                          # reload keeps embeddings, text changed
        c.commit()
    assert main(["--database-url", URL]) == 0
    assert Handler.calls == 3                         # only the changed segment
    with psycopg.connect(URL) as c:
        assert count(c, "embeddings") == 2


def test_migrate_baselines_and_is_idempotent(env):
    import psycopg
    with psycopg.connect(URL, autocommit=True) as c:
        assert migrate(c) == []
        names = [r[0] for r in c.execute("select name from public.chavruta_migrations order by name")]
    assert names == sorted(p.name for p in (Path(__file__).resolve().parent.parent / "db" / "migrations").glob("*.sql"))
