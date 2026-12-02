"""Server queries against a scratch database (TEST_DATABASE_URL) loaded with tiny rows."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_load_db import META, tiny_rows  # noqa: E402

from chavruta.load_kg import write  # noqa: E402
from chavruta.migrate import migrate  # noqa: E402

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture()
def conn(monkeypatch):
    import psycopg
    from psycopg.rows import dict_row
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("drop schema if exists kg cascade")
        c.execute("drop table if exists public.chavruta_migrations")
        migrate(c)
    rows = tiny_rows()
    rows.segments[0]["en"] = "From when does one recite Shema in the evening"
    rows.segments[1]["he"] = "מאימתי קורין את שמע בערבין"
    rows.segments[1]["he_plain"] = "מאימתי קורין את שמע בערבין"
    rows.edges.append({"subject_id": "ref:Berakhot 2a:1", "predicate": "ein_mishpat", "object_id": "ref:Berakhot 2a",
                       "origin": "sefaria", "claim_id": None, "attrs": {}})
    with psycopg.connect(URL) as c:
        write(c, rows, META)
        c.commit()
    monkeypatch.setenv("EMBED_API_KEY", "")
    with psycopg.connect(URL, row_factory=dict_row, autocommit=True) as c:
        yield c


def test_resolve_forms(conn):
    from chavruta.server.queries import resolve
    assert [s["ref"] for s in resolve(conn, "Berakhot 2a")["segments"]] == ["Berakhot 2a:1", "Berakhot 2a:2"]
    assert resolve(conn, "Berakhot 2a")["kind"] == "section"
    assert [s["ref"] for s in resolve(conn, "Berakhot 2a:2")["segments"]] == ["Berakhot 2a:2"]
    assert len(resolve(conn, "Berakhot 2a:1-2")["segments"]) == 2
    assert "error" in resolve(conn, "Nowhere 1:1")


def test_search_falls_back_to_keyword_without_a_key(conn):
    from chavruta.server.queries import search
    out = search(conn, "recite Shema evening")
    assert out["mode"] == "keyword (fallback)" and out["note"] == "EMBED_API_KEY is not set"
    assert out["results"][0]["ref"] == "Berakhot 2a:1"
    assert out["results"][0]["url"] == "https://www.sefaria.org/Berakhot.2a.1"
    he = search(conn, "קורין את שמע", mode="keyword")
    assert he["results"][0]["ref"] == "Berakhot 2a:2"


def test_trace_links_and_graph(conn):
    from chavruta.server.queries import links, passage_graph, trace_halakha
    t = trace_halakha(conn, "Berakhot 2a:1")
    assert t["count"] == 1 and list(t["codified_in"]) == ["Berakhot"]
    lk = links(conn, "Berakhot 2a:1")
    assert set(lk["links"]) == {"ein_mishpat", "link"}
    g = passage_graph(conn, "Berakhot 2a:1")
    assert {n["id"] for n in g["nodes"]} == {"ref:Berakhot 2a:1", "ref:Berakhot 2a:2", "ref:Berakhot 2a"}


def test_similar_passages_needs_embeddings(conn):
    from chavruta.server.queries import similar_passages
    out = similar_passages(conn, "Berakhot 2a:1")
    assert "error" in out and "embeddings" in out["error"]
