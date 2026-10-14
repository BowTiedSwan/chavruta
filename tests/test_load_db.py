"""Loader transaction semantics against a real Postgres.

Runs only when TEST_DATABASE_URL points at a SCRATCH database (the test deletes kg.*):
    createdb chavruta_test && TEST_DATABASE_URL=postgresql://…/chavruta_test pytest
"""

import os
from pathlib import Path

import pytest

from chavruta.build import Rows
from chavruta.load_kg import write

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
MIGRATION = Path(__file__).resolve().parent.parent / "db" / "migrations" / "001_kg.sql"
META = {"subset": "test", "export": {}, "config": {}, "license_policy": "demo"}


def tiny_rows() -> Rows:
    r = Rows()
    r.works = [{"title": "Berakhot", "he_title": "ברכות", "categories": ["Talmud"], "is_seed": True, "complex": False,
                "base_titles": [], "era": None, "comp_date": None, "attrs": {}}]
    r.versions = [{"work": "Berakhot", "lang": "en", "version_title": "V", "role": "primary", "license": "CC0",
                   "source_url": None, "actual_language": "en", "segments": 2}]
    r.segments = [{"ref": f"Berakhot 2a:{i}", "work": "Berakhot", "section": "Berakhot 2a", "ord": i - 1,
                   "en": f"text {i}", "en_literal": None, "he": None, "he_plain": None, "en_version": "V",
                   "en_license": "CC0", "he_version": None, "he_license": None} for i in (1, 2)]
    r.nodes = ([{"id": "work:Berakhot", "type": "work", "label": "Berakhot", "work": "Berakhot", "degree": 0, "attrs": {}},
                {"id": "ref:Berakhot 2a", "type": "section", "label": "Berakhot 2a", "work": "Berakhot", "degree": 0, "attrs": {}}]
               + [{"id": f"ref:{s['ref']}", "type": "segment", "label": s["ref"], "work": "Berakhot", "degree": 1,
                   "attrs": {}} for s in r.segments])
    r.node_aliases = [{"node_id": "work:Berakhot", "alias": "Brachot", "lang": "en"}]
    r.edges = [{"subject_id": f"ref:{s['ref']}", "predicate": "part_of", "object_id": "ref:Berakhot 2a",
                "origin": "structure", "claim_id": None, "attrs": {}} for s in r.segments]
    r.edges.append({"subject_id": "ref:Berakhot 2a:1", "predicate": "link", "object_id": "ref:Berakhot 2a:2",
                    "origin": "sefaria", "claim_id": None, "attrs": {"link_type": ""}})
    return r


@pytest.fixture()
def conn():
    import psycopg
    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("drop schema if exists kg cascade")
        c.execute(MIGRATION.read_text())
    with psycopg.connect(URL) as c:
        yield c


def count(conn, table: str) -> int:
    return conn.execute(f"select count(*) from kg.{table}").fetchone()[0]


def test_reload_is_idempotent_and_keeps_embeddings(conn):
    write(conn, tiny_rows(), META)
    with conn.transaction():
        conn.execute("insert into kg.embeddings (ref, model, field, content_hash, embedding) "
                     "values ('Berakhot 2a:1', 'm', 'en', 'h', %s::vector)", ["[" + ",".join(["0.1"] * 1024) + "]"])
    write(conn, tiny_rows(), META)
    assert count(conn, "segments") == 2
    assert count(conn, "edges") == 3
    assert count(conn, "embeddings") == 1
    assert count(conn, "dataset_versions") == 2


def test_reviewed_claims_are_append_only(conn):
    write(conn, tiny_rows(), META)
    with conn.transaction():
        conn.execute("""insert into kg.claims (id, subject_id, predicate, object_id, sources, confidence, extracted_by,
                        reviewed_by, reviewed_at) values ('claim:t1', 'ref:Berakhot 2a:1', 'cites', 'ref:Berakhot 2a:2',
                        '{Berakhot 2a:1}', 'high', 'test', 'ruben', now())""")
    with pytest.raises(RuntimeError, match="append-only"):
        write(conn, tiny_rows(), META)
    assert count(conn, "claims") == 1          # rolled back: previous load still live
    assert count(conn, "dataset_versions") == 1
    write(conn, tiny_rows(), META, allow_history_loss=True)
    assert count(conn, "claims") == 0


def test_dangling_reference_rolls_back(conn):
    import psycopg
    write(conn, tiny_rows(), META)
    count(conn, "edges")                       # leaves an implicit transaction open: write() becomes a savepoint
    broken = tiny_rows()
    broken.edges.append({"subject_id": "ref:Nope 1:1", "predicate": "link", "object_id": "ref:Berakhot 2a:1",
                         "origin": "sefaria", "claim_id": None, "attrs": {}})
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        write(conn, broken, META)
    assert count(conn, "edges") == 3           # the previous load is untouched
    assert count(conn, "dataset_versions") == 1
