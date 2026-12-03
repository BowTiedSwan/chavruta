"""Unit and Postgres tests for Sefaria curated topic ontology import and MCP queries."""

import copy
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chavruta.topics import (  # noqa: E402
    build_topics,
    filter_curated_ref_links,
    match_authorities,
    match_terms,
)

CATALOG = {
    "shema": {
        "slug": "shema",
        "primaryTitle": {"en": "Shema", "he": "קריאת שמע"},
        "titles": [
            {"text": "Shema", "lang": "en", "primary": True},
            {"text": "קריאת שמע", "lang": "he", "primary": True},
            {"text": "Keriat Shema", "lang": "en"},
        ],
        "description": {"en": "Recitation of the Shema.", "he": "מצוות קריאת שמע."},
    },
    "prayer": {
        "slug": "prayer",
        "primaryTitle": {"en": "Prayer", "he": "תפילה"},
        "titles": [
            {"text": "Prayer", "lang": "en", "primary": True},
            {"text": "תפילה", "lang": "he", "primary": True},
            {"text": "Tefillah", "lang": "en"},
        ],
    },
    "mourning": {
        "slug": "mourning",
        "primaryTitle": {"en": "Mourning", "he": "אבל"},
        "titles": [
            {"text": "Mourning", "lang": "en", "primary": True},
            {"text": "אבל", "lang": "he", "primary": True},
            {"text": "Avelut", "lang": "en"},
        ],
    },
    "mourning-alt": {
        "slug": "mourning-alt",
        "primaryTitle": {"en": "Grief", "he": "צער"},
        "titles": [
            {"text": "Grief", "lang": "en", "primary": True},
            {"text": "אבל", "lang": "he"},
        ],
    },
    "midnight": {
        "slug": "midnight",
        "primaryTitle": {"en": "Midnight", "he": "חצות"},
        "titles": [
            {"text": "Midnight", "lang": "en", "primary": True},
            {"text": "חצות", "lang": "he", "primary": True},
        ],
    },
    "rabbi-eliezer": {
        "slug": "rabbi-eliezer",
        "primaryTitle": {"en": "Rabbi Eliezer ben Hyrcanus", "he": "רבי אליעזר"},
        "titles": [
            {"text": "Rabbi Eliezer ben Hyrcanus", "lang": "en", "primary": True},
            {"text": "Rabbi Eliezer", "lang": "en"},
            {"text": "רבי אליעזר", "lang": "he", "primary": True},
        ],
        "subclass": "person",
        "description": {"en": "Second-generation Tanna."},
    },
    "rabbi-elazar": {
        "slug": "rabbi-elazar",
        "primaryTitle": {"en": "Rabbi Elazar", "he": "רבי אלעזר"},
        "titles": [
            {"text": "Rabbi Elazar", "lang": "en", "primary": True},
            {"text": "רבי אלעזר", "lang": "he", "primary": True},
        ],
        "subclass": "person",
    },
    "beit-hillel": {
        "slug": "beit-hillel",
        "primaryTitle": {"en": "Beit Hillel", "he": "בית הלל"},
        "titles": [
            {"text": "Beit Hillel", "lang": "en", "primary": True},
            {"text": "בית הלל", "lang": "he", "primary": True},
        ],
    },
    "shamai-concept": {
        "slug": "shamai-concept",
        "primaryTitle": {"en": "Rava", "he": "רבא-מושג"},
        "titles": [{"text": "Rava", "lang": "en", "primary": True}],
        # NOT subclass == person/author
    },
    "rashi": {
        "slug": "rashi",
        "primaryTitle": {"en": "Rashi", "he": "רש\"י"},
        "titles": [{"text": "Rashi", "lang": "en", "primary": True}],
        "subclass": "author",
        "description": {"en": "Medieval French commentator."},
    },
    "rabbis": {
        "slug": "rabbis",
        "primaryTitle": {"en": "Rabbis", "he": "חכמים"},
        "titles": [
            {"text": "Rabbis", "lang": "en", "primary": True},
            {"text": "Rabbi", "lang": "en"},
        ],
    },
    "malkhut1": {
        "slug": "malkhut1",
        "primaryTitle": {"en": "Malkhut (Kabbalah)", "he": "מלכות"},
        "titles": [{"text": "Malkhut (Kabbalah)", "lang": "en", "primary": True}],
    },
}


def test_filter_curated_ref_links_excludes_user_sheets_and_expands():
    raw = [
        {
            "topic": "shema",
            "is_sheet": False,
            "dataSource": {"slug": "aspaklaria", "en": "Aspaklaria"},
            "anchorRef": "Berakhot 2a:1-2",
            "anchorRefExpanded": ["Berakhot 2a:1", "Berakhot 2a:2"],
        },
        {
            "topic": "prayer",
            "is_sheet": False,
            "dataSource": {"slug": "sefaria-users", "en": "Sefaria Users"},
            "anchorRef": "Berakhot 2a:1",
            "anchorRefExpanded": ["Berakhot 2a:1"],
        },
        {
            "topic": "midnight",
            "is_sheet": True,
            "dataSource": {"slug": "sefaria", "en": "Sefaria"},
            "anchorRef": "Berakhot 2a:2",
            "anchorRefExpanded": ["Berakhot 2a:2"],
        },
        {
            "topic": "prayer",
            "is_sheet": False,
            "dataSource": {"slug": "sefaria", "en": "Sefaria"},
            "anchorRef": "Berakhot 99a:1",
            "anchorRefExpanded": ["Berakhot 99a:1"],
        },
    ]
    kept = filter_curated_ref_links(raw, valid_refs={"Berakhot 2a:1", "Berakhot 2a:2"})
    assert len(kept) == 2
    assert {k["ref"] for k in kept} == {"Berakhot 2a:1", "Berakhot 2a:2"}
    assert all(k["topic"] == "shema" and k["data_source"] == "Aspaklaria" for k in kept)


def test_match_terms_disambiguates_homonym_via_sugya_cooccurrence():
    terms = [
        {"id": "term:avel", "label": "אבל (avel)", "he": "אבל", "aliases_en": ["avel"], "aliases_he": ["אבל"]},
        {"id": "term:chatzot", "label": "חצות (chatzot)", "he": "חצות", "aliases_en": ["chatzot"], "aliases_he": ["חצות"]},
        {"id": "term:malkhut", "label": "malkhut", "he": "", "aliases_en": ["malkhut"], "aliases_he": []},
        {"id": "term:dropped", "label": "תפילה (tefillah)", "he": "תפילה", "aliases_en": [], "aliases_he": []},
    ]
    # Both `mourning` and `mourning-alt` carry Hebrew alias אבל, but only `mourning` is linked to the sugya
    matches, ambiguous = match_terms(
        terms,
        term_sugya_topics={"term:avel": {"mourning"}},
        catalog=CATALOG,
        person_slugs={"rabbi-eliezer", "rabbi-elazar", "rashi"},
        drop={"dropped"},
    )
    assert matches["avel"]["topic"] == "mourning"
    assert matches["avel"]["method"] == "sugya_confirmed"
    assert matches["chatzot"]["topic"] == "midnight"
    assert matches["chatzot"]["method"] == "exact_primary_title"
    assert "malkhut" not in matches  # parenthetical "Malkhut (Kabbalah)" must not match generic "malkhut"
    assert "dropped" not in matches
    assert ambiguous == {}


def test_match_authorities_requires_person_subclass_and_distinguishes_names():
    authorities = [
        {"id": "authority:rabbi-eliezer", "label": "Rabbi Eliezer", "aliases_en": [], "aliases_he": []},
        {"id": "authority:rabbi-elazar", "label": "Rabbi Elazar", "aliases_en": [], "aliases_he": []},
        {"id": "authority:beit-hillel", "label": "Beit Hillel", "aliases_en": [], "aliases_he": []},
        {"id": "authority:rashi", "label": "Rashi", "aliases_en": [], "aliases_he": []},
        {"id": "authority:rabbi", "label": "Rabbi", "aliases_en": [], "aliases_he": []},
        {"id": "authority:rabbis", "label": "the Rabbis", "aliases_en": [], "aliases_he": []},
        {"id": "authority:rava", "label": "Rava", "aliases_en": [], "aliases_he": []},
        {"id": "authority:stam", "label": "stam", "aliases_en": [], "aliases_he": []},
    ]
    matches, ambiguous = match_authorities(authorities, CATALOG, details=CATALOG)
    assert matches["rabbi-eliezer"]["topic"] == "rabbi-eliezer"
    assert matches["rabbi-elazar"]["topic"] == "rabbi-elazar"
    assert matches["beit-hillel"]["topic"] == "beit-hillel"
    assert matches["rashi"]["topic"] == "rashi"
    assert matches["rabbis"]["topic"] == "rabbis"
    assert "rabbi" not in matches  # singular "Rabbi" must not map to collective "rabbis"
    assert "rava" not in matches  # shamai-concept lacks subclass == 'person'/'author'
    assert "stam" not in matches
    assert ambiguous == {}


def test_build_topics_merges_sources_and_drops_dangling_refs():
    snap = {
        "topics": {
            "shema": {"slug": "shema", "en": "Shema", "he": "קריאת שמע",
                      "titles_en": ["Shema", "Keriat Shema"], "titles_he": ["קריאת שמע"],
                      "subclass": None, "description_en": "Recitation of Shema.", "description_he": None},
            "prayer": {"slug": "prayer", "en": "Prayer", "he": "תפילה",
                       "titles_en": ["Prayer"], "titles_he": ["תפילה"],
                       "subclass": None, "description_en": None, "description_he": None},
            "rabbi-eliezer": {"slug": "rabbi-eliezer", "en": "Rabbi Eliezer", "he": "רבי אליעזר",
                              "titles_en": ["Rabbi Eliezer"], "titles_he": ["רבי אליעזר"],
                              "subclass": "person", "description_en": "Second-generation Tanna.", "description_he": None},
        },
        "ref_links": [
            {"ref": "Berakhot 2a:1", "topic": "shema", "data_source": "Aspaklaria", "data_source_slug": "aspaklaria", "anchor_ref": "Berakhot 2a:1"},
            {"ref": "Berakhot 2a:1", "topic": "shema", "data_source": "Sefaria", "data_source_slug": "sefaria", "anchor_ref": "Berakhot 2a:1-2"},
            {"ref": "Berakhot 99a:1", "topic": "shema", "data_source": "Sefaria", "data_source_slug": "sefaria", "anchor_ref": "Berakhot 99a:1"},
        ],
        "hierarchy": [
            {"from": "shema", "predicate": "displays_under", "to": "prayer", "data_source": "sefaria"},
        ],
        "term_links": {"keriat-shema": {"topic": "shema", "method": "sugya_confirmed", "matched_on": "he:קריאת שמע"}},
        "authority_links": {"rabbi-eliezer": {"topic": "rabbi-eliezer", "method": "person_title", "matched_on": "en:rabbi eliezer"}},
    }
    existing = {"ref:Berakhot 2a:1", "term:keriat-shema", "authority:rabbi-eliezer"}
    tr = build_topics(snap, existing)
    assert {n["id"] for n in tr.nodes} == {"topic:shema", "topic:prayer", "topic:rabbi-eliezer"}
    about = [e for e in tr.edges if e["predicate"] == "about"]
    assert len(about) == 1
    assert about[0]["attrs"]["data_sources"] == ["Aspaklaria", "Sefaria"]
    assert {(e["subject_id"], e["predicate"], e["object_id"]) for e in tr.edges} == {
        ("ref:Berakhot 2a:1", "about", "topic:shema"),
        ("topic:shema", "displays_under", "topic:prayer"),
        ("term:keriat-shema", "maps_to_topic", "topic:shema"),
        ("authority:rabbi-eliezer", "same_as", "topic:rabbi-eliezer"),
    }


# ---------------------------------------------------------------- database

URL = os.environ.get("TEST_DATABASE_URL")
db = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture()
def conn():
    import psycopg
    from psycopg.rows import dict_row
    from test_claims import SEGS, TRACE
    from test_load_db import META, tiny_rows

    from chavruta.claims import from_database, replace_layer as replace_claims
    from chavruta.load_kg import write
    from chavruta.migrate import migrate

    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("drop schema if exists kg cascade")
        c.execute("drop table if exists public.chavruta_migrations")
        migrate(c)
    rows = tiny_rows()
    for seg in rows.segments:
        seg.update(SEGS[seg["ref"]])
    with psycopg.connect(URL) as c:
        write(c, rows, META)
        cr = from_database(c, [("berakhot-2a.json", copy.deepcopy(TRACE))])
        replace_claims(c, cr)
        c.commit()
    with psycopg.connect(URL, row_factory=dict_row) as c:
        yield c


@db
def test_topics_layer_and_mcp_queries(conn):
    from test_claims import TRACE

    from chavruta.claims import from_database, replace_layer as replace_claims
    from chavruta.server.queries import links, node_claims, passage_graph, search_nodes
    from chavruta.topics import replace_layer as replace_topics

    existing = {r["id"] for r in conn.execute("select id from kg.nodes").fetchall()}
    snap = {
        "topics": {
            "shema": {"slug": "shema", "en": "Shema", "he": "קריאת שמע",
                      "titles_en": ["Shema"], "titles_he": ["קריאת שמע"],
                      "subclass": None, "description_en": "Recitation of the Shema.", "description_he": None},
            "prayer": {"slug": "prayer", "en": "Prayer", "he": "תפילה",
                       "titles_en": ["Prayer"], "titles_he": ["תפילה"],
                       "subclass": None, "description_en": "Jewish liturgy.", "description_he": None},
            "rabbi-eliezer": {"slug": "rabbi-eliezer", "en": "Rabbi Eliezer", "he": "רבי אליעזר",
                              "titles_en": ["Rabbi Eliezer"], "titles_he": ["רבי אליעזר"],
                              "subclass": "person", "description_en": "Second-generation Tanna.", "description_he": None},
        },
        "ref_links": [
            {"ref": "Berakhot 2a:1", "topic": "shema", "data_source": "Aspaklaria", "data_source_slug": "aspaklaria", "anchor_ref": "Berakhot 2a:1"},
        ],
        "hierarchy": [
            {"from": "shema", "predicate": "displays_under", "to": "prayer", "data_source": "sefaria"},
        ],
        "term_links": {"chatzot": {"topic": "shema", "method": "sugya_confirmed", "matched_on": "he:חצות"}},
        "authority_links": {"rabbi-eliezer": {"topic": "rabbi-eliezer", "method": "person_title", "matched_on": "en:rabbi eliezer"}},
    }
    tr = build_topics(snap, existing)
    got = replace_topics(conn, tr)
    conn.commit()
    assert got == tr.counts()
    # Idempotent reload
    assert replace_topics(conn, tr) == tr.counts()
    conn.commit()

    # search_nodes finds topic by English and Hebrew
    hits = search_nodes(conn, "קריאת שמע", type="topic")
    assert any(h["id"] == "topic:shema" for h in hits)

    # links() surfaces curated `about` topic with data_source
    lk = links(conn, "Berakhot 2a:1", predicates=["about"])
    assert len(lk["links"]["about"]) == 1
    assert lk["links"]["about"][0]["ref"] == "topic:shema"
    assert lk["links"]["about"][0]["data_source"] == "Aspaklaria"

    # node_claims on topic, authority, and term
    tc = node_claims(conn, "topic:shema")
    assert tc["node"]["sefaria_url"] == "https://www.sefaria.org/topics/shema"
    assert tc["displays_under"][0]["id"] == "topic:prayer"
    assert tc["about_segment_count"] == 1
    assert tc["linked_terms"][0]["id"] == "term:chatzot"

    ac = node_claims(conn, "authority:rabbi-eliezer")
    assert ac["sefaria_topic"]["id"] == "topic:rabbi-eliezer"
    assert "Tanna" in ac["sefaria_topic"]["description_en"]

    term_c = node_claims(conn, "term:chatzot")
    assert term_c["sefaria_topics"][0]["id"] == "topic:shema"

    # passage_graph accepts topic: root
    g = passage_graph(conn, "topic:shema", depth=1)
    assert "topic:prayer" in {n["id"] for n in g["nodes"]}
    assert "ref:Berakhot 2a:1" in {n["id"] for n in g["nodes"]}

    # Re-running claims.replace_layer after topics (even if a linked term is removed) stays FK-clean
    t2 = copy.deepcopy(TRACE)
    t2["terms"] = []
    cr2 = from_database(conn, [("berakhot-2a.json", t2)])
    replace_claims(conn, cr2)
    conn.commit()
    assert conn.execute("select count(*) as n from kg.edges where predicate = 'maps_to_topic'").fetchone()["n"] == 0
