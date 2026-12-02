"""content/sugyot traces -> kg nodes, claims and edges."""

import copy
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chavruta.claims import ClaimLoadError, build_claims, slug, speaker  # noqa: E402

SEGS = {
    "Berakhot 2a:1": {"he": "מֵאֵימָתַי קוֹרִין אֶת שְׁמַע בְּעַרְבִין", "en_literal": "From when does one recite Shema in the evening?",
                      "en": "From when does one recite Shema in the evening? From the time the priests enter."},
    "Berakhot 2a:2": {"he": "וחכמים אומרים: עד חצות.", "en_literal": "The Rabbis say: until midnight.",
                      "en": "The Rabbis say: The time for the recitation of the evening Shema is until midnight."},
}
REFS = {f"ref:{r}" for r in SEGS} | {"ref:Berakhot 2a", "work:Berakhot"}


def mv(id, seg, kind, who, he, responds=(), verified=True):
    return {"id": id, "segment_ref": seg, "kind": kind, "speaker": who, "speaker_era": "tanna", "quote_aramaic": he,
            "quote_en": "", "summary": f"summary {id}", "responds_to": list(responds), "cites": [], "verified": verified}


TRACE = {
    "ref": "Berakhot 2a", "segments": list(SEGS), "model": "m", "pipeline_version": "0.1.0", "topic": "evening Shema",
    "moves": [mv("M1", "Berakhot 2a:1", "mishnah", "stam", "מאימתי קורין את שמע"),
              mv("M2", "Berakhot 2a:2", "statement", "the Rabbis", "אומרים עד חצות"),
              mv("M3", "Berakhot 2a:2", "challenge", "Rabbi Eliezer", "וחכמים אומרים", ["M2"]),
              mv("M4", "Berakhot 2a:1", "answer", "stam", "לא כתוב כאן", ["M3"], verified=False),
              mv("M5", "Berakhot 2a:2", "answer", "R. Yehoshua", "עד חצות", ["M3"])],
    "threads": [{"id": "T1", "question": "q", "move_ids": ["M1", "M2", "M3"]}],
    "disputes": [
        {"id": "D1", "question": "until when", "status": "stands", "resolution": "r", "distinction": "",
         "resolution_move_ids": [], "positions": [
             {"holder": "Rabbi Eliezer", "holder_era": "tanna", "view": "first watch", "move_ids": ["M3"]},
             {"holder": "the Rabbis", "holder_era": "tanna", "view": "midnight", "move_ids": ["M2"]}]},
        {"id": "D2", "question": "dropped", "status": "unclear", "resolution": "", "resolution_move_ids": [], "positions": [
            {"holder": "stam", "holder_era": "stam", "view": "v", "move_ids": ["M4"]},
            {"holder": "the Rabbis", "holder_era": "tanna", "view": "v", "move_ids": ["M2"]}]}],
    "inferences": [{"move_id": "M5", "kind": "kal_vachomer", "premise_move_ids": ["M2", "M4"], "explanation": "e",
                    "valid_by_its_own_rules": "yes", "dayo_applies": False},
                   {"move_id": "M4", "kind": "sevara", "premise_move_ids": [], "explanation": "e", "valid_by_its_own_rules": "yes"}],
    "terms": [{"term": "chatzot", "kind": "concept", "aramaic": "חצות", "meaning_here": "midnight", "move_ids": ["M2"]},
              {"term": "kal va-chomer", "kind": "concept", "aramaic": "קל וחומר", "meaning_here": "a fortiori", "move_ids": []},
              {"term": "amar", "kind": "formula", "aramaic": "אומרים", "meaning_here": "says", "move_ids": ["M2"]}],
    "synthesis": {"summary": "s", "open_questions": [], "reading_notes": []},
    "stats": {"moves": 5, "verified_moves": 4},
    "review": {"status": "unreviewed", "reviewer": None, "reviewed_at": None, "notes": ""},
}


def build(trace=TRACE, segs=SEGS, existing=REFS):
    return build_claims([("berakhot-2a.json", trace)], segs, set(existing))


def test_slug_and_speaker():
    assert slug("Kal va-Ḥomer") == "kal-va-homer"
    assert slug("רבי אליעזר").startswith("h") and slug("רבי אליעזר") == slug("רבי אליעזר")
    assert speaker("R. Yehoshua") == ("rabbi-yehoshua", "Rabbi Yehoshua")
    assert speaker("the Rabbis") == ("rabbis", "the Rabbis")
    assert speaker("Stam")[0] == "stam" and speaker("unknown") is None
    assert speaker("stam", "tanna")[0] == "stam-tannaitic" and speaker("stam", "stam")[0] == "stam"


def test_trace_becomes_nodes_claims_and_edges():
    cr = build()
    ids = {c["id"] for c in cr.claims}
    assert ids == {"claim:berakhot-2a-m3-challenges-m2", "claim:berakhot-2a-m5-answers-m3",
                   "claim:berakhot-2a-d1-p1", "claim:berakhot-2a-d1-p2",
                   "claim:berakhot-2a-m5-derived-via-kal-vachomer", "claim:berakhot-2a-uses-chatzot"}
    assert all(re.fullmatch(r"claim:[a-z0-9]+(-[a-z0-9]+)*", i) for i in ids)
    nodes = {n["id"]: n for n in cr.nodes}
    assert {"sugya:berakhot-2a", "dispute:berakhot-2a-d1", "authority:rabbi-eliezer", "authority:rabbis",
            "authority:rabbi-yehoshua", "term:kal-vachomer", "term:chatzot"} <= set(nodes)
    assert "dispute:berakhot-2a-d2" not in nodes          # only one position left on verified moves
    assert "authority:stam" not in nodes                  # stam only appears in skipped moves here
    sugya = nodes["sugya:berakhot-2a"]["attrs"]
    assert [m["verified"] for m in sugya["moves"]] == [True, True, True, False, True] and "stages" not in sugya
    ch = next(c for c in cr.claims if c["predicate"] == "challenges")
    assert (ch["subject_id"], ch["object_id"]) == ("authority:rabbi-eliezer", "authority:rabbis")
    assert ch["sources"] == ["Berakhot 2a:2"] and ch["quote"] == "וחכמים אומרים" and ch["confidence"] == "medium"
    inf = next(c for c in cr.claims if c["predicate"] == "derived_via")
    assert inf["subject_id"] == "ref:Berakhot 2a:2" and inf["attrs"]["premise_move_ids"] == ["M2"]
    covers = [e for e in cr.edges if e["predicate"] == "covers"]
    assert {e["object_id"] for e in covers} == REFS - {"ref:Berakhot 2a", "work:Berakhot"}
    assert all(e["origin"] == "chavruta" for e in cr.edges)
    assert any(w["issue"].startswith("term skipped") for w in cr.warnings.rows())
    assert {"node_id": "term:kal-vachomer", "alias": "קל וחומר", "lang": "he"} in cr.node_aliases
    assert "term:amar" not in nodes and cr.stats["terms_formula_kept_in_sugya_only"] == 1


def test_existing_authority_is_reused():
    cr = build(existing=REFS | {"authority:rabbi-eliezer"})
    assert "authority:rabbi-eliezer" not in {n["id"] for n in cr.nodes}
    assert any(c["subject_id"] == "authority:rabbi-eliezer" for c in cr.claims)


def test_verified_quote_that_no_longer_matches_fails_the_load():
    segs = copy.deepcopy(SEGS)
    segs["Berakhot 2a:2"]["he"] = "וחכמים אומרים עד הבוקר"
    with pytest.raises(ClaimLoadError, match="M2 was verified but no longer matches"):
        build(segs=segs)


def test_missing_segment_fails_the_load():
    with pytest.raises(ClaimLoadError, match="not in the loaded corpus"):
        build(segs={"Berakhot 2a:1": SEGS["Berakhot 2a:1"]})


def test_overlapping_traces_fail_the_load():
    other = copy.deepcopy(TRACE)
    other["ref"] = "Berakhot 2a:2"
    other["segments"] = ["Berakhot 2a:2"]
    with pytest.raises(ClaimLoadError, match="overlaps berakhot-2a.json"):
        build_claims([("berakhot-2a.json", TRACE), ("berakhot-2a-2.json", other)], SEGS, set(REFS))


def test_joint_speakers_chains_aliases_and_single_holder_disputes():
    t = copy.deepcopy(TRACE)
    t["moves"][2]["speaker"] = "Rav and Shmuel"                    # M3 challenges M2
    t["moves"][1]["speaker"] = "the Sages"                         # M2: alias of the Rabbis
    t["moves"][4]["speaker"] = "Rabbi Zerika said that Rabbi Ami"  # M5 answers M3
    t["disputes"].append({"id": "D3", "question": "two statements of one sage", "status": "reconciled_by_distinction",
                          "resolution": "", "resolution_move_ids": [], "positions": [
                              {"holder": "Rabbi Eliezer", "holder_era": "tanna", "view": "a", "move_ids": ["M3"]},
                              {"holder": "Rabbi Eliezer", "holder_era": "tanna", "view": "b", "move_ids": ["M5"]}]})
    cr = build(t)
    ch = sorted((c["id"], c["subject_id"], c["object_id"]) for c in cr.claims if c["predicate"] == "challenges")
    assert ch == [("claim:berakhot-2a-m3-challenges-m2-1", "authority:rav", "authority:rabbis"),
                  ("claim:berakhot-2a-m3-challenges-m2-2", "authority:shmuel", "authority:rabbis")]
    ans = [c for c in cr.claims if c["predicate"] == "answers"]
    assert {c["subject_id"] for c in ans} == {"authority:rabbi-zerika"}
    assert ans[0]["attrs"]["in_the_name_of"] == ["Rabbi Ami"]
    assert "dispute:berakhot-2a-d3" not in {n["id"] for n in cr.nodes}
    assert cr.stats["disputes_dropped_single_holder"] == 1


def test_term_map_merges_variants_and_drops_non_concepts():
    t = copy.deepcopy(TRACE)
    t["terms"].append({"term": "chatzot laylah", "kind": "concept", "aramaic": "עד חצות", "meaning_here": "m", "move_ids": ["M2"]})
    t["terms"].append({"term": "kedei leharchik", "kind": "concept", "aramaic": "אומרים עד", "meaning_here": "m", "move_ids": []})
    tm = {"canonical": {"chatzot-laylah": "chatzot"}, "labels": {"chatzot": "chatzot"}, "drop": ["kedei-leharchik"]}
    cr = build_claims([("berakhot-2a.json", t)], SEGS, set(REFS), tm)
    uses = sorted(c["object_id"] for c in cr.claims if c["predicate"] == "uses_term")
    assert uses == ["term:chatzot"] and cr.stats["terms_dropped_by_map"] == 1
    assert {"node_id": "term:chatzot", "alias": "chatzot laylah", "lang": "en"} in cr.node_aliases
    # a slug the map has ruled on is not folded into another by its Aramaic
    t2 = copy.deepcopy(TRACE)
    t2["terms"].append({"term": "zeman chatzot", "kind": "concept", "aramaic": "חצות", "meaning_here": "m", "move_ids": []})
    cr2 = build_claims([("berakhot-2a.json", t2)], SEGS, set(REFS), {"seen": ["zeman-chatzot", "chatzot"]})
    assert {"term:chatzot", "term:zeman-chatzot"} <= {n["id"] for n in cr2.nodes}


def test_hierarchy_becomes_hebrew_labels_topics_and_broader_edges():
    tm = {"he": {"chatzot": "חצות", "kal-vachomer": "קל וחומר"}, "broader": {"chatzot": ["zmanei-keriat-shema"]},
          "topics": {"zmanei-keriat-shema": {"label": "zmanei keriat shema", "he": "זמני קריאת שמע", "gloss": "times"}}}
    cr = build_claims([("berakhot-2a.json", TRACE)], SEGS, set(REFS), tm)
    nodes = {n["id"]: n for n in cr.nodes}
    assert nodes["term:chatzot"]["label"] == "חצות (chatzot)" and nodes["term:chatzot"]["attrs"]["he"] == "חצות"
    assert nodes["term:zmanei-keriat-shema"]["attrs"]["level"] == "topic"
    assert nodes["term:zmanei-keriat-shema"]["label"] == "זמני קריאת שמע (zmanei keriat shema)"
    assert {"subject_id": "term:chatzot", "predicate": "broader", "object_id": "term:zmanei-keriat-shema",
            "origin": "chavruta", "claim_id": None, "attrs": {}} in cr.edges
    assert {"node_id": "term:chatzot", "alias": "chatzot", "lang": "en"} in cr.node_aliases
    assert cr.stats["topics"] == 1 and cr.stats["broader_edges"] == 1


def test_review_states():
    t = copy.deepcopy(TRACE)
    t["review"]["status"] = "reviewed"
    with pytest.raises(ClaimLoadError, match="needs reviewer"):
        build(t)
    t["review"].update(reviewer="ruben", reviewed_at="2026-10-14T10:00:00Z")
    cr = build(t)
    assert all(c["reviewed_by"] == "ruben" and c["confidence"] == "high" for c in cr.claims)
    assert all(e["origin"] == "reviewed" for e in cr.edges)
    t["review"]["status"] = "rejected"
    assert build(t).claims == []


def test_rejected_move_is_left_out():
    t = copy.deepcopy(TRACE)
    t["moves"][2]["rejected"] = True        # M3
    ids = {c["id"] for c in build(t).claims}
    assert not any("challenges" in i or "d1" in i or "answers" in i for i in ids)


def test_dispute_edges_distinguish_genuine_vs_reconciled_and_lenses_coexist():
    gemara = copy.deepcopy(TRACE)
    gemara["disputes"][0]["status"] = "reconciled_by_distinction"
    gemara["disputes"][0]["distinction"] = "one speaks of Torah obligation, the other of rabbinic fence"

    rashi = copy.deepcopy(TRACE)
    rashi["lens"] = "rashi"
    rashi["lens_segments"] = ["Rashi on Berakhot 2a:2:1"]
    rashi["terms"][0]["defined_by"] = "Rashi"
    rashi["terms"][0]["meaning_here"] = "rabbinic fence to prevent negligence"
    segs = {**SEGS, "Rashi on Berakhot 2a:2:1": {"he": "עד חצות כדי להרחיק", "en": "until midnight", "en_literal": ""}}
    existing = set(REFS) | {"ref:Rashi on Berakhot 2a:2:1"}

    cr = build_claims([("berakhot-2a.json", gemara), ("berakhot-2a.rashi.json", rashi)], segs, existing)
    assert all(re.fullmatch(r"claim:[a-z0-9]+(-[a-z0-9]+)*", c["id"]) for c in cr.claims)
    node_ids = {n["id"] for n in cr.nodes}
    assert {"sugya:berakhot-2a", "sugya:berakhot-2a-lens-rashi"} <= node_ids
    preds = {e["predicate"] for e in cr.edges}
    assert {"reconciled_by_distinction", "disputes_genuinely"} <= preds
    defines = [c for c in cr.claims if c["predicate"] == "defines"]
    assert len(defines) == 1 and defines[0]["subject_id"] == "authority:rashi" and defines[0]["object_id"] == "term:chatzot"

    # Two traces with the SAME non-gemara lens overlapping a segment still fail the load
    rashi2 = copy.deepcopy(rashi)
    rashi2["ref"] = "Berakhot 2a:2"
    rashi2["segments"] = ["Berakhot 2a:2"]
    with pytest.raises(ClaimLoadError, match="overlaps berakhot-2a.rashi.json"):
        build_claims([("berakhot-2a.rashi.json", rashi), ("berakhot-2a-2.rashi.json", rashi2)], segs, existing)


# ---------------------------------------------------------------- database

URL = os.environ.get("TEST_DATABASE_URL")
db = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


@pytest.fixture()
def conn():
    import psycopg
    from psycopg.rows import dict_row
    from test_load_db import META, tiny_rows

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
        c.commit()
    with psycopg.connect(URL, row_factory=dict_row) as c:
        yield c


def load(conn, trace, **kw):
    from chavruta.claims import from_database, replace_layer
    cr = from_database(conn, [("berakhot-2a.json", trace)])
    replace_layer(conn, cr, **kw)
    conn.commit()
    return cr


@db
def test_replace_layer_and_server_queries(conn):
    from chavruta.server.queries import dataset_status, node_claims, passage_graph, sugya_map
    load(conn, TRACE)
    cr = load(conn, TRACE)  # idempotent
    assert conn.execute("select count(*) as n from kg.claims").fetchone()["n"] == len(cr.claims)
    assert conn.execute("select count(*) as n from kg.edges where origin = 'sefaria'").fetchone()["n"] == 1

    out = sugya_map(conn, "Berakhot 2a:2")
    assert out["count"] == 1 and out["sugyot"][0]["topic"] == "evening Shema"
    assert [m["id"] for m in out["sugyot"][0]["moves"]] == ["M1", "M2", "M3", "M5"]
    assert len(sugya_map(conn, "Berakhot 2a", include_unverified=True)["sugyot"][0]["moves"]) == 5

    eli = node_claims(conn, "authority:rabbi-eliezer")
    assert eli["by_predicate"] == {"challenges": 1, "holds": 1, "answers": 1}
    assert node_claims(conn, "term:kal-vachomer")["claims"][0]["kind"] == "kal_vachomer"
    assert "error" in node_claims(conn, "authority:nobody")

    g = passage_graph(conn, "sugya:berakhot-2a", depth=1)
    assert "dispute:berakhot-2a-d1" in {n["id"] for n in g["nodes"]}
    assert dataset_status(conn)["chavruta"]["sugyot"] == 1

    from chavruta.server.queries import search_nodes
    assert search_nodes(conn, "קל וחומר")[0]["id"] == "term:kal-vachomer"


@db
def test_lenses_compare_and_expand_hubs_in_db(conn):
    from chavruta.claims import from_database, replace_layer
    from chavruta.server.queries import compare_lenses, node_claims, passage_graph, sugya_map

    gemara = copy.deepcopy(TRACE)
    gemara["moves"][2]["in_the_name_of"] = ["Rabbi Yehoshua"]
    rashi = copy.deepcopy(TRACE)
    rashi["lens"] = "rashi"
    rashi["terms"][0]["defined_by"] = "Rashi"
    rashi["terms"][0]["meaning_here"] = "midnight as a rabbinic fence"

    cr = from_database(conn, [("berakhot-2a.json", gemara), ("berakhot-2a.rashi.json", rashi)])
    replace_layer(conn, cr)
    conn.commit()

    only_rashi = sugya_map(conn, "Berakhot 2a:2", lens="rashi")
    assert only_rashi["count"] == 1 and only_rashi["sugyot"][0]["lens"] == "rashi"
    only_gemara = sugya_map(conn, "Berakhot 2a:2", lens="gemara")
    m3 = next(m for m in only_gemara["sugyot"][0]["moves"] if m["id"] == "M3")
    assert m3["in_the_name_of"] == ["Rabbi Yehoshua"]

    cmp = compare_lenses(conn, "Berakhot 2a:2")
    assert [x["lens"] for x in cmp["lenses"]] == ["gemara", "rashi"]
    assert cmp["shared_terms"][0]["term"] == "chatzot" and cmp["shared_terms"][0]["differs"] is True

    term_info = node_claims(conn, "term:chatzot")
    assert term_info["definitions"][0]["authority"]["id"] == "authority:rashi"
    assert term_info["definitions"][0]["lens"] == "rashi"

    # expand_hubs preserves non-ref/work prefixes (term:, authority:, etc.)
    g = passage_graph(conn, "sugya:berakhot-2a", depth=2, hub_threshold=1, expand_hubs=["term:chatzot"])
    assert "sugya:berakhot-2a-lens-rashi" in {n["id"] for n in g["nodes"]}


@db
def test_reviewed_claims_are_append_only(conn):
    t = copy.deepcopy(TRACE)
    t["review"].update(status="reviewed", reviewer="ruben", reviewed_at="2026-10-14T10:00:00Z")
    load(conn, t)
    t2 = copy.deepcopy(TRACE)
    t2["moves"][2]["rejected"] = True
    with pytest.raises(ClaimLoadError, match="append-only"):
        load(conn, t2)
    conn.rollback()
    load(conn, t2, allow_history_loss=True)


@db
def test_full_load_keeps_claims(conn, tmp_path):
    import json

    from test_load_db import META, tiny_rows

    from chavruta.load_kg import add_claims, write
    (tmp_path / "berakhot-2a.json").write_text(json.dumps(TRACE, ensure_ascii=False))
    rows = tiny_rows()
    for seg in rows.segments:
        seg.update(SEGS[seg["ref"]])
    add_claims(rows, tmp_path)
    import psycopg
    with psycopg.connect(URL) as plain:
        write(plain, rows, META)
        plain.commit()
    n = conn.execute("select count(*) as n from kg.claims").fetchone()["n"]
    assert n == 6 and rows.stats["chavruta"]["traces"] == 1
