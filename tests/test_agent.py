"""Chavruta pipeline against a scripted OpenAI-compatible endpoint (httpx.MockTransport)."""

import json
import os
import sys
import threading
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chavruta.agent.llm import LLM, LLMSettings, inline_refs  # noqa: E402
from chavruta.agent.pipeline import PIPELINE_VERSION, analyze  # noqa: E402
from chavruta.agent.verify import norm_he, verify_moves  # noqa: E402

SEGMENTS = [
    {"ref": "Berakhot 2a:1", "section": "Berakhot 2a", "he": "מֵאֵימָתַי קוֹרִין אֶת שְׁמַע בְּעַרְבִין",
     "en_literal": "From when does one recite Shema in the evening?",
     "en": "From when does one recite Shema in the evening? From the time the priests enter to partake of their teruma."},
    {"ref": "Berakhot 2a:2", "section": "Berakhot 2a", "he": "וחכמים אומרים: עד חצות.",
     "en_literal": "The Rabbis say: until midnight.",
     "en": "The Rabbis say: The time for the recitation of the evening Shema is until midnight."},
]
BY_REF = {s["ref"]: s for s in SEGMENTS}


def move(id, seg, kind, speaker, he, en="", responds=()):
    return {"id": id, "segment_ref": seg, "kind": kind, "speaker": speaker, "speaker_era": "tanna",
            "quote_aramaic": he, "quote_en": en, "summary": "s", "responds_to": list(responds), "cites": []}


GOOD_MAP = {"topic": "time of the evening Shema", "threads": [{"id": "T1", "question": "until when", "move_ids": ["M1", "M2"]}],
            "moves": [move("M1", "Berakhot 2a:1", "mishnah", "stam", "מאימתי קורין את שמע", "recite Shema in the evening"),
                      move("M2", "Berakhot 2a:2", "statement", "the Rabbis", "אומרים עד חצות", "until midnight", ["M1"])]}
BAD_MAP = json.loads(json.dumps(GOOD_MAP))
BAD_MAP["moves"][1]["quote_aramaic"] = "עד שיעלה עמוד השחר"          # not in the segment
BAD_MAP["moves"][1]["quote_en"] = "recitation of the evening Shema"   # from the gloss

DISPUTES = {"disputes": [{"id": "D1", "question": "end of the time", "status": "stands", "resolution": "not decided here",
                          "positions": [{"holder": "Rabbi Eliezer", "holder_era": "tanna", "view": "first watch", "move_ids": ["M1"]},
                                        {"holder": "the Rabbis", "holder_era": "tanna", "view": "midnight", "move_ids": ["M2"]}]}],
            "terms": [{"term": "chatzot", "kind": "concept", "aramaic": "חצות", "meaning_here": "midnight", "move_ids": ["M2"]}]}
BAD_AUDIT = {"inferences": [{"move_id": "M2", "kind": "sevara", "premise_move_ids": ["M9"], "explanation": "e",
                             "valid_by_its_own_rules": "yes"}]}
GOOD_AUDIT = {"inferences": [{"move_id": "M2", "kind": "sevara", "premise_move_ids": ["M1"], "explanation": "e",
                              "valid_by_its_own_rules": "yes"}]}
SYNTHESIS = {"summary": "The Mishnah asks when; the Rabbis say midnight.", "open_questions": [], "reading_notes": []}

SCRIPT = {"Sugya Mapper": [BAD_MAP, GOOD_MAP], "Dispute Mapper": [DISPUTES],
          "Inference Auditor": [BAD_AUDIT, GOOD_AUDIT], "reading notes": [SYNTHESIS]}


def tool_reply(args, finish="tool_calls", as_text=False):
    msg = ({"role": "assistant", "content": "```json\n" + json.dumps(args) + "\n```"} if as_text else
           {"role": "assistant", "content": None, "tool_calls": [
               {"id": "c1", "type": "function", "function": {"name": "submit_analysis", "arguments": json.dumps(args)}}]})
    return {"choices": [{"message": msg, "finish_reason": finish}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


class Scripted:
    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.requests: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        with self.lock:
            self.requests.append(body)
            system = body["messages"][0]["content"]
            stage = next(k for k in self.script if k in system)
            queue = self.script[stage]
            args = queue.pop(0) if len(queue) > 1 else queue[0]
        assert body["tool_choice"]["function"]["name"] == "submit_analysis"
        assert "$ref" not in json.dumps(body["tools"])
        return httpx.Response(200, json=tool_reply(args))


def make_llm(handler) -> LLM:
    return LLM(LLMSettings(base="http://proxy/v1", key="k", model="m"), httpx.Client(transport=httpx.MockTransport(handler)))


def test_norm_he_drops_vowels_and_punctuation():
    assert norm_he("מֵאֵימָתַי קוֹרִין, אֶת שְׁמַע!") == "מאימתי קורין את שמע"


def test_one_word_segment_can_be_quoted_whole():
    segs = {"Berakhot 3b:1": {"he": "בחדתי", "en_literal": "in new,", "en": "in new,"}}
    ok = verify_moves([move("M1", "Berakhot 3b:1", "statement", "stam", "בחדתי")], segs)
    assert ok["verified"] == 1
    short = verify_moves([move("M1", "Berakhot 2a:2", "statement", "stam", "חצות")], BY_REF)
    assert short["verified"] == 0


def test_verify_flags_gloss_quotes_and_forward_references():
    moves = [move("M1", "Berakhot 2a:2", "statement", "the Rabbis", "עד חצות", "evening Shema is until", ["M2"]),
             move("M2", "Berakhot 2a:9", "answer", "stam", "עד חצות")]
    rep = verify_moves(moves, BY_REF)
    assert any("gloss" in e for e in rep["problems"]["M1"])
    assert any("earlier move" in e for e in rep["problems"]["M1"])
    assert any("not a segment" in e for e in rep["problems"]["M2"])
    assert rep["verified"] == 0


def test_pipeline_retries_with_the_exact_errors():
    h = Scripted(SCRIPT)
    trace = analyze(make_llm(h), "Berakhot 2a:1-2", SEGMENTS,
                    [{"segment_ref": "Berakhot 2a:2", "target_ref": "Tur, Orach Chayim 235", "target_work": "Tur"}],
                    log=lambda *_: None)
    mapper = [r for r in h.requests if "Sugya Mapper" in r["messages"][0]["content"]]
    assert len(mapper) == 2
    correction = mapper[1]["messages"][1]["content"]
    assert "M2: quote_aramaic is not in this segment" in correction and "gloss" in correction
    assert trace["stages"]["sugya-mapper"]["attempts"] == 2
    assert trace["stages"]["inference-auditor"]["attempts"] == 2
    assert trace["stages"]["dispute-mapper"]["attempts"] == 1
    assert all(m["verified"] for m in trace["moves"])
    assert trace["stats"]["aramaic_quote_pass"] == 1.0 and trace["stats"]["segment_coverage"] == 1.0
    assert trace["codification"][0]["move_ids"] == ["M2"]
    assert trace["stats"]["calls"] == 6 and trace["stats"]["tokens_in"] == 600
    assert trace["review"]["status"] == "unreviewed"


def test_hebrew_speakers_and_inferences_on_questions_are_sent_back():
    hebrew = json.loads(json.dumps(GOOD_MAP))
    hebrew["moves"][1]["speaker"] = "חכמים"
    on_mishnah = {"inferences": [{"move_id": "M1", "kind": "sevara", "premise_move_ids": [], "explanation": "e",
                                  "valid_by_its_own_rules": "yes"}]}
    h = Scripted({**SCRIPT, "Sugya Mapper": [hebrew, GOOD_MAP], "Inference Auditor": [on_mishnah, GOOD_AUDIT]})
    trace = analyze(make_llm(h), "Berakhot 2a:1-2", SEGMENTS, [], log=lambda *_: None)
    corrections = [r["messages"][1]["content"] for r in h.requests if "previous attempt failed" in r["messages"][1]["content"]]
    assert any("must be in English transliteration" in c for c in corrections)
    assert any("M1: is a mishnah move" in c for c in corrections)
    assert trace["moves"][1]["speaker"] == "the Rabbis" and trace["inferences"][0]["move_id"] == "M2"
    assert trace["pipeline_version"] == PIPELINE_VERSION


def test_single_holder_disputes_and_phrase_concepts_are_sent_back():
    bad = json.loads(json.dumps(DISPUTES))
    bad["disputes"][0]["positions"][0]["holder"] = "the Rabbis"
    bad["terms"].append({"term": "the time for reciting the evening Shema", "kind": "concept", "aramaic": "חצות",
                         "meaning_here": "m", "move_ids": []})
    h = Scripted({**SCRIPT, "Dispute Mapper": [bad, DISPUTES]})
    trace = analyze(make_llm(h), "Berakhot 2a:1-2", SEGMENTS, [], log=lambda *_: None)
    fix = [r["messages"][1]["content"] for r in h.requests
           if "Dispute Mapper" in r["messages"][0]["content"] and "previous attempt failed" in r["messages"][1]["content"]]
    assert fix and "D1: every position has the same holder" in fix[0] and "not a phrase" in fix[0]
    assert trace["stages"]["dispute-mapper"]["attempts"] == 2


def test_unfixed_moves_are_kept_but_unverified():
    h = Scripted({**SCRIPT, "Sugya Mapper": [BAD_MAP]})
    trace = analyze(make_llm(h), "Berakhot 2a:1-2", SEGMENTS, [], log=lambda *_: None)
    assert [m["verified"] for m in trace["moves"]] == [True, False]
    assert trace["stages"]["sugya-mapper"]["unresolved"]
    assert trace["verification"]["uncovered_segments"] == ["Berakhot 2a:2"]


def test_llm_drops_temperature_when_rejected_and_reads_text_fallback():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append("temperature" in body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "temperature is not supported for this model"}})
        return httpx.Response(200, json=tool_reply({"ok": True}, finish="stop", as_text=True))

    reply = make_llm(handler).submit("s", "u", {"type": "object"}, "d")
    assert seen == [True, False]
    assert reply.arguments == {"ok": True} and reply.via == "text"


def test_llm_falls_back_to_auto_tool_choice_when_forced_is_rejected():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body["tool_choice"])
        if body["tool_choice"] != "auto":
            return httpx.Response(400, json={"type": "error", "error": {"type": "invalid_request_error", "message":
                                  'tool_choice: type "tool" and "any" are not supported for this model.'}})
        return httpx.Response(200, json=tool_reply({"ok": True}))

    llm = make_llm(handler)
    assert llm.submit("s", "u", {"type": "object"}, "d").via == "tool_call"
    assert llm.submit("s", "u", {"type": "object"}, "d").arguments == {"ok": True}
    assert seen[0]["type"] == "function" and seen[1:] == ["auto", "auto"]


def test_llm_adapts_to_openai_reasoning_model_parameters():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(sorted(k for k in body if k in ("max_tokens", "max_completion_tokens", "temperature")))
        if "max_tokens" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'max_tokens' is not supported "
                                                                  "with this model. Use 'max_completion_tokens' instead."}})
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature' does not support 0 "
                                                                  "with this model. Only the default (1) value is supported."}})
        return httpx.Response(200, json=tool_reply({"ok": True}))

    llm = make_llm(handler)
    assert llm.submit("s", "u", {"type": "object"}, "d").arguments == {"ok": True}
    assert seen == [["max_tokens", "temperature"], ["max_completion_tokens", "temperature"], ["max_completion_tokens"]]
    assert llm.s.max_tokens_field == "max_completion_tokens" and llm.s.temperature is None


def test_truncated_output_gets_a_shorter_retry():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append(body["messages"][1]["content"])
        if len(calls) == 1:
            return httpx.Response(200, json={"choices": [{"message": {"content": None, "tool_calls": [
                {"function": {"name": "submit_analysis", "arguments": '{"summary": "cut'}}]}, "finish_reason": "length"}]})
        return httpx.Response(200, json=tool_reply(SYNTHESIS))

    from chavruta.agent.contracts import Synthesis
    from chavruta.agent.pipeline import run_stage
    result, _, remaining, attempts = run_stage(make_llm(handler), "synthesis", Synthesis, {"x": 1})
    assert attempts == 2 and not remaining and "cut off" in calls[1]


def test_inline_refs_removes_defs():
    from chavruta.agent.contracts import DisputeMap, InferenceAudit
    for model in (DisputeMap, InferenceAudit):
        s = inline_refs(model.model_json_schema())
        assert "$defs" not in json.dumps(s) and "$ref" not in json.dumps(s)


def test_symbolic_middot_checks_catch_dayo_and_grounding_violations():
    from chavruta.agent.verify import verify_inferences
    moves = GOOD_MAP["moves"]
    kv_base = {"minor_case": "weekday", "major_case": "Shabbat", "minor_ruling": "permitted",
               "derived_ruling": "stricter prohibition", "exceeds_source": True, "dayo_objection_raised": True}
    # 1. exceeds_source=True + dayo_applies=True + valid='yes' violates dayo
    errs = verify_inferences([{"move_id": "M2", "kind": "kal_vachomer", "premise_move_ids": ["M1"],
                               "explanation": "e", "valid_by_its_own_rules": "yes", "dayo_applies": True,
                               "kal_vachomer": kv_base}], moves, BY_REF)
    assert any("violates the dayo limit" in e for e in errs)
    # 2. exceeds_source=True + dayo_applies=False is contradictory
    errs = verify_inferences([{"move_id": "M2", "kind": "kal_vachomer", "premise_move_ids": ["M1"],
                               "explanation": "e", "valid_by_its_own_rules": "no", "dayo_applies": False,
                               "kal_vachomer": kv_base}], moves, BY_REF)
    assert any("dayo_applies cannot be false" in e for e in errs)
    # 3. valid_by_its_own_rules='contested' with dayo_applies=True passes cleanly
    assert verify_inferences([{"move_id": "M2", "kind": "kal_vachomer", "premise_move_ids": ["M1"],
                               "explanation": "e", "valid_by_its_own_rules": "contested", "dayo_applies": True,
                               "kal_vachomer": kv_base}], moves, BY_REF) == []
    # 4. identical minor/major cases rejected
    same = {**kv_base, "major_case": "Weekday", "exceeds_source": False}
    errs = verify_inferences([{"move_id": "M2", "kind": "kal_vachomer", "premise_move_ids": ["M1"],
                               "explanation": "e", "valid_by_its_own_rules": "yes", "dayo_applies": False,
                               "kal_vachomer": same}], moves, BY_REF)
    assert any("distinct cases" in e for e in errs)
    # 5. gezeirah_shavah requires shared_word present in passage text
    errs = verify_inferences([{"move_id": "M2", "kind": "gezeirah_shavah", "premise_move_ids": ["M1"],
                               "explanation": "e", "valid_by_its_own_rules": "yes", "shared_word": "שבת"}], moves, BY_REF)
    assert any("not found in the passage" in e for e in errs)
    assert verify_inferences([{"move_id": "M2", "kind": "gezeirah_shavah", "premise_move_ids": ["M1"],
                               "explanation": "e", "valid_by_its_own_rules": "yes", "shared_word": "חצות"}], moves, BY_REF) == []
    # 6. binyan_av needs common_feature; ukimta needs distinction; dayo_applies rejected on non-kal_vachomer
    errs = verify_inferences([
        {"move_id": "M2", "kind": "binyan_av", "premise_move_ids": ["M1"], "explanation": "e", "valid_by_its_own_rules": "yes"},
        {"move_id": "M2", "kind": "ukimta", "premise_move_ids": ["M1"], "explanation": "e", "valid_by_its_own_rules": "yes",
         "dayo_applies": False},
    ], moves, BY_REF)
    assert any("common_feature" in e for e in errs) and any("distinction" in e for e in errs) and any("only for kal_vachomer" in e for e in errs)


def test_lens_analysis_verifies_commentary_quotes_and_records_lens():
    rashi_seg = {"ref": "Rashi on Berakhot 2a:2:1", "base_ref": "Berakhot 2a:2", "work": "Rashi on Berakhot",
                 "he": "עד חצות — כדי להרחיק את האדם מן העבירה", "en": "Until midnight — to distance a person from transgression."}
    rashi_map = json.loads(json.dumps(GOOD_MAP))
    rashi_map["moves"].append(move("M3", "Rashi on Berakhot 2a:2:1", "answer", "Rashi", "כדי להרחיק את האדם", "", ["M2"]))
    rashi_disputes = json.loads(json.dumps(DISPUTES))
    rashi_disputes["terms"][0]["defined_by"] = "Rashi"
    h = Scripted({**SCRIPT, "Sugya Mapper": [rashi_map], "Dispute Mapper": [rashi_disputes], "Inference Auditor": [GOOD_AUDIT]})
    trace = analyze(make_llm(h), "Berakhot 2a:1-2", SEGMENTS, [], log=lambda *_: None,
                    lens="rashi", lens_segments=[rashi_seg])
    assert trace["lens"] == "rashi" and trace["lens_segments"] == ["Rashi on Berakhot 2a:2:1"]
    assert all(m["verified"] for m in trace["moves"]) and len(trace["moves"]) == 3
    mapper_req = next(r for r in h.requests if "Sugya Mapper" in r["messages"][0]["content"])
    assert "Lens (rashi)" in mapper_req["messages"][0]["content"]
    assert "Rashi on Berakhot 2a:2:1" in mapper_req["messages"][1]["content"]


# ---------------------------------------------------------------- CLI against a scratch database

URL = os.environ.get("TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_cli_writes_one_trace_per_sugya_and_skips_existing(tmp_path, monkeypatch, capsys):
    import psycopg
    from test_load_db import META, tiny_rows

    from chavruta.agent import __main__ as cli
    from chavruta.agent import llm as llm_mod
    from chavruta.load_kg import write
    from chavruta.migrate import migrate

    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("drop schema if exists kg cascade")
        c.execute("drop table if exists public.chavruta_migrations")
        migrate(c)
    rows = tiny_rows()
    for seg, src in zip(rows.segments, SEGMENTS):
        seg.update({k: src[k] for k in ("he", "en", "en_literal")})
    rows.nodes.append({"id": "ref:Tur, Orach Chayim 235", "type": "section", "label": "Tur, Orach Chayim 235",
                       "work": "Tur", "degree": 1, "attrs": {}})
    rows.works.append({"title": "Tur", "he_title": "טור", "categories": ["Halakhah"], "is_seed": False, "complex": True,
                       "base_titles": [], "era": None, "comp_date": None, "attrs": {}})
    rows.edges.append({"subject_id": "ref:Berakhot 2a:2", "predicate": "ein_mishpat", "object_id": "ref:Tur, Orach Chayim 235",
                       "origin": "sefaria", "claim_id": None, "attrs": {}})
    with psycopg.connect(URL) as c:
        write(c, rows, META)
        c.commit()

    h = Scripted({**SCRIPT, "Sugya Splitter": [{"sugyot": [{"start_ref": "Berakhot 2a:1", "title": "evening Shema"}]}]})
    monkeypatch.setattr(llm_mod, "LLM", lambda *a, **k: make_llm(h))
    out, plans = tmp_path / "sugyot", tmp_path / "plans"
    args = ["--out", str(out), "--plans", str(plans), "--database-url", URL]
    assert cli.main(["Berakhot 2a", "--split-only", *args]) == 0
    assert not out.exists() and [r for r in h.requests if "Sugya Splitter" in r["messages"][0]["content"]]
    assert cli.main(["Berakhot 2a", *args]) == 0
    trace = json.loads((out / "berakhot-2a-1-2.json").read_text())
    assert trace["ref"] == "Berakhot 2a:1-2" and trace["segments"] == ["Berakhot 2a:1", "Berakhot 2a:2"]
    assert trace["codification"] == [{"segment_ref": "Berakhot 2a:2", "target_ref": "Tur, Orach Chayim 235",
                                      "target_work": "Tur", "move_ids": ["M2"]}]
    plan = json.loads((plans / "berakhot.json").read_text())
    assert [(p["start"], p["end"], p["title"]) for p in plan["sugyot"]] == [("Berakhot 2a:1", "Berakhot 2a:2", "evening Shema")]
    n = len(h.requests)
    assert cli.main(["Berakhot 2a", *args]) == 0          # plan reused, file exists: no model calls
    assert len(h.requests) == n and "exists" in capsys.readouterr().out
    assert cli.main(["Berakhot 2a", "--by-amud", *args]) == 0
    assert (out / "berakhot-2a.json").exists()
