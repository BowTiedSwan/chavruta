"""Sugya splitter: windowing, checks, and the saved plan."""

import json
import os
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chavruta.agent.llm import LLM, LLMSettings  # noqa: E402
from chavruta.agent.split import label_for, split_stretch, sugya_passages  # noqa: E402


def segs_of(refs, section_of=lambda r: r.rsplit(":", 1)[0]):
    return [{"ref": r, "section": section_of(r), "he": "א ב", "en": "e", "ord": i} for i, r in enumerate(refs)]


class Splitter:
    """Answers the splitter with a start every `every` segments of whatever window it is shown;
    `first` overrides the first reply."""

    def __init__(self, every=3, first=None):
        self.every, self.first, self.calls = every, first, []

    def __call__(self, req):
        body = json.loads(req.content)
        user = body["messages"][1]["content"]
        payload = json.loads(user.split("\n\n")[-1])
        self.calls.append((user, [s["ref"] for s in payload["segments"]]))
        refs = [s["ref"] for s in payload["segments"]]
        if self.first is not None and len(self.calls) == 1:
            args = self.first
        else:
            args = {"sugyot": [{"start_ref": r, "title": f"t {r}"} for r in refs[:: self.every]]}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{"function": {
            "name": "submit_analysis", "arguments": json.dumps(args)}}]}, "finish_reason": "tool_calls"}], "usage": {}})


def llm_for(handler):
    return LLM(LLMSettings(base="http://x/v1", key="k", model="m"), httpx.Client(transport=httpx.MockTransport(handler)))


def test_label_for():
    assert label_for(segs_of(["Berakhot 2a:6", "Berakhot 2a:7", "Berakhot 2a:14"])) == "Berakhot 2a:6-14"
    assert label_for(segs_of(["Berakhot 2a:13", "Berakhot 2a:14", "Berakhot 2b:1"])) == "Berakhot 2a:13-2b:1"
    assert label_for(segs_of(["Berakhot 2a:13"])) == "Berakhot 2a:13"


def test_windows_redo_the_cut_off_sugya():
    segs = segs_of([f"W 1:{i}" for i in range(1, 11)])
    h = Splitter(every=3)
    out = split_stretch(llm_for(h), segs, log=lambda *_: None, window=4, max_len=10)
    assert [(x["start"], x["end"]) for x in out] == [(0, 2), (3, 5), (6, 8), (9, 9)]
    assert [c[1][0] for c in h.calls] == ["W 1:1", "W 1:4", "W 1:7"]   # each window restarts at the cut sugya


def test_bad_first_start_and_oversized_sugya_are_sent_back():
    segs = segs_of([f"W 1:{i}" for i in range(1, 11)])
    h = Splitter(every=5, first={"sugyot": [{"start_ref": "W 1:2", "title": "t"}]})
    out = split_stretch(llm_for(h), segs, log=lambda *_: None, window=20, max_len=6)
    assert "must start at 'W 1:1'" in h.calls[1][0] and "has 9 segments" in h.calls[1][0]
    assert [(x["start"], x["end"]) for x in out] == [(0, 4), (5, 9)]


URL = os.environ.get("TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_plan_extends_past_the_range_and_is_reused(tmp_path):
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
    refs = [f"Berakhot 2a:{i}" for i in range(1, 7)] + [f"Berakhot 2b:{i}" for i in range(1, 5)]
    rows.segments = [{"ref": r, "work": "Berakhot", "section": r.rsplit(":", 1)[0], "ord": i, "en": "e", "en_literal": None,
                      "he": "א ב", "he_plain": "א ב", "en_version": "V", "en_license": "CC0", "he_version": None,
                      "he_license": None} for i, r in enumerate(refs)]
    rows.versions[0]["segments"] = len(refs)
    rows.nodes = [n for n in rows.nodes if n["type"] != "segment"] + [
        {"id": "ref:Berakhot 2b", "type": "section", "label": "Berakhot 2b", "work": "Berakhot", "degree": 0, "attrs": {}}] + [
        {"id": f"ref:{r}", "type": "segment", "label": r, "work": "Berakhot", "degree": 0, "attrs": {}} for r in refs]
    rows.edges = []
    with psycopg.connect(URL) as c:
        write(c, rows, META)
        c.commit()

    h = Splitter(every=4)     # starts at 2a:1, 2a:5, 2b:3 over the stretch 2a:1 … 2b:4
    with psycopg.connect(URL, row_factory=dict_row, autocommit=True) as conn:
        quiet = dict(log=lambda *_: None, plan_dir=tmp_path)
        got = sugya_passages(conn, lambda: llm_for(h), "Berakhot 2a", **quiet)
        assert [label for label, _ in got] == ["Berakhot 2a:1-4", "Berakhot 2a:5-2b:2"]   # last one runs into 2b
        assert len(h.calls) == 1
        again = sugya_passages(conn, lambda: llm_for(h), "Berakhot 2a", **quiet)
        assert again == got and len(h.calls) == 1                                      # reused, no model call
        both = sugya_passages(conn, lambda: llm_for(h), "Berakhot 2a-2b", **quiet)
        assert [label for label, _ in both] == ["Berakhot 2a:1-4", "Berakhot 2a:5-2b:2", "Berakhot 2b:3-4"]
        assert h.calls[-1][1] == ["Berakhot 2b:3", "Berakhot 2b:4"]                     # only the uncovered stretch
        plan = json.loads((tmp_path / "berakhot.json").read_text())
        assert [p["label"] for p in plan["sugyot"]] == ["Berakhot 2a:1-4", "Berakhot 2a:5-2b:2", "Berakhot 2b:3-4"]
        dry = sugya_passages(conn, lambda: pytest.fail("no model in a dry run"), "Berakhot 2a-2b", dry_run=True, **quiet)
        assert len(dry) == 3
