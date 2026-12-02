"""Concept clean-up: grouping variants, drops, incremental runs."""

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chavruta.agent.llm import LLM, LLMSettings  # noqa: E402
from chavruta.terms import auto_merge, canonicalize, empty_map, inventory, translit_key  # noqa: E402


def trace(ref, *terms):
    return (f"{ref}.json", {"ref": ref, "terms": [{"term": t, "kind": "concept", "aramaic": he, "meaning_here": "m"}
                                                    for t, he in terms]})


TRACES = [trace("A", ("chatzot laila", "חצות לילה"), ("teruma", "תרומה")),
          trace("B", ("chatzot layla", "חצות לילה"), ("ein meratzin le-adam bi-sh'at ka'aso", "אין מרצין")),
          trace("C", ("ad chatzot", "עד חצות"), ("kapparah", "כפרה"))]


class Canon:
    def __init__(self, replies):
        self.replies, self.payloads, self.users = list(replies), [], []

    def __call__(self, req):
        body = json.loads(req.content)
        self.users.append(body["messages"][1]["content"])
        self.payloads.append(json.loads(body["messages"][1]["content"].split("\n\n")[-1]))
        args = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{"function": {
            "name": "submit_analysis", "arguments": json.dumps(args)}}]}, "finish_reason": "tool_calls"}], "usage": {}})


def llm_for(h):
    return LLM(LLMSettings(base="http://x/v1", key="k", model="m"), httpx.Client(transport=httpx.MockTransport(h)))


def test_inventory_counts_sugyot_per_slug():
    inv = inventory(TRACES)
    assert set(inv) == {"chatzot-laila", "chatzot-layla", "ad-chatzot", "teruma", "kapparah",
                        "ein-meratzin-le-adam-bi-sh-at-ka-aso"}
    assert inv["teruma"]["sugyot"] == ["A"]


def test_groups_drops_and_incremental_runs():
    good = {"groups": [{"canonical": "chatzot", "label": "chatzot", "members": ["chatzot-laila", "chatzot-layla", "ad-chatzot"]}],
            "drop": ["ein-meratzin-le-adam-bi-sh-at-ka-aso"]}
    bad = {"groups": [{"canonical": "chatzot", "label": "chatzot", "members": ["chatzot-laila", "midnight"]}], "drop": []}
    h = Canon([bad, good])
    tmap = canonicalize(llm_for(h), inventory(TRACES), empty_map(), log=lambda *_: None)
    assert "'midnight' is not one of the given term slugs" in h.users[1]
    assert "canonical 'chatzot' must be a member or an existing concept slug" in h.users[1]
    assert tmap["canonical"] == {"chatzot-laila": "chatzot", "chatzot-layla": "chatzot", "ad-chatzot": "chatzot"}
    assert tmap["drop"] == ["ein-meratzin-le-adam-bi-sh-at-ka-aso"] and len(tmap["seen"]) == 6

    more = TRACES + [trace("D", ("chatzos", "חצות"), ("teruma", "תרומה"))]
    h2 = Canon([{"groups": [{"canonical": "chatzot", "label": "chatzot", "members": ["chatzos"]}], "drop": []}])
    tmap = canonicalize(llm_for(h2), inventory(more), tmap, log=lambda *_: None)
    assert [t["slug"] for t in h2.payloads[0]["terms"]] == ["chatzos"]                  # only the new slug
    assert {"slug": "chatzot", "label": "chatzot"} in h2.payloads[0]["existing_concepts"]
    assert tmap["canonical"]["chatzos"] == "chatzot"


def test_spelling_key_merges_without_the_model():
    assert translit_key("chatzot laylah") == translit_key("chatzot-layla") == translit_key("Chatzot laila")
    assert translit_key("semikhat geulah li-tefillah") == translit_key("semikhat geula litefila")
    assert translit_key("chatzot") != translit_key("chatzot laila")
    inv = inventory(TRACES + [trace("D", ("kal va-chomer", "קל וחומר"))])
    tmap = empty_map()
    assert auto_merge(inv, tmap) == 2
    assert tmap["canonical"]["kal-va-chomer"] == "kal-vachomer"          # onto the inference-method concept
    assert len({tmap["canonical"].get(s, s) for s in ("chatzot-laila", "chatzot-layla")}) == 1


def test_hierarchy_gives_headwords_and_topics_and_rejects_bad_answers():
    from chavruta.terms import concept_table, connectivity, hierarchy
    inv = inventory(TRACES)
    tmap = empty_map()
    tmap["canonical"] = {"chatzot-layla": "chatzot-laila"}
    tmap["drop"] = ["ein-meratzin-le-adam-bi-sh-at-ka-aso"]
    concepts = concept_table(inv, tmap)
    assert {"chatzot-laila", "ad-chatzot", "teruma", "kapparah", "kal-vachomer"} <= set(concepts)
    assert "chatzot-layla" not in concepts and concepts["chatzot-laila"]["sugyot"] == {"A", "B"}

    def answer(he_for_teruma="תרומה"):
        return {"concepts": [{"slug": c, "he": he_for_teruma if c == "teruma" else "חצות",
                              "broader": ["zmanei-keriat-shema"] if "chatzot" in c else []}
                             for c in sorted(concepts)],
                "new_topics": [{"slug": "zmanei-keriat-shema", "label": "zmanei keriat shema", "he": "זמני קריאת שמע",
                                "gloss": "times of Shema"}]}

    bad = answer(he_for_teruma="teruma")
    bad["new_topics"].append({"slug": "teruma", "label": "teruma", "he": "תרומה", "gloss": "a concept, not a topic"})
    bad["concepts"] = [c for c in bad["concepts"] if c["slug"] != "kapparah"]
    h = Canon([bad, answer()])
    tmap = hierarchy(llm_for(h), concepts, tmap, log=lambda *_: None)
    assert "must be in Hebrew script" in h.users[1] and "concept 'kapparah' is missing" in h.users[1]
    assert tmap["he"]["chatzot-laila"] == "חצות" and tmap["broader"]["ad-chatzot"] == ["zmanei-keriat-shema"]
    assert tmap["topics"]["zmanei-keriat-shema"]["he"] == "זמני קריאת שמע"
    assert "teruma" not in tmap["topics"]
    c = connectivity(inv, tmap)
    assert c["top_topics"][0] == (3, "zmanei-keriat-shema")      # A, B and C meet under one topic


def test_cycles_are_found():
    from chavruta.terms import _cycles
    assert _cycles({"a": ["b"], "b": ["a"]}) and not _cycles({"a": ["b"], "b": ["c"]})


def test_keep_separate_is_never_merged_again():
    inv = inventory(TRACES)
    tmap = empty_map()
    tmap["keep_separate"] = ["chatzot-layla"]
    auto_merge(inv, tmap)
    assert "chatzot-layla" not in tmap["canonical"]
