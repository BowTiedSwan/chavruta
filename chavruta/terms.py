"""Concept clean-up across sugyot: merge spelling variants of one concept and drop entries that
are not concepts. Writes content/terms.json, which the claims loader applies. Review it by hand.

    python -m chavruta.terms [--content content/sugyot] [--dry-run] [--redo]

First a spelling key merges transliteration variants in code (no model). Then only concepts not
yet in terms.json go to the model, with the existing canonical concepts as context, so it can be
rerun after each batch. --redo starts from an empty map.

Then a hierarchy pass gives every canonical concept its canonical Hebrew/Aramaic form (the
headword, without prefixes: חצות, not עד חצות) and up to two broader topics, so that concepts
named differently in different sugyot meet under a shared topic (zmanei keriat shema, tefillah,
yissurin …). --no-hierarchy skips it.

terms.json:
  canonical       variant slug -> canonical slug      ("chatzot-layla": "chatzot-laila")
  labels          canonical slug -> display name (transliteration)
  drop            slugs that are not concepts (sayings, sentences, names, ordinary words)
  seen            every slug the model has been shown (so it is not sent again)
  keep_separate   slugs a reviewer split out of a merge; never merged again
  he              concept slug -> canonical Hebrew/Aramaic form
  broader         concept slug -> [broader topic or concept slugs]
  topics          topic slug -> {label, he, gloss}: groupings that are not themselves in any sugya
  manual          log of hand edits
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from pydantic import Field

from chavruta import config
from chavruta.agent.contracts import Strict
import re

from chavruta.claims import DEFAULT_CONTENT, METHODS, read_traces, slug

CHUNK = 450
HIER_CHUNK = 150
SLUG = r"^[a-z0-9]+(-[a-z0-9]+)*$"
_HEBREW = re.compile(r"[\u05d0-\u05ea]")
_LATIN = re.compile(r"[A-Za-z]")
_SOUNDS = (("kh", "h"), ("ch", "h"), ("tz", "z"), ("ts", "z"), ("sh", "s"), ("ph", "f"), ("th", "t"),
           ("ck", "k"), ("q", "k"), ("w", "v"), ("y", "i"), ("v", "b"))


def translit_key(term: str) -> str:
    """Spelling key for a transliteration: hyphens, apostrophes, ch/kh/h, tz/ts, y/i, v/b, doubled
    letters and a word-final h do not count ('chatzot laylah' = 'chatzot layla' = 'chatzot-laila')."""
    import re
    import unicodedata
    words = re.findall(r"[a-z]+", unicodedata.normalize("NFKD", term or "").encode("ascii", "ignore").decode().lower())
    k = "".join(re.sub(r"(?<=[aeiou])h$", "", w) for w in words)
    for a, b in _SOUNDS:
        k = k.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", k)


def auto_merge(inv: dict[str, dict], tmap: dict) -> int:
    """Merge new slugs whose spellings differ only by transliteration (code, no model). The
    canonical is an inference-method slug when one matches, else the slug used in most sugyot."""
    seen = set(tmap["seen"]) | set(tmap.get("keep_separate", []))
    known = {translit_key(v[1]): v[0] for v in METHODS.values()}
    known.update({translit_key(tmap["labels"].get(c, c)): c for c in set(tmap["canonical"].values())})
    groups: dict[str, list[str]] = {}
    for s in inv:
        if s not in seen:
            groups.setdefault(translit_key(inv[s]["term"] or s), []).append(s)
    merged = 0
    for k, members in groups.items():
        target = known.get(k)
        if target is None:
            if len(members) < 2:
                continue
            target = sorted(members, key=lambda x: (-len(inv[x]["sugyot"]), len(x), x))[0]
            tmap["labels"].setdefault(target, inv[target]["term"])
        for m in members:
            if m != target:
                tmap["canonical"][m] = target
                tmap["seen"].append(m)
                merged += 1
    tmap["seen"] = sorted(set(tmap["seen"]))
    return merged


class ConceptGroup(Strict):
    canonical: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$",
                           description="Slug of the canonical name: an existing concept's slug, or one of the members")
    label: str = Field(description="The canonical name in its common transliteration")
    members: list[str] = Field(min_length=1, description="Slugs from `terms` that name this concept")


class ConceptMap(Strict):
    groups: list[ConceptGroup] = Field(default_factory=list, description=(
        "Only where two or more slugs are one concept, or a slug belongs to an existing concept"))
    drop: list[str] = Field(default_factory=list, description=(
        "Slugs that are not concepts: sayings, whole sentences, names of people or places, ordinary words"))


def inventory(traces: list[tuple[str, dict]]) -> dict[str, dict]:
    inv: dict[str, dict] = {}
    for _, t in traces:
        for term in t.get("terms", []):
            if term.get("kind", "concept") != "concept":
                continue
            s = slug(term.get("term") or term.get("aramaic", ""))
            g = inv.setdefault(s, {"slug": s, "term": term.get("term"), "aramaic": [], "meaning": [], "sugyot": []})
            if term.get("aramaic") and term["aramaic"] not in g["aramaic"]:
                g["aramaic"].append(term["aramaic"])
            if term.get("meaning_here") and len(g["meaning"]) < 2:
                g["meaning"].append(term["meaning_here"][:160])
            if t.get("ref") not in g["sugyot"]:
                g["sugyot"].append(t.get("ref"))
    return inv


def empty_map() -> dict:
    return {"canonical": {}, "labels": {}, "drop": [], "seen": [], "keep_separate": [],
            "he": {}, "broader": {}, "topics": {}, "manual": []}


def resolve(tmap: dict, s: str) -> str:
    c, hops = s, 0
    while c in tmap["canonical"] and hops < 10:
        c, hops = tmap["canonical"][c], hops + 1
    return c


def canonicalize(llm, inv: dict[str, dict], tmap: dict, log=print, chunk: int = CHUNK) -> dict:
    from chavruta.agent.pipeline import run_stage
    seen = set(tmap["seen"])
    new = sorted(s for s in inv if s not in seen)
    existing = sorted(set(tmap["canonical"].values()) | {s for s in tmap["seen"]
                                                         if s not in tmap["canonical"] and s not in tmap["drop"]}
                      | {v[0] for v in METHODS.values()})
    for i in range(0, len(new), chunk):
        part = new[i: i + chunk]
        allowed = set(part)

        def check(r: ConceptMap) -> list[str]:
            errs, placed = [], {}
            for g in r.groups:
                for m in g.members:
                    if m not in allowed:
                        errs.append(f"{m!r} is not one of the given term slugs")
                    elif m in placed:
                        errs.append(f"{m!r} is in two groups ({placed[m]!r} and {g.canonical!r})")
                    placed[m] = g.canonical
                if g.canonical not in allowed and g.canonical not in existing and g.canonical not in g.members:
                    errs.append(f"canonical {g.canonical!r} must be a member or an existing concept slug")
            errs += [f"{d!r} is not one of the given term slugs" for d in r.drop if d not in allowed]
            errs += [f"{d!r} is both grouped and dropped" for d in r.drop if d in placed]
            return errs

        payload = {"existing_concepts": [{"slug": s, "label": tmap["labels"].get(s, s)} for s in existing],
                   "terms": [{k: inv[s][k] for k in ("slug", "term", "aramaic", "meaning")} | {"sugyot": len(inv[s]["sugyot"])}
                             for s in part]}
        log(f"  term-canonicalizer: {len(part)} new concept slugs ({len(existing)} existing)")
        res, _, remaining, _ = run_stage(llm, "term-canonicalizer", ConceptMap, payload, check)
        if remaining:
            log(f"  accepted with {len(remaining)} unresolved check(s), invalid items ignored: {remaining[:3]}")
        keep = set(tmap.get("keep_separate", []))
        for g in res.groups:
            members = [m for m in g.members if m in allowed and m not in keep]
            if not members:
                continue
            for m in members:
                if m != g.canonical:
                    tmap["canonical"][m] = g.canonical
            tmap["labels"][g.canonical] = g.label
            existing.append(g.canonical)
        tmap["drop"] = sorted(set(tmap["drop"]) | {d for d in res.drop if d in allowed and d not in tmap["canonical"]})
        tmap["seen"] = sorted(set(tmap["seen"]) | allowed)
    return tmap


class ConceptInfo(Strict):
    slug: str
    he: str = Field(description="Canonical Hebrew/Aramaic headword, unvocalized, without prefixed letters or "
                                "surrounding words (חצות, not עד חצות)")
    broader: list[str] = Field(default_factory=list, max_length=2,
                               description="0-2 slugs: a topic from `topics`, a more general concept from `concepts`, "
                                           "or a topic defined in new_topics")


class Topic(Strict):
    slug: str = Field(pattern=SLUG)
    label: str = Field(description="Common transliteration, e.g. 'zmanei keriat shema'")
    he: str = Field(description="Hebrew, e.g. 'זמני קריאת שמע'")
    gloss: str = Field(description="A few English words")


class Hierarchy(Strict):
    concepts: list[ConceptInfo]
    new_topics: list[Topic] = Field(default_factory=list)


def concept_table(inv: dict[str, dict], tmap: dict) -> dict[str, dict]:
    """Canonical concepts (variants folded in, drops removed, inference methods added)."""
    out: dict[str, dict] = {}
    drop = set(tmap["drop"])
    for s, g in inv.items():
        if s in drop:
            continue
        c = resolve(tmap, s)
        label = tmap["labels"].get(c) or (inv[c]["term"] if c in inv else g["term"])
        e = out.setdefault(c, {"slug": c, "label": label, "aramaic": [], "meaning": [], "sugyot": set()})
        e["aramaic"] += [a for a in g["aramaic"] if a not in e["aramaic"]]
        e["meaning"] += g["meaning"][: max(0, 2 - len(e["meaning"]))]
        e["sugyot"] |= set(g["sugyot"])
    for ms, label, he in METHODS.values():
        out.setdefault(ms, {"slug": ms, "label": label, "aramaic": list(he), "meaning": ["method of inference"],
                            "sugyot": set()})
    return out


def _cycles(edges: dict[str, list[str]]) -> list[str]:
    seen, stack, bad = set(), set(), []

    def visit(n):
        if n in stack:
            bad.append(n)
            return
        if n in seen:
            return
        seen.add(n)
        stack.add(n)
        for m in edges.get(n, []):
            visit(m)
        stack.discard(n)

    for n in list(edges):
        visit(n)
    return bad


def hierarchy(llm, concepts: dict[str, dict], tmap: dict, log=print, chunk: int = HIER_CHUNK) -> dict:
    from chavruta.agent.pipeline import run_stage
    todo = sorted(c for c in concepts if c not in tmap["he"])
    for i in range(0, len(todo), chunk):
        part = todo[i: i + chunk]
        allowed = set(part)
        topics = tmap["topics"]

        def check(r: Hierarchy) -> list[str]:
            errs = []
            got = [x.slug for x in r.concepts]
            errs += [f"concept {m!r} is missing from the answer" for m in sorted(allowed - set(got))]
            errs += [f"{x!r} is not one of the given concepts" for x in sorted(set(got) - allowed)]
            errs += [f"{x!r} appears twice" for x in sorted({g for g in got if got.count(g) > 1})]
            new = {t.slug: t for t in r.new_topics}
            for t in r.new_topics:
                if t.slug in concepts:
                    errs.append(f"new topic {t.slug!r} is already a concept: use it as broader instead")
                if not _HEBREW.search(t.he) or _LATIN.search(t.he):
                    errs.append(f"topic {t.slug!r}: he must be in Hebrew script")
            for x in r.concepts:
                if not _HEBREW.search(x.he) or _LATIN.search(x.he):
                    errs.append(f"{x.slug}: he {x.he!r} must be in Hebrew script")
                for b in x.broader:
                    if b == x.slug:
                        errs.append(f"{x.slug}: a concept cannot be broader than itself")
                    elif b not in concepts and b not in topics and b not in new:
                        errs.append(f"{x.slug}: broader {b!r} is not a topic, a concept or a new topic")
            edges = {**tmap["broader"], **{x.slug: list(x.broader) for x in r.concepts}}
            errs += [f"broader links form a cycle through {c!r}" for c in sorted(set(_cycles(edges)))]
            return errs

        payload = {"topics": [{"slug": k, **v} for k, v in sorted(topics.items())],
                   "concepts": [{"slug": c, "label": concepts[c]["label"], "aramaic": concepts[c]["aramaic"][:3],
                                 "meaning": concepts[c]["meaning"][:1], "sugyot": len(concepts[c]["sugyot"])}
                                for c in part]}
        log(f"  concept-hierarchy: {len(part)} concepts ({len(topics)} topics so far)")
        res, _, remaining, _ = run_stage(llm, "concept-hierarchy", Hierarchy, payload, check)
        if remaining:
            log(f"  accepted with {len(remaining)} unresolved check(s), invalid items ignored: {remaining[:3]}")
        new = {t.slug: t for t in res.new_topics}
        for x in res.concepts:
            if x.slug not in allowed or not _HEBREW.search(x.he) or _LATIN.search(x.he):
                continue
            tmap["he"][x.slug] = x.he.strip()
            keep = [b for b in x.broader if b != x.slug and (b in concepts or b in topics or b in new)]
            if keep:
                tmap["broader"][x.slug] = keep
            for b in keep:
                if b in new and b not in topics and b not in concepts:  # a concept used as a parent stays a concept
                    t = new[b]
                    topics[b] = {"label": t.label, "he": t.he, "gloss": t.gloss}
        bad = set(_cycles(tmap["broader"]))
        for c in bad:  # a cycle that survived the retry: cut it at the concept where it was found
            tmap["broader"].pop(c, None)
    return tmap


def connectivity(inv: dict[str, dict], tmap: dict) -> dict:
    """How many sugyot each concept, and each topic through its concepts, connects."""
    concepts = concept_table(inv, tmap)
    by_topic: dict[str, set] = {}
    for c, e in concepts.items():
        for b in tmap["broader"].get(c, []):
            by_topic.setdefault(b, set()).update(e["sugyot"])
            for bb in tmap["broader"].get(b, []):
                by_topic.setdefault(bb, set()).update(e["sugyot"])

    def hist(sizes):
        h: dict[str, int] = {}
        for n in sizes:
            k = "1" if n <= 1 else "2" if n == 2 else "3-5" if n <= 5 else "6+"
            h[k] = h.get(k, 0) + 1
        return dict(sorted(h.items()))

    return {"concepts": len(concepts), "concepts_by_sugyot": hist(len(e["sugyot"]) for e in concepts.values() if e["sugyot"]),
            "topics": len(by_topic), "topics_by_sugyot": hist(len(v) for v in by_topic.values()),
            "top_topics": sorted(((len(v), k) for k, v in by_topic.items()), reverse=True)[:12]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--content", type=Path, default=DEFAULT_CONTENT)
    ap.add_argument("--dry-run", action="store_true", help="count what would be sent; no model call")
    ap.add_argument("--redo", action="store_true", help="ignore the existing terms.json")
    ap.add_argument("--no-hierarchy", action="store_true", help="skip Hebrew headwords and broader topics")
    ap.add_argument("--redo-hierarchy", action="store_true", help="recompute Hebrew headwords and topics for all concepts")
    a = ap.parse_args(argv)

    path = a.content.parent / "terms.json"
    tmap = empty_map() if a.redo or not path.exists() else {**empty_map(), **json.loads(path.read_text())}
    if a.redo_hierarchy:
        tmap.update(he={}, broader={}, topics={})
    inv = inventory(read_traces(a.content))
    new = [s for s in inv if s not in set(tmap["seen"])]
    print(f"{len(inv)} concept slugs in {a.content}; {len(new)} not yet in {path.name}")
    merged = auto_merge(inv, tmap)
    left = [s for s in inv if s not in set(tmap["seen"])]
    print(f"spelling key merged {merged} variant(s) without the model; {len(left)} left for the model")
    concepts = concept_table(inv, tmap)
    no_he = [c for c in concepts if c not in tmap["he"]]
    if not a.no_hierarchy:
        print(f"{len(concepts)} canonical concepts; {len(no_he)} without a Hebrew headword and topics yet")
    if a.dry_run:
        return 0
    shared: dict = {}

    def llm():
        if "llm" not in shared:
            from chavruta.agent.llm import LLM
            shared["llm"] = LLM()
        return shared["llm"]

    before = (len(tmap["canonical"]), len(tmap["drop"]))
    if left:
        tmap = canonicalize(llm(), inv, tmap)
        print(f"model: {len(tmap['canonical']) - before[0]} variants mapped, {len(tmap['drop']) - before[1]} dropped")
    if not a.no_hierarchy:
        concepts = concept_table(inv, tmap)
        if any(c not in tmap["he"] for c in concepts):
            tmap = hierarchy(llm(), concepts, tmap)
    if merged or "llm" in shared:
        tmap["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if "llm" in shared:
            tmap["model"] = shared["llm"].s.model
        path.write_text(json.dumps(tmap, ensure_ascii=False, indent=2) + "\n")
        print(f"wrote {path.relative_to(config.REPO) if path.is_relative_to(config.REPO) else path}")
    c = connectivity(inv, tmap)
    print(f"{c['concepts']} concepts; sugyot per concept {c['concepts_by_sugyot']}")
    if c["topics"]:
        print(f"{c['topics']} topics; sugyot per topic {c['topics_by_sugyot']}")
        print("widest topics: " + ", ".join(f"{k} ({n})" for n, k in c["top_topics"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
