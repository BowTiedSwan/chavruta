"""Chavruta traces (content/sugyot/*.json) -> kg nodes, claims and edges.

    python -m chavruta.claims [--content content/sugyot] [--dry-run] [--allow-history-loss]

Replaces only the chavruta layer in one transaction: nodes with attrs.origin = 'chavruta', all
claims, and edges with origin chavruta/reviewed. The Sefaria rows stay. `python -m chavruta.load_kg`
runs the same builder, so a full reload keeps the claims.

What a trace becomes:
  sugya:<slug>            node; attrs hold the full map (moves, threads, disputes, synthesis…)
                          edges: sugya -covers-> each segment
  dispute:<slug>-dN       node; edge dispute -in_sugya-> sugya
                          claims: authority -holds-> dispute, one per position
  authority:<speaker>     reused when Sefaria has it, created otherwise; "stam" is the anonymous Gemara
  claims between speakers authority -challenges|answers|supports|refutes|resolves-> authority, from
                          moves and their responds_to (stam-to-stam relations are left out)
  term:<slug>             inference methods (kal vachomer, ukimta…) and the concepts a sugya uses
                          claims: segment -derived_via-> method; sugya -uses_term-> term (kind
                          concept; argument formulas stay in the sugya node only)

Quotes are re-checked against the loaded text. A move the trace marks verified that no longer
matches is a load error (the text changed, or the file was edited badly); a move that fails and
was never verified is skipped. Review: review.status "reviewed" with reviewer and reviewed_at
promotes a trace (claims get reviewed_by/at and confidence high, edges origin "reviewed"; reviewed
claims are append-only); "rejected" skips the file; a move with "rejected": true is skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from chavruta import config
from chavruta.agent.verify import norm_he, verify_moves
from chavruta.build import Warnings

DEFAULT_CONTENT = config.REPO / "content" / "sugyot"
RELATION = {"challenge": "challenges", "refutation": "refutes", "answer": "answers",
            "support": "supports", "resolution": "resolves"}
STAM = "stam"
STAM_LABEL = "Stam (the anonymous voice of the Gemara)"
STAM_TANNA = "stam-tannaitic"
STAM_TANNA_LABEL = "Anonymous tannaitic voice (stam Mishnah or baraita)"
STAMS = (f"authority:{STAM}", f"authority:{STAM_TANNA}")
# inference kind -> (term slug, label, Hebrew aliases)
METHODS = {
    "kal_vachomer": ("kal-vachomer", "kal vachomer", ["קל וחומר"]),
    "gezeirah_shavah": ("gezeirah-shavah", "gezeirah shavah", ["גזירה שוה"]),
    "binyan_av": ("binyan-av", "binyan av", ["בנין אב"]),
    "hekesh": ("hekesh", "hekesh", ["היקש"]),
    "semukhim": ("semukhim", "semukhim", ["סמוכים"]),
    "derasha_other": ("derasha", "derasha", ["דרשה"]),
    "sevara": ("sevara", "sevara", ["סברא"]),
    "from_authoritative_source": ("proof-from-source", "proof from an authoritative source", []),
    "contradiction_between_sources": ("contradiction-between-sources", "contradiction between sources", ["ורמינהו"]),
    "ukimta": ("ukimta", "ukimta", ["אוקימתא"]),
}
REVIEWED = {"reviewed", "approved"}


class ClaimLoadError(RuntimeError):
    pass


def slug(s: str) -> str:
    """ASCII slug; text with no ASCII letters (a Hebrew name) gets a stable hash instead."""
    a = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    out = re.sub(r"[^a-z0-9]+", "-", a).strip("-")
    return out or "h" + hashlib.md5((s or "").encode()).hexdigest()[:10]


# names the model writes in more than one way -> one label (keys lower-cased)
SPEAKER_ALIASES = {
    "reish lakish": "Rabbi Shimon ben Lakish", "resh lakish": "Rabbi Shimon ben Lakish",
    "the sages": "the Rabbis", "sages": "the Rabbis", "rabbis": "the Rabbis", "rabbanan": "the Rabbis",
    "the rabbanan": "the Rabbis", "chakhamim": "the Rabbis", "ḥakhamim": "the Rabbis",
    "rebbi": "Rabbi Yehuda HaNasi", "rabbi yehuda ha-nasi": "Rabbi Yehuda HaNasi",
    "rabbi judah the prince": "Rabbi Yehuda HaNasi",
    "rashi": "Rashi", "tosafot": "Tosafot", "rambam": "Rambam",
}
CHAIN = re.compile(r"\s*,?\s*\b(?:said\s+)?(?:in the name of|citing|quoting|reporting|said that)\b\s*", re.I)
JOINT = re.compile(r"\s+and\s+|\s*&\s*", re.I)


def speaker(name: str | None, era: str | None = None) -> tuple[str, str] | None:
    """One name -> (slug, label) or None when the speaker is unknown. An anonymous voice is the
    Gemara's stam, or the anonymous Mishnah/baraita when its era is tanna."""
    n = re.sub(r"\s+", " ", (name or "").strip()).strip(",;")
    low = n.lower()
    if not n or low in ("unknown", "anonymous", "?"):
        return None
    if low in ("stam", "the stam", "stam hagemara", "gemara", "the gemara", "the talmud", "the mishnah", "tanna kamma"):
        return (STAM_TANNA, STAM_TANNA_LABEL) if era == "tanna" or low in ("the mishnah", "tanna kamma") else (STAM, STAM_LABEL)
    n = re.sub(r"^R\.\s*", "Rabbi ", n)
    n = SPEAKER_ALIASES.get(n.lower(), n)
    return slug(re.sub(r"^the\s+", "", n, flags=re.I)), n


def speakers(name: str | None, era: str | None = None) -> tuple[list[tuple[str, str]], list[str]]:
    """A speaker field -> ([(slug, label)…], [cited labels]). 'Rav and Shmuel' gives both;
    'Rav Yitzḥak bar Shmuel in the name of Rav' gives the one who speaks in the text, with Rav cited."""
    parts = [x for x in CHAIN.split(re.sub(r"\s+", " ", (name or "").strip())) if x.strip()]
    if not parts:
        return [], []
    head = re.sub(r"\s+said$", "", parts[0].strip(), flags=re.I)
    out = [sp for x in JOINT.split(head) if (sp := speaker(x, era))]
    cited = [sp[1] for x in parts[1:] for y in JOINT.split(x) if (sp := speaker(y))]
    return list(dict.fromkeys(out)), cited


@dataclass
class ClaimRows:
    nodes: list[dict] = field(default_factory=list)
    node_aliases: list[dict] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    warnings: Warnings = field(default_factory=Warnings)
    stats: Counter = field(default_factory=Counter)

    def counts(self) -> dict[str, int]:
        return {t: len(getattr(self, t)) for t in ("nodes", "node_aliases", "claims", "edges")}


def read_traces(content: Path) -> list[tuple[str, dict]]:
    if not content.exists():
        return []
    out = []
    for p in sorted(content.glob("*.json")):
        if p.name.startswith("_"):
            continue
        try:
            out.append((p.name, json.loads(p.read_text())))
        except json.JSONDecodeError as e:
            raise ClaimLoadError(f"{p.name}: not valid JSON ({e})") from e
    return out


def _when(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def load_term_map(content: Path) -> dict:
    """content/terms.json (written by chavruta.terms, reviewed by hand): variant slug -> canonical
    slug, canonical labels, and slugs that are not concepts."""
    p = content.parent / "terms.json"
    if not p.exists():
        return {"canonical": {}, "labels": {}, "drop": []}
    return json.loads(p.read_text())


def build_claims(traces: list[tuple[str, dict]], segments: dict[str, dict], existing: set[str],
                 term_map: dict | None = None) -> ClaimRows:
    """segments: ref -> {he, en, en_literal} for every segment the traces cite.
    existing: node ids already in the graph (Sefaria authorities, refs).
    term_map: see load_term_map."""
    tm = term_map or {}
    canon, labels, drop = tm.get("canonical", {}), tm.get("labels", {}), set(tm.get("drop", []))
    reviewed_terms = set(tm.get("seen", []))

    def canonical(s: str) -> str | None:
        c, hops = canon.get(s), 0
        while c in canon and hops < 10:  # variant -> canonical -> canonical of a later merge
            c, hops = canon[c], hops + 1
        return c
    cr = ClaimRows()
    errors: list[str] = []
    made: dict[str, dict] = {}
    aliases: set[tuple[str, str]] = set()
    term_by_he: dict[str, str] = {}
    sugya_ids: dict[str, str] = {}
    owner: dict[tuple[str, str], str] = {}  # (segment ref, lens) -> file: one analysis per segment per lens

    def node(id_: str, type_: str, label: str, attrs: dict) -> str:
        if id_ in existing or id_ in made:
            return id_
        made[id_] = {"id": id_, "type": type_, "label": label, "work": None, "degree": 0,
                     "attrs": {"origin": "chavruta", **attrs}}
        cr.nodes.append(made[id_])
        return id_

    def alias(id_: str, a: str | None, lang: str) -> None:
        if a and (id_, a) not in aliases and id_ in made and a != made[id_]["label"]:
            aliases.add((id_, a))
            cr.node_aliases.append({"node_id": id_, "alias": a, "lang": lang})

    named: dict[str, tuple[str, str | None]] = {}

    def authorities(name: str | None, era: str | None) -> tuple[list[str], list[str]]:
        """Speaker field -> (authority ids, cited labels). Nodes are created only once a claim uses them."""
        sps, cited = speakers(name, era)
        e = era if era and era != "unknown" else None
        ids = []
        for sl, label in sps:
            aid = f"authority:{sl}"
            if aid not in named or (named[aid][1] is None and e):
                named[aid] = (label, e)
            ids.append(aid)
        return ids, cited

    def ensure(id_: str) -> None:
        if id_ in named:
            label, era = named[id_]
            node(id_, "authority", label, {"era": era} if era else {})
            if id_ in made and era and not made[id_]["attrs"].get("era"):
                made[id_]["attrs"]["era"] = era

    def method_term(kind: str) -> str | None:
        if kind not in METHODS:
            return None
        s, label, he = METHODS[kind]
        tid = node(f"term:{s}", "term", label, {})
        for h in he:
            alias(tid, h, "he")
            term_by_he.setdefault(norm_he(h), tid)
        return tid

    for kind in METHODS:  # so the dispute-mapper's terms merge into the method nodes by Hebrew
        for h in METHODS[kind][2]:
            term_by_he.setdefault(norm_he(h), f"term:{METHODS[kind][0]}")

    for fname, t in traces:
        review = t.get("review") or {}
        status = review.get("status", "unreviewed")
        if status == "rejected":
            cr.stats["traces_rejected"] += 1
            continue
        ref = t.get("ref")
        if not ref:
            errors.append(f"{fname}: no ref")
            continue
        lens = slug(t.get("lens") or "gemara") or "gemara"
        s = slug(ref)
        base = s if lens == "gemara" else f"{s}-lens-{lens}"
        sid = f"sugya:{base}"
        if sid in sugya_ids:
            errors.append(f"{fname}: ref {ref!r} (lens {lens!r}) is also in {sugya_ids[sid]}")
            continue
        sugya_ids[sid] = fname
        all_refs = list(dict.fromkeys([*t.get("segments", []), *t.get("lens_segments", [])]))
        missing = [r for r in all_refs if r not in segments]
        if missing:
            errors.append(f"{fname}: segments not in the loaded corpus: {missing[:5]}")
            continue
        clash = sorted({owner[(r, lens)] for r in t["segments"] if (r, lens) in owner})
        if clash:
            errors.append(f"{fname}: overlaps {', '.join(clash)} (move one of them out of content/sugyot)")
            continue
        owner.update({(r, lens): fname for r in t["segments"]})
        reviewed = status in REVIEWED
        reviewed_by = reviewed_at = None
        if reviewed:
            if not review.get("reviewer") or not review.get("reviewed_at"):
                errors.append(f"{fname}: review.status {status!r} needs reviewer and reviewed_at")
                continue
            reviewed_by, reviewed_at = review["reviewer"], _when(review["reviewed_at"])
        origin = "reviewed" if reviewed else "chavruta"
        confidence = "high" if reviewed else "medium"
        extracted_by = f"{t.get('model', 'unknown')} chavruta-pipeline {t.get('pipeline_version', '?')}"

        segs = {r: segments[r] for r in all_refs}
        moves = [dict(m) for m in t.get("moves", [])]
        rep = verify_moves(moves, segs)
        if "_map" in rep["problems"]:
            errors.append(f"{fname}: {rep['problems']['_map'][0]}")
            continue
        bad = False
        for m in moves:
            ok = m["id"] not in rep["problems"]
            if m.get("verified") and not ok and not m.get("rejected"):
                errors.append(f"{fname}: {m['id']} was verified but no longer matches the text: "
                              + "; ".join(rep["problems"][m["id"]]))
                bad = True
            m["verified"] = ok
        if bad:
            continue
        keep = {m["id"]: m for m in moves if m["verified"] and not m.get("rejected")}
        skipped = sum(1 for m in moves if m["id"] not in keep)
        if skipped:
            cr.warnings.add("claims", "moves skipped (unverified or rejected)", f"{fname}: {skipped}")
        cr.stats["moves_loaded"] += len(keep)
        cr.stats["moves_skipped"] += skipped

        def claim(suffix: str, subj: str, pred: str, obj: str, sources: list[str], quote: str | None,
                  notes: str | None, attrs: dict) -> None:
            cid = f"claim:{base}-{suffix}"
            ensure(subj)
            ensure(obj)
            cattrs = {"sugya": sid, **({"lens": lens} if lens != "gemara" else {}), **attrs}
            cr.claims.append({"id": cid, "subject_id": subj, "predicate": pred, "object_id": obj,
                              "sources": list(dict.fromkeys(sources)), "quote": quote, "confidence": confidence,
                              "extracted_by": extracted_by, "reviewed_by": reviewed_by, "reviewed_at": reviewed_at,
                              "notes": notes, "attrs": cattrs})
            cr.edges.append({"subject_id": subj, "predicate": pred, "object_id": obj, "origin": origin,
                             "claim_id": cid, "attrs": {}})
            cr.stats[f"claims_{pred}"] += 1

        def edge(subj: str, pred: str, obj: str, eattrs: dict | None = None) -> None:
            cr.edges.append({"subject_id": subj, "predicate": pred, "object_id": obj, "origin": origin,
                             "claim_id": None, "attrs": eattrs or {}})

        # the sugya node carries the whole map for display
        attrs = {k: v for k, v in t.items() if k not in ("stages",)}
        attrs.update(moves=moves, file=fname, lens=lens)
        label = f"{ref}: {t.get('topic', '')}".strip(": ")
        if lens != "gemara":
            label = f"{label} [{lens}]"
        node(sid, "sugya", label, attrs)
        for r in t["segments"]:
            edge(sid, "covers", f"ref:{r}")
        cr.stats["traces"] += 1
        cr.stats["traces_reviewed"] += int(reviewed)
        if lens != "gemara":
            cr.stats["traces_lens"] += 1

        # relations between speakers
        for m in keep.values():
            pred = RELATION.get(m["kind"])
            if not pred:
                continue
            A, cited = authorities(m.get("speaker"), m.get("speaker_era"))
            cited = list(dict.fromkeys(cited + list(m.get("in_the_name_of") or [])))
            for rid in m.get("responds_to", []):
                r = keep.get(rid)
                if r is None or not A:
                    continue
                B, _ = authorities(r.get("speaker"), r.get("speaker_era"))
                pairs = [(a, b) for a in A for b in B if not (a == b and a in STAMS)]
                for k, (a, b) in enumerate(pairs, 1):
                    claim(f"{m['id']}-{pred}-{rid}".lower() + (f"-{k}" if len(pairs) > 1 else ""), a, pred, b,
                          [m["segment_ref"], r["segment_ref"]], m.get("quote_aramaic"), m.get("summary"),
                          {"move": m["id"], "responds_to": rid, "kind": m["kind"],
                           **({"in_the_name_of": cited} if cited else {})})

        # disputes
        for d in t.get("disputes", []):
            positions = []
            for p in d.get("positions", []):
                mids = [x for x in p.get("move_ids", []) if x in keep]
                holders, cited = authorities(p.get("holder"), p.get("holder_era"))
                if mids and holders:
                    positions.append((p, mids, holders, cited))
            if len(positions) < 2:
                cr.warnings.add("claims", "dispute dropped: fewer than two positions on verified moves",
                                f"{fname}: {d.get('id')}")
                continue
            if len({h for *_, hs, _ in positions for h in hs}) < 2:
                cr.warnings.add("claims", "dispute dropped: every position has the same holder (a contradiction, not a dispute)",
                                f"{fname}: {d.get('id')}")
                cr.stats["disputes_dropped_single_holder"] += 1
                continue
            did = node(f"dispute:{base}-{d['id'].lower()}", "dispute", d.get("question", d["id"]),
                       {"sugya": sid, "lens": lens, "status": d.get("status"), "resolution": d.get("resolution"),
                        "distinction": d.get("distinction") or None,
                        "resolution_move_ids": [x for x in d.get("resolution_move_ids", []) if x in keep]})
            edge(did, "in_sugya", sid)
            for i, (p, mids, holders, cited) in enumerate(positions, 1):
                for k, h in enumerate(holders, 1):
                    claim(f"{d['id'].lower()}-p{i}" + (f"-{k}" if len(holders) > 1 else ""), h, "holds", did,
                          [keep[x]["segment_ref"] for x in mids], keep[mids[0]].get("quote_aramaic"), p.get("view"),
                          {"move_ids": mids, **({"in_the_name_of": cited} if cited else {})})
            # Two explicit edge types between disputing authorities: genuine dispute vs. reconciled by distinction
            dpred = "reconciled_by_distinction" if d.get("status") == "reconciled_by_distinction" else "disputes_genuinely"
            seen_pairs: set[tuple[str, str]] = set()
            for i in range(len(positions)):
                for j in range(i + 1, len(positions)):
                    for a in positions[i][2]:
                        for b in positions[j][2]:
                            if a == b or (a in STAMS and b in STAMS):
                                continue
                            pair = (a, b) if a < b else (b, a)
                            if pair not in seen_pairs:
                                seen_pairs.add(pair)
                                ensure(pair[0])
                                ensure(pair[1])
                                edge(pair[0], dpred, pair[1],
                                     {"dispute": did, "sugya": sid, "status": d.get("status"),
                                      **({"distinction": d.get("distinction")} if d.get("distinction") else {})})
                                cr.stats[f"edges_{dpred}"] += 1

        # inference methods
        seen_inf = set()
        for inf in t.get("inferences", []):
            m = keep.get(inf.get("move_id"))
            tid = method_term(inf.get("kind", "")) if m else None
            if not tid or (m["id"], tid) in seen_inf:
                continue
            seen_inf.add((m["id"], tid))
            iattrs = {
                "move": m["id"], "kind": inf.get("kind"),
                "valid_by_its_own_rules": inf.get("valid_by_its_own_rules"),
                "dayo_applies": inf.get("dayo_applies"),
                "premise_move_ids": [x for x in inf.get("premise_move_ids", []) if x in keep],
                **{k: inf[k] for k in ("kal_vachomer", "shared_word", "common_feature", "distinction")
                   if inf.get(k) is not None},
            }
            claim(f"{m['id'].lower()}-derived-via-{tid.removeprefix('term:')}", f"ref:{m['segment_ref']}",
                  "derived_via", tid, [m["segment_ref"]], m.get("quote_aramaic"), inf.get("explanation"), iattrs)

        # terms the sugya uses
        corpus = {r: norm_he(segs[r].get("he") or "") for r in all_refs}
        seen_terms = set()
        for term in t.get("terms", []):
            if term.get("kind", "concept") != "concept":
                cr.stats["terms_formula_kept_in_sugya_only"] += 1
                continue
            he = norm_he(term.get("aramaic", ""))
            where = [r for r, txt in corpus.items() if he and he in txt]
            if not where:
                cr.warnings.add("claims", "term skipped: Aramaic not in the passage", f"{fname}: {term.get('term')}")
                continue
            s0 = slug(term.get("term") or he)
            if s0 in drop:
                cr.stats["terms_dropped_by_map"] += 1
                continue
            c = canonical(s0)
            # a slug the map has ruled on keeps its own id; the Aramaic-based merge is only a fallback
            tid = f"term:{c}" if c else (f"term:{s0}" if s0 in reviewed_terms else (term_by_he.get(he) or f"term:{s0}"))
            if tid.removeprefix("term:") in {v[0] for v in METHODS.values()}:
                kind = next(k for k, v in METHODS.items() if v[0] == tid.removeprefix("term:"))
                method_term(kind)
            else:
                node(tid, "term", labels.get(tid.removeprefix("term:")) or term.get("term") or term["aramaic"], {})
            term_by_he.setdefault(he, tid)
            alias(tid, term.get("aramaic"), "he")
            alias(tid, term.get("term"), "en")
            if tid in seen_terms:
                continue
            seen_terms.add(tid)
            mids = [x for x in term.get("move_ids", []) if x in keep]
            sources = [keep[x]["segment_ref"] for x in mids] or where
            claim(f"uses-{tid.removeprefix('term:')}", sid, "uses_term", tid, sources, term.get("aramaic"),
                  term.get("meaning_here"), {"move_ids": mids})
            # per-authority / commentary-lens definition of the term
            definer = term.get("defined_by") or (lens if lens != "gemara" else None)
            if definer:
                def_ids, _ = authorities(definer, None)
                for k, aid in enumerate(def_ids, 1):
                    claim(f"defines-{tid.removeprefix('term:')}" + (f"-{k}" if len(def_ids) > 1 else ""),
                          aid, "defines", tid, sources, term.get("aramaic"), term.get("meaning_here"),
                          {"move_ids": mids})

    # concept hierarchy from terms.json: Hebrew headwords on concept nodes, topics, broader edges
    he_of, broader, topics = dict(tm.get("he", {})), tm.get("broader", {}), tm.get("topics", {})
    queue = [n["id"] for n in cr.nodes if n["type"] == "term"]
    linked: set[tuple[str, str]] = set()
    while queue:
        tid = queue.pop()
        for p in broader.get(tid.removeprefix("term:"), []):
            pid = f"term:{p}"
            if pid == tid or (tid, pid) in linked:
                continue
            if pid not in made and pid not in existing:
                if p in topics:
                    t = topics[p]
                    node(pid, "term", t.get("label", p), {"level": "topic", "gloss": t.get("gloss")})
                    if t.get("he"):
                        he_of.setdefault(p, t["he"])
                else:
                    node(pid, "term", labels.get(p, p), {})
                queue.append(pid)
            linked.add((tid, pid))
            cr.edges.append({"subject_id": tid, "predicate": "broader", "object_id": pid, "origin": "chavruta",
                             "claim_id": None, "attrs": {}})
            cr.stats["broader_edges"] += 1
    for n in cr.nodes:
        if n["type"] != "term":
            continue
        he = he_of.get(n["id"].removeprefix("term:"))
        if he and n["id"] in made and not n["label"].startswith(he):
            translit = n["label"]
            n["attrs"]["he"] = he
            n["label"] = f"{he} ({translit})"
            alias(n["id"], translit, "en")        # the transliteration and the headword stay searchable
            alias(n["id"], he, "he")
        if n["attrs"].get("level") == "topic":
            cr.stats["topics"] += 1

    if errors:
        raise ClaimLoadError(f"{len(errors)} problem(s) in content/sugyot:\n  " + "\n  ".join(errors[:30]))
    ids = [c["id"] for c in cr.claims]
    dup = [k for k, v in Counter(ids).items() if v > 1]
    if dup:
        raise ClaimLoadError(f"duplicate claim ids: {dup[:5]}")
    return cr


# ---------------------------------------------------------------- database

LAYER = ("nodes", "node_aliases", "claims", "edges")


def _cur(conn):
    from psycopg.rows import tuple_row
    return conn.cursor(row_factory=tuple_row)


def replace_layer(conn, cr: ClaimRows, allow_history_loss: bool = False) -> dict[str, int]:
    from chavruta.load_kg import TABLES, _value
    cols = dict(TABLES)
    cur = _cur(conn)
    with conn.transaction():
        cur.execute("set constraints all deferred")
        if not allow_history_loss:
            prev = {r[0] for r in cur.execute("select id from kg.claims where reviewed_at is not null")}
            lost = sorted(prev - {c["id"] for c in cr.claims if c.get("reviewed_at")})
            if lost:
                raise ClaimLoadError(f"append-only violation: {len(lost)} reviewed claim(s) would disappear, "
                                     f"e.g. {lost[0]}. Use --allow-history-loss only if that is intended.")
        cur.execute("delete from kg.edges where origin in ('chavruta', 'reviewed')")
        cur.execute("delete from kg.claims")
        cur.execute("delete from kg.node_aliases where node_id in (select id from kg.nodes where attrs->>'origin' = 'chavruta')")
        cur.execute("delete from kg.nodes where attrs->>'origin' = 'chavruta'")
        for table in LAYER:
            data = getattr(cr, table)
            if not data:
                continue
            with cur.copy(f"copy kg.{table} ({', '.join(cols[table])}) from stdin") as cp:
                for r in data:
                    cp.write_row([_value(c, r.get(c)) for c in cols[table]])
        # drop any topic->chavruta cross-edges whose term/authority disappeared on reload
        cur.execute("""delete from kg.edges where origin = 'sefaria_topics'
                       and (subject_id not in (select id from kg.nodes)
                            or object_id not in (select id from kg.nodes))""")
        cur.execute("set constraints all immediate")

        def one(sql: str) -> int:
            return cur.execute(sql).fetchone()[0]

        got = {
            "nodes": one("select count(*) from kg.nodes where attrs->>'origin' = 'chavruta'"),
            "node_aliases": one("""select count(*) from kg.node_aliases a join kg.nodes n on n.id = a.node_id
                                   where n.attrs->>'origin' = 'chavruta'"""),
            "claims": one("select count(*) from kg.claims"),
            "edges": one("select count(*) from kg.edges where origin in ('chavruta', 'reviewed')"),
        }
        if got != cr.counts():
            raise ClaimLoadError(f"row counts differ after insert: got {got}, expected {cr.counts()}")
    return got


def from_database(conn, traces: list[tuple[str, dict]], term_map: dict | None = None) -> ClaimRows:
    refs = sorted({r for _, t in traces for r in [*t.get("segments", []), *t.get("lens_segments", [])]})
    cur = _cur(conn)
    segs = {r[0]: {"he": r[1], "en": r[2], "en_literal": r[3]} for r in cur.execute(
        "select ref, he, en, en_literal from kg.segments where ref = any(%s)", [refs]).fetchall()}
    existing = {r[0] for r in cur.execute(
        "select id from kg.nodes where coalesce(attrs->>'origin', '') <> 'chavruta'").fetchall()}
    return build_claims(traces, segs, existing, term_map)


def summary(cr: ClaimRows) -> str:
    lines = ["rows: " + ", ".join(f"{k} {v}" for k, v in cr.counts().items()),
             "stats: " + ", ".join(f"{k} {v}" for k, v in sorted(cr.stats.items()))]
    for w in cr.warnings.rows():
        lines.append(f"  {w['count']:>4}  {w['issue']}  e.g. {w['examples'][:3]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--content", type=Path, default=DEFAULT_CONTENT)
    ap.add_argument("--dry-run", action="store_true", help="build and check, write nothing")
    ap.add_argument("--allow-history-loss", action="store_true")
    ap.add_argument("--database-url")
    a = ap.parse_args(argv)

    import psycopg

    from chavruta.migrate import migrate
    traces = read_traces(a.content)
    print(f"{len(traces)} trace(s) in {a.content}")
    url = config.database_url(a.database_url)
    with psycopg.connect(url, autocommit=True) as conn:
        applied = migrate(conn)
        if applied:
            print("migrations applied: " + ", ".join(applied))
    with psycopg.connect(url) as conn:
        try:
            cr = from_database(conn, traces, load_term_map(a.content))
            print(summary(cr))
            if a.dry_run:
                print("dry run, nothing written")
                return 0
            replace_layer(conn, cr, a.allow_history_loss)
        except ClaimLoadError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    print("loaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
