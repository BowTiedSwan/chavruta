"""Build every kg.* row in memory from the Sefaria export (nothing touches the database here).

Order: select links → fetch schemas → choose versions → segments → nodes and aliases →
structure edges → Sefaria link edges → degrees. Problems become aggregated warnings,
never exceptions: a dead ref in Sefaria's links must not block a load.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from chavruta.sefaria.export import Export, Link
from chavruta.sefaria.refs import split_ref
from chavruta.sefaria.schema import TextNode, text_nodes
from chavruta.sefaria.text import hebrew_plain, literal, strip_html
from chavruta.sefaria.versions import Chosen, candidates, choose
from chavruta.subset import Subset, select_links

PREDICATES = {
    "ein mishpat / ner mitsvah": "ein_mishpat",
    "ein mishpat": "ein_mishpat",
    "mesorat hashas": "mesorat_hashas",
    "commentary": "commentary",
    "quotation": "quotation",
    "related passage": "related_passage",
    "related": "related",
    "mishnah in talmud": "mishnah_in_talmud",
    "": "link",
    "none": "link",
}


def predicate_for(link_type: str) -> str:
    return PREDICATES.get(link_type) or re.sub(r"[^a-z0-9]+", "_", link_type.lower()).strip("_") or "link"


class Warnings:
    """Counted by (where, issue) with a few examples each, so 10k dead refs stay readable."""

    def __init__(self, examples: int = 15):
        self.counts: Counter = Counter()
        self.examples: dict[tuple[str, str], list[str]] = defaultdict(list)
        self.n = examples

    def add(self, where: str, issue: str, example: str) -> None:
        k = (where, issue)
        self.counts[k] += 1
        if len(self.examples[k]) < self.n:
            self.examples[k].append(example)

    def rows(self) -> list[dict]:
        return [
            {"where": w, "issue": i, "count": c, "examples": self.examples[(w, i)]}
            for (w, i), c in self.counts.most_common()
        ]


@dataclass
class WorkText:
    title: str
    schema: dict
    nodes: list[TextNode]
    is_seed: bool
    wanted: set[str] | None
    en: list[Chosen] = field(default_factory=list)   # [primary, *fills]
    he: list[Chosen] = field(default_factory=list)


@dataclass
class Rows:
    works: list[dict] = field(default_factory=list)
    versions: list[dict] = field(default_factory=list)
    segments: list[dict] = field(default_factory=list)
    nodes: list[dict] = field(default_factory=list)
    node_aliases: list[dict] = field(default_factory=list)
    claims: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    licenses: dict = field(default_factory=dict)
    warnings: list[dict] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def counts(self) -> dict[str, int]:
        return {t: len(getattr(self, t)) for t in
                ("works", "versions", "segments", "nodes", "node_aliases", "claims", "edges")}


def build(export: Export, subset: Subset, policy: str, log=print) -> Rows:
    warn = Warnings()
    titles = export.titles()
    seeds = set(subset.seed_works)
    for s in seeds - titles:
        raise SystemExit(f"seed work {s!r} is not in books.json")

    # 1. links ------------------------------------------------------------------
    log("selecting links (streams ~520 MB of link CSVs the first time, cached after)…")
    paths = {b["title"]: b.get("categories") or [] for b in export.books()}
    sel = select_links(export.iter_links(), subset, titles, paths)
    log(f"  kept {len(sel.kept)} links; neighbourhood works: {len(sel.needed)}")
    for book, n in sel.unresolved_books.items():
        warn.add("links", "book part matches no index title", f"{book} ×{n}")

    wanted: dict[str, set[str] | None] = {t: None for t in subset.seed_works}
    for t, secs in sel.needed.items():
        wanted.setdefault(t, secs)

    # 2. schemas ----------------------------------------------------------------
    export.prefetch([export.schema_url(t) for t in wanted])
    works: list[WorkText] = []
    for title, secs in wanted.items():
        try:
            schema = export.schema(title)
        except FileNotFoundError:
            warn.add("schema", "no schema file in export", title)
            continue
        nodes = text_nodes(schema)
        if not nodes:
            warn.add("schema", "no jagged-array text nodes", title)
            continue
        if secs is not None:
            secs = normalize_sections(secs, nodes, warn)
            if not secs:
                continue
        works.append(WorkText(title, schema, nodes, title in seeds, secs))

    # 3. versions ---------------------------------------------------------------
    log(f"choosing versions for {len(works)} works (policy '{policy}')…")
    first = []
    for w in works:
        for lang in ("en", "he"):
            ents = candidates(export, w.title, lang, subset.prefs(policy, lang))
            first += [e["json_url"] for e in (ents if w.is_seed else ents[:2])]
    export.prefetch(first)
    for w in works:
        w.en = choose(export, w.title, "en", w.nodes, w.wanted, subset.prefs(policy, "en"), policy)
        w.he = choose(export, w.title, "he", w.nodes, w.wanted, subset.prefs(policy, "he"), policy)
        if not w.en and not w.he:
            warn.add("versions", "no usable version in either language", w.title)
        for lang, cs in (("en", w.en), ("he", w.he)):
            if len(cs) > 1:
                warn.add("versions", "work split across versions; gaps filled by section",
                         f"{w.title} [{lang}]: " + " + ".join(c.version_title for c in cs))
    works = [w for w in works if w.en or w.he]

    rows = Rows()
    rows.stats["links_kept_by_rule"] = dict(Counter(r for _, r in sel.kept))
    rows.stats["links_dropped_by_type"] = dict(sel.dropped.most_common())

    # 4. works, versions, segments ----------------------------------------------
    by_title = {w.title: w for w in works}
    node_keys: dict[str, TextNode] = {}
    sections: dict[str, str] = {}                       # section ref -> work
    prefix: dict[str, tuple[str, int, int]] = {}        # any ref prefix -> (work, lo ord, hi ord)
    ordered: dict[str, list[str]] = {}                  # work -> refs in document order

    for w in works:
        for n in w.nodes:
            node_keys[n.key] = n
        s = w.schema
        bases = [b["en"] for b in (s.get("base_text_titles") or []) if isinstance(b, dict) and b.get("en")]
        rows.works.append({
            "title": w.title,
            "he_title": s.get("heTitle"),
            "categories": s.get("categories") or [],
            "is_seed": w.is_seed,
            "complex": s["schema"].get("nodeType") != "JaggedArrayNode",
            "base_titles": bases,
            "era": s.get("era"),
            "comp_date": [int(x) for x in s["compDate"]] if isinstance(s.get("compDate"), list) else None,
            "attrs": {k: s[k] for k in ("collective_title", "dependence", "compDateString", "pubDateString")
                      if s.get(k)},
        })
        lic = {}
        for lang, cs in (("en", w.en), ("he", w.he)):
            for i, c in enumerate(cs):
                rows.versions.append({
                    "work": w.title, "lang": lang, "version_title": c.version_title,
                    "role": "primary" if i == 0 else "fill", "license": c.license,
                    "source_url": c.source_url, "actual_language": c.actual_language, "segments": len(c.segments),
                })
            if cs:
                lic[lang] = [{"version": c.version_title, "license": c.license} for c in cs]
        rows.licenses[w.title] = lic

        # ref -> (chosen version, node, idx); primary first, fills only cover gaps
        src: dict[str, dict[str, tuple[Chosen, TextNode, tuple[int, ...]]]] = {"en": {}, "he": {}}
        refs: dict[str, tuple[TextNode, tuple[int, ...]]] = {}
        for lang, cs in (("en", w.en), ("he", w.he)):
            for c in cs:
                for ref, (node, idx, _) in c.segments.items():
                    src[lang].setdefault(ref, (c, node, idx))
                    refs.setdefault(ref, (node, idx))
        order = sorted(refs, key=lambda r: (refs[r][0].order, refs[r][1]))
        kept_refs: list[str] = []
        for ref in order:
            node, idx = refs[ref]
            ce = src["en"].get(ref)
            ch = src["he"].get(ref)
            en_html = ce[0].segments[ref][2] if ce else None
            he_html = ch[0].segments[ref][2] if ch else None
            en = strip_html(en_html) if en_html else None
            he = strip_html(he_html) if he_html else None
            if not en and not he:
                continue
            ordinal = len(kept_refs)
            kept_refs.append(ref)
            section = node.section(idx)
            sections[section] = w.title
            bold = bool(ce and ce[0].version_title in subset.literal_bold_versions)
            rows.segments.append({
                "ref": ref, "work": w.title, "section": section, "ord": ordinal,
                "en": en or None,
                "en_literal": (literal(en_html) or None) if (bold and en_html) else None,
                "he": he or None,
                "he_plain": hebrew_plain(he) if he else None,
                "en_version": ce[0].version_title if en else None,
                "en_license": ce[0].license if en else None,
                "he_version": ch[0].version_title if he else None,
                "he_license": ch[0].license if he else None,
            })
            for p in node.prefixes(idx):
                cur = prefix.get(p)
                prefix[p] = (w.title, ordinal, ordinal) if cur is None else (cur[0], min(cur[1], ordinal), max(cur[2], ordinal))
            if node.depth == 1:  # the node itself is the section
                cur = prefix.get(node.key)
                prefix[node.key] = (w.title, ordinal, ordinal) if cur is None else (cur[0], min(cur[1], ordinal), max(cur[2], ordinal))
        ordered[w.title] = kept_refs
        if w.wanted is not None:
            loaded = {s for s, wt in sections.items() if wt == w.title}
            for m in sorted(w.wanted - loaded):
                warn.add("sections", "needed section has no text in chosen versions", m)

    # 5. nodes + aliases ----------------------------------------------------------
    seen_alias: set[tuple[str, str]] = set()

    def alias(node_id: str, a: str | None, lang: str | None) -> None:
        if a and (node_id, a) not in seen_alias:
            seen_alias.add((node_id, a))
            rows.node_aliases.append({"node_id": node_id, "alias": a, "lang": lang})

    authorities: dict[str, dict] = {}
    for wrow in rows.works:
        s = by_title[wrow["title"]].schema
        wid = f"work:{wrow['title']}"
        rows.nodes.append({"id": wid, "type": "work", "label": wrow["title"], "work": wrow["title"],
                           "attrs": {"categories": wrow["categories"], "he_title": wrow["he_title"]}})
        alias(wid, s.get("heTitle"), "he")
        for v in s.get("titleVariants") or []:
            alias(wid, v, "en")
        for v in s.get("heTitleVariants") or []:
            alias(wid, v, "he")
        for a in s.get("authors") or []:
            if isinstance(a, dict) and a.get("slug"):
                authorities.setdefault(a["slug"], a)
    for slug, a in sorted(authorities.items()):
        aid = f"authority:{slug}"
        rows.nodes.append({"id": aid, "type": "authority", "label": a.get("en") or slug, "work": None, "attrs": {}})
        alias(aid, a.get("he"), "he")
        alias(aid, slug.replace("-", " "), "en")  # 'rambam', 'moses ben jacob of coucy'
        m = re.search(r"\(([^)]+)\)", a.get("en") or "")  # 'Moses ben Maimon (Rambam)' -> 'Rambam'
        if m:
            alias(aid, m.group(1), "en")
    for sec, work in sorted(sections.items()):
        rows.nodes.append({"id": f"ref:{sec}", "type": "section", "label": sec, "work": work, "attrs": {}})
    for seg in rows.segments:
        if f"ref:{seg['ref']}" == f"ref:{seg['section']}":
            continue  # depth-1 text whose segment ref equals its node key cannot happen; guard anyway
        rows.nodes.append({"id": f"ref:{seg['ref']}", "type": "segment", "label": seg["ref"], "work": seg["work"], "attrs": {}})
    node_ids = {n["id"] for n in rows.nodes}

    # 6. structure edges ----------------------------------------------------------
    def edge(s: str, p: str, o: str, origin: str, attrs: dict | None = None) -> None:
        rows.edges.append({"subject_id": s, "predicate": p, "object_id": o, "origin": origin,
                           "claim_id": None, "attrs": attrs or {}})

    for seg in rows.segments:
        edge(f"ref:{seg['ref']}", "part_of", f"ref:{seg['section']}", "structure")
    for sec, work in sorted(sections.items()):
        edge(f"ref:{sec}", "part_of", f"work:{work}", "structure")
    for wrow in rows.works:
        for base in wrow["base_titles"]:
            if base in by_title:
                edge(f"work:{wrow['title']}", "commentary_on", f"work:{base}", "structure")
        for a in by_title[wrow["title"]].schema.get("authors") or []:
            if isinstance(a, dict) and a.get("slug"):
                edge(f"work:{wrow['title']}", "authored_by", f"authority:{a['slug']}", "structure")

    # 7. Sefaria link edges -------------------------------------------------------
    is_commentary = {w["title"] for w in rows.works if w["base_titles"]}
    work_titles = set(by_title)

    def resolve(ref: str) -> tuple[list[str], dict] | None:
        r = split_ref(ref)
        if r.start is None:
            if r.book in work_titles:
                return [f"work:{r.book}"], {}
            if r.book in sections:  # a depth-1 node is its own section
                return [f"ref:{r.book}"], {}
            warn.add("links", "ref without address is not a loaded work or section", ref)
            return None
        key = f"{r.book} {r.start}"
        hit = prefix.get(key)
        node = node_keys.get(r.book)
        if hit is None and node and node.address_types[0] == "Talmud" and r.start.isdigit() and not r.end:
            # 'Berakhot 11' (a whole daf, no amud) -> both amud sections
            amudim = [f"ref:{r.book} {r.start}{x}" for x in "ab" if f"{r.book} {r.start}{x}" in sections]
            if amudim:
                return amudim, {"whole_daf": ref}
        if hit is None:
            if r.book not in node_keys:
                warn.add("links", "work not loaded", ref)
            else:
                warn.add("links", "ref not present in loaded text", ref)
            return None
        if not r.end and key in sections:
            return [f"ref:{key}"], {}
        if r.end:
            sp, ep = r.start.split(":"), r.end.split(":")
            end_key = f"{r.book} {':'.join(sp[: len(sp) - len(ep)] + ep)}"
            end_hit = prefix.get(end_key)
            if end_hit and end_hit[0] == hit[0] and end_hit[2] >= hit[1]:
                hit = (hit[0], hit[1], end_hit[2])
            else:
                warn.add("links", "range end not present; using start only", ref)
        return endpoints(hit, ref)

    def endpoints(hit: tuple[str, int, int], ref: str) -> tuple[list[str], dict]:
        work, lo, hi = hit
        refs = ordered[work][lo: hi + 1]
        attrs: dict = {}
        if len(refs) > 1:
            attrs["range"] = ref
        if len(refs) > subset.max_range_expand:
            attrs["truncated_to_first"] = len(refs)
            refs = refs[:1]
        return [f"ref:{x}" for x in refs], attrs

    seen_edges: set[tuple[str, str, str]] = set()
    sefaria_counts: Counter = Counter()
    for link, rule in sel.kept:
        a, b = link.ref_a, link.ref_b
        a_seed, b_seed = link.book_a in seeds, link.book_b in seeds
        swap = (b_seed and not a_seed) or (
            a_seed and b_seed and link.type == "commentary"
            and link.book_b in is_commentary and link.book_a not in is_commentary
        )
        if swap:
            a, b = b, a
        ra, rb = resolve(a), resolve(b)
        if ra is None or rb is None:
            continue
        (subj, sa), (obj, sb) = ra, rb
        if len(subj) > 1 and len(obj) > 1:
            obj = obj[:1]
            sb = {**sb, "object_range_collapsed": True}
        pred = predicate_for(link.type)
        attrs = {"link_type": link.type, "rule": rule}
        if sa:
            attrs["subject"] = sa
        if sb:
            attrs["object"] = sb
        for s in subj:
            for o in obj:
                if s == o or (s, pred, o) in seen_edges:
                    continue
                if s not in node_ids or o not in node_ids:
                    warn.add("links", "endpoint node missing", f"{s} -> {o}")
                    continue
                seen_edges.add((s, pred, o))
                edge(s, pred, o, "sefaria", attrs)
                sefaria_counts[pred] += 1
    rows.stats["sefaria_edges_by_predicate"] = dict(sefaria_counts.most_common())

    # 8. degrees (Sefaria links only; used for hub detection) ----------------------
    deg: Counter = Counter()
    for e in rows.edges:
        if e["origin"] == "sefaria":
            deg[e["subject_id"]] += 1
            deg[e["object_id"]] += 1
    for n in rows.nodes:
        n["degree"] = deg.get(n["id"], 0)

    rows.warnings = warn.rows()
    rows.stats["segments_by_work"] = dict(Counter(s["work"] for s in rows.segments).most_common())
    rows.stats["nodes_by_type"] = dict(Counter(n["type"] for n in rows.nodes).most_common())
    rows.stats["edges_by_origin"] = dict(Counter(e["origin"] for e in rows.edges).most_common())
    rows.stats["version_choices"] = {
        w.title: {lang: {"chosen": [c.version_title for c in cs], "considered": cs[0].considered if cs else []}
                  for lang, cs in (("en", w.en), ("he", w.he))}
        for w in works
    }
    return rows


def normalize_sections(secs: set[str], nodes: list[TextNode], warn: Warnings) -> set[str]:
    """Textual section refs from links -> section refs as TextNode.section() writes them.
    Depth-1 nodes are their own section; bare book parts of deeper nodes are dropped."""
    keys = {n.key: n for n in nodes}
    out: set[str] = set()
    for m in secs:
        r = split_ref(m)
        node = keys.get(m if r.start is None else r.book)
        if node is None:
            if r.start is not None:
                warn.add("sections", "section of a node not in the schema", m)
            continue
        if node.depth == 1:
            out.add(node.key)
        elif r.start is not None:
            out.add(m)
    return out
