"""Sefaria curated topic ontology -> content/topics.json -> kg.nodes / kg.edges.

    python -m chavruta.topics                          # fetch (cached), save content/topics.json, load into Postgres
    python -m chavruta.topics --from-file              # offline reload from content/topics.json
    python -m chavruta.topics --all-seed-sections      # cover every section of loaded seed works
    python -m chavruta.topics --dry-run                # build and print summary, write nothing to Postgres

Imports Sefaria's curated topic ontology from the public API (no key required, disk-cached under
SEFARIA_CACHE_DIR):
  1. Curated segment-to-topic links (`ref:<seg> -about-> topic:<slug>`) with data source attribution
     (Aspaklaria, Sefaria, Sefaria Learning Team, Sefer HaAggadah…), excluding user-sheet links
     (`sefaria-users` / `is_sheet`).
  2. Topic hierarchy (`topic:<child> -is_a-> topic:<parent>` and `-displays_under->`).
  3. High-precision links from chavruta `term:` concepts (`-maps_to_topic->`) — confirmed either by
     sugya co-occurrence (disambiguates homonyms such as אבל) or an unambiguous primary title match.
  4. Links from chavruta `authority:` sages (`-same_as->`) to Sefaria `person` topics (carrying
     biographical descriptions and Sefaria topic URLs).

Replaces only the `sefaria_topics` layer in one transaction; Sefaria export rows and chavruta
claims stay untouched. `chavruta.load_kg` runs the same offline builder from content/topics.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from chavruta import config
from chavruta.agent.verify import norm_he
from chavruta.sefaria.export import Export

SEFARIA_API = "https://www.sefaria.org/api"
DEFAULT_TOPICS_FILE = config.REPO / "content" / "topics.json"
EXCLUDED_DATA_SOURCES = {"sefaria-users"}
PERSON_SUBCLASSES = {"person", "author"}
COLLECTIVE_AUTHORITY_SLUGS = {"beit-hillel", "beit-shammai", "rabbis"}
EN_STOPWORDS = {"the", "a", "an", "and", "or", "of", "in", "on", "to", "for", "from", "with", "by", "but", "not", "all"}


# ---------------------------------------------------------------- normalization

def norm_en(text: str | None) -> str:
    if not text:
        return ""
    # fold diacritics (ḥ -> h, ā -> a) without erasing distinct Latin letters
    s = unicodedata.normalize("NFKD", text)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("’", "'").replace("‘", "'").replace("`", "'")
    s = re.sub(r"['\".,:;!?()\[\]]+", " ", s)
    s = re.sub(r"[-_/]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_parenthetical(text: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*", " ", text).strip()


def _title_strings(topic: dict, lang: str, primary_only: bool = False) -> list[str]:
    out: list[str] = []
    pt = topic.get("primaryTitle")
    if isinstance(pt, dict) and pt.get(lang):
        out.append(pt[lang])
    if topic.get(lang):
        out.append(topic[lang])
    if not primary_only:
        for t in topic.get("titles") or []:
            if isinstance(t, dict) and t.get("lang") == lang and t.get("text"):
                out.append(t["text"])
    seen: set[str] = set()
    uniq: list[str] = []
    for s in out:
        s = s.strip()
        if s and s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def _desc_text(desc: object, lang: str) -> str | None:
    if not isinstance(desc, dict):
        return None
    v = desc.get(lang)
    if isinstance(v, str) and v.strip():
        return v.strip()
    return None


def _topic_entry(raw: dict) -> dict:
    en_titles = _title_strings(raw, "en")
    he_titles = _title_strings(raw, "he")
    pt = raw.get("primaryTitle") if isinstance(raw.get("primaryTitle"), dict) else {}
    en = (pt.get("en") or raw.get("en") or (en_titles[0] if en_titles else raw["slug"])).strip()
    he = (pt.get("he") or raw.get("he") or (he_titles[0] if he_titles else "")).strip() or None
    return {
        "slug": raw["slug"],
        "en": en,
        "he": he,
        "titles_en": en_titles,
        "titles_he": he_titles,
        "subclass": raw.get("subclass") or None,
        "description_en": _desc_text(raw.get("description"), "en") or _desc_text(raw.get("categoryDescription"), "en"),
        "description_he": _desc_text(raw.get("description"), "he") or _desc_text(raw.get("categoryDescription"), "he"),
    }


def _data_source_info(raw: object) -> tuple[str | None, str | None]:
    """Return (slug, display_name) from Sefaria's dataSource field (dict or str)."""
    if isinstance(raw, dict):
        slug = (raw.get("slug") or "").strip() or None
        name = (raw.get("en") or raw.get("he") or slug or "").strip() or None
        return slug, name
    if isinstance(raw, str) and raw.strip():
        s = raw.strip()
        return s, s
    return None, None


# ---------------------------------------------------------------- API fetch (cached via Export)

def fetch_catalog(export: Export) -> dict[str, dict]:
    """Fetch Sefaria's curated topic catalog (/api/topics?limit=10000), indexed by slug."""
    data = export.get_json(f"{SEFARIA_API}/topics?limit=10000")
    if not isinstance(data, list):
        raise RuntimeError(f"unexpected /api/topics response: {type(data).__name__}")
    return {t["slug"]: t for t in data if isinstance(t, dict) and t.get("slug")}


def filter_curated_ref_links(raw_links: list[dict], valid_refs: set[str] | None = None) -> list[dict]:
    """Keep curated ref-topic links (excluding user-sheet links), expanded to segment refs."""
    out: list[dict] = []
    for item in raw_links:
        if not isinstance(item, dict):
            continue
        if item.get("is_sheet"):
            continue
        ds_slug, ds_name = _data_source_info(item.get("dataSource"))
        if ds_slug in EXCLUDED_DATA_SOURCES:
            continue
        topic = (item.get("topic") or "").strip()
        if not topic:
            continue
        anchor = (item.get("anchorRef") or "").strip()
        expanded = item.get("anchorRefExpanded")
        refs = [r.strip() for r in expanded if isinstance(r, str) and r.strip()] if isinstance(expanded, list) and expanded else ([anchor] if anchor else [])
        for r in refs:
            if valid_refs is not None and r not in valid_refs:
                continue
            out.append({
                "ref": r,
                "topic": topic,
                "data_source_slug": ds_slug or "sefaria",
                "data_source": ds_name or ds_slug or "Sefaria",
                "anchor_ref": anchor or r,
            })
    return out


def fetch_section_links(export: Export, sections: list[str], valid_refs: set[str] | None = None) -> list[dict]:
    """Fetch curated ref-topic links for every section in parallel."""
    urls = [(sec, f"{SEFARIA_API}/ref-topic-links/{quote(sec)}?interface_lang=english") for sec in sections]
    export.prefetch([u for _, u in urls])
    out: list[dict] = []
    for _, url in urls:
        try:
            data = export.get_json(url)
        except FileNotFoundError:
            continue
        if isinstance(data, list):
            out.extend(filter_curated_ref_links(data, valid_refs))
    return out


def fetch_topic_details(export: Export, slugs: list[str], max_hops: int = 1) -> tuple[dict[str, dict], list[dict]]:
    """Fetch /api/v2/topics/{slug}?with_links=1&with_refs=0 for `slugs` plus `max_hops` of
    `is-a` and `displays-under` parents. Returns (details_by_slug, hierarchy_edges)."""
    details: dict[str, dict] = {}
    edges: list[dict] = []
    seen_edges: set[tuple[str, str, str]] = set()
    frontier = sorted({s for s in slugs if s})

    for hop in range(max_hops + 1):
        todo = [s for s in frontier if s not in details]
        if not todo:
            break
        urls = [(s, f"{SEFARIA_API}/v2/topics/{quote(s)}?with_links=1&with_refs=0") for s in todo]
        export.prefetch([u for _, u in urls])
        nxt: set[str] = set()
        for slug, url in urls:
            try:
                raw = export.get_json(url)
            except (FileNotFoundError, RuntimeError):
                continue
            if not isinstance(raw, dict) or raw.get("error") or not raw.get("slug"):
                continue
            details[slug] = raw
            links = raw.get("links") or {}
            if not isinstance(links, dict):
                continue
            for api_type, pred in (("is-a", "is_a"), ("displays-under", "displays_under")):
                block = links.get(api_type)
                if not isinstance(block, dict):
                    continue
                for lk in block.get("links") or []:
                    if not isinstance(lk, dict) or lk.get("isInverse"):
                        continue
                    target = (lk.get("topic") or "").strip()
                    if not target or target == slug:
                        continue
                    ds_slug, ds_name = _data_source_info(lk.get("dataSource"))
                    if ds_slug in EXCLUDED_DATA_SOURCES:
                        continue
                    key = (slug, pred, target)
                    if key not in seen_edges:
                        seen_edges.add(key)
                        edges.append({
                            "from": slug,
                            "predicate": pred,
                            "to": target,
                            "data_source": ds_name or ds_slug or "sefaria",
                        })
                    if hop < max_hops and target not in details:
                        nxt.add(target)
        frontier = sorted(nxt)

    # Keep only hierarchy edges whose endpoints both resolved cleanly
    edges = [e for e in edges if e["from"] in details and e["to"] in details]
    return details, edges


# ---------------------------------------------------------------- matching (pure logic)

def _catalog_indexes(catalog: dict[str, dict]) -> tuple[dict[str, set[str]], dict[str, set[str]], dict[str, set[str]], dict[str, set[str]]]:
    """Build (he_all, en_all, he_primary, en_primary) -> set of topic slugs."""
    he_all: dict[str, set[str]] = defaultdict(set)
    en_all: dict[str, set[str]] = defaultdict(set)
    he_primary: dict[str, set[str]] = defaultdict(set)
    en_primary: dict[str, set[str]] = defaultdict(set)
    for slug, t in catalog.items():
        for h in _title_strings(t, "he", primary_only=False):
            nh = norm_he(h)
            if nh:
                he_all[nh].add(slug)
        for h in _title_strings(t, "he", primary_only=True):
            nh = norm_he(h)
            if nh:
                he_primary[nh].add(slug)
        for e in _title_strings(t, "en", primary_only=False):
            ne = norm_en(e)
            if ne:
                en_all[ne].add(slug)
            ne_plain = norm_en(_strip_parenthetical(e))
            if ne_plain:
                en_all[ne_plain].add(slug)
        for e in _title_strings(t, "en", primary_only=True):
            ne = norm_en(e)
            if ne:
                en_primary[ne].add(slug)
    return he_all, en_all, he_primary, en_primary


def match_terms(
    terms: list[dict],
    term_sugya_topics: dict[str, set[str]],
    catalog: dict[str, dict],
    person_slugs: set[str] | None = None,
    manual: dict[str, str] | None = None,
    drop: set[str] | None = None,
) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Match chavruta `term:` nodes to Sefaria topic slugs.

    Returns `(matches, ambiguous)`:
      - `matches`: `{term_slug: {"topic": sefaria_slug, "method": ..., "matched_on": ...}}`
      - `ambiguous`: `{term_slug: [candidate_slugs...]}` for human review
    """
    person_slugs = person_slugs or set()
    manual = manual or {}
    drop = drop or set()
    non_person = {s: t for s, t in catalog.items() if s not in person_slugs and t.get("subclass") not in PERSON_SUBCLASSES}
    he_all, en_all, he_primary, en_primary = _catalog_indexes(non_person)

    matches: dict[str, dict] = {}
    ambiguous: dict[str, list[str]] = {}

    for term in terms:
        tslug = term["id"].removeprefix("term:")
        if tslug in drop:
            continue
        if tslug in manual:
            target = manual[tslug]
            if target in catalog:
                matches[tslug] = {"topic": target, "method": "manual", "matched_on": "manual"}
            continue

        he_keys: list[str] = []
        en_keys: list[str] = []
        if term.get("he"):
            nh = norm_he(term["he"])
            if nh:
                he_keys.append(nh)
        for a in term.get("aliases_he", []):
            nh = norm_he(a)
            if nh and nh not in he_keys:
                he_keys.append(nh)
        # strip leading Hebrew prefix from label if label is "חצות (chatzot)"
        label = term.get("label", "")
        if "(" in label and label.endswith(")"):
            head, paren = label.split("(", 1)
            nh = norm_he(head)
            if nh and nh not in he_keys:
                he_keys.append(nh)
            ne = norm_en(paren[:-1])
            if ne and ne not in en_keys:
                en_keys.append(ne)
        else:
            ne = norm_en(label)
            if ne:
                en_keys.append(ne)
        for a in term.get("aliases_en", []):
            ne = norm_en(a)
            if ne and ne not in en_keys:
                en_keys.append(ne)

        sugya_topics = term_sugya_topics.get(term["id"], set())

        # Collect candidates with match signal
        cands: dict[str, str] = {}
        for nh in he_keys:
            if len(nh) < 2:
                continue
            for s in he_all.get(nh, ()):
                cands.setdefault(s, f"he:{nh}")
        for ne in en_keys:
            if len(ne) < 3 or ne in EN_STOPWORDS:
                continue
            for s in en_all.get(ne, ()):
                cands.setdefault(s, f"en:{ne}")

        if not cands:
            continue

        # Priority 1: confirmed by curated link to the same sugya (resolves homonyms like אבל)
        confirmed = sorted(s for s in cands if s in sugya_topics)
        if len(confirmed) == 1:
            s = confirmed[0]
            matches[tslug] = {"topic": s, "method": "sugya_confirmed", "matched_on": cands[s]}
            continue
        if len(confirmed) > 1:
            # Prefer a primary-title match among confirmed candidates
            prim_conf = [
                s for s in confirmed
                if any(s in he_primary.get(nh, ()) for nh in he_keys)
                or any(s in en_primary.get(ne, ()) for ne in en_keys)
            ]
            if len(prim_conf) == 1:
                s = prim_conf[0]
                matches[tslug] = {"topic": s, "method": "sugya_confirmed", "matched_on": cands[s]}
            else:
                ambiguous[tslug] = confirmed
            continue

        # Priority 2: unambiguous exact primary title match (>=4 chars he to avoid 3-letter homonyms like עשה/אדון/בית)
        prim_cands: dict[str, str] = {}
        for nh in he_keys:
            if len(nh) < 4:
                continue
            for s in he_primary.get(nh, ()):
                prim_cands.setdefault(s, f"he_primary:{nh}")
        for ne in en_keys:
            if len(ne) < 4 or ne in EN_STOPWORDS:
                continue
            for s in en_primary.get(ne, ()):
                prim_cands.setdefault(s, f"en_primary:{ne}")

        if len(prim_cands) == 1:
            s, why = next(iter(prim_cands.items()))
            matches[tslug] = {"topic": s, "method": "exact_primary_title", "matched_on": why}
        elif len(cands) > 1:
            ambiguous[tslug] = sorted(cands)

    return matches, ambiguous


def candidate_authority_slugs(authorities: list[dict], catalog: dict[str, dict]) -> dict[str, list[tuple[str, str]]]:
    """Find candidate Sefaria topic slugs for each authority node using catalog titles."""
    he_all, en_all, _, _ = _catalog_indexes(catalog)
    out: dict[str, list[tuple[str, str]]] = {}
    for auth in authorities:
        aslug = auth["id"].removeprefix("authority:")
        if aslug in ("stam", "mishnah", "baraita"):
            continue
        label = auth.get("label", "")
        names_en = [norm_en(label)]
        for a in auth.get("aliases_en", []):
            ne = norm_en(a)
            if ne and ne not in names_en:
                names_en.append(ne)
        names_he = [norm_he(a) for a in auth.get("aliases_he", []) if norm_he(a)]

        # Also try exact slug match if present in catalog
        cands: dict[str, str] = {}
        if aslug in catalog:
            cands[aslug] = f"slug:{aslug}"
        for ne in names_en:
            if not ne or len(ne) < 3:
                continue
            for s in en_all.get(ne, ()):
                cands.setdefault(s, f"en:{ne}")
        for nh in names_he:
            if not nh or len(nh) < 2:
                continue
            for s in he_all.get(nh, ()):
                cands.setdefault(s, f"he:{nh}")
        if cands:
            out[aslug] = sorted(cands.items())
    return out


def match_authorities(
    authorities: list[dict],
    catalog: dict[str, dict],
    details: dict[str, dict],
    manual: dict[str, str] | None = None,
    drop: set[str] | None = None,
) -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Link `authority:` nodes to Sefaria person (or collective school) topics.

    Only accepts topics whose v2 detail confirms `subclass == "person"` (or known collective
    schools like `beit-hillel` / `beit-shammai`), preventing false matches against concept topics.
    """
    manual = manual or {}
    drop = drop or set()
    cands_by_auth = candidate_authority_slugs(authorities, catalog)
    matches: dict[str, dict] = {}
    ambiguous: dict[str, list[str]] = {}

    for auth in authorities:
        aslug = auth["id"].removeprefix("authority:")
        if aslug in drop:
            continue
        if aslug in manual:
            target = manual[aslug]
            if target in details or target in catalog:
                matches[aslug] = {"topic": target, "method": "manual", "matched_on": "manual"}
            continue
        raw_cands = cands_by_auth.get(aslug, [])
        valid = [
            (slug, why) for slug, why in raw_cands
            if (details.get(slug, {}).get("subclass") in PERSON_SUBCLASSES)
            or (slug in COLLECTIVE_AUTHORITY_SLUGS and aslug == slug)
        ]
        if len(valid) == 1:
            s, why = valid[0]
            matches[aslug] = {"topic": s, "method": "person_title", "matched_on": why}
        elif len(valid) > 1:
            # Prefer exact slug match among valid person candidates
            exact = [(s, w) for s, w in valid if s == aslug]
            if len(exact) == 1:
                s, why = exact[0]
                matches[aslug] = {"topic": s, "method": "person_slug", "matched_on": why}
            else:
                ambiguous[aslug] = [s for s, _ in valid]

    return matches, ambiguous


# ---------------------------------------------------------------- KG row builder (offline)

@dataclass
class TopicRows:
    nodes: list[dict] = field(default_factory=list)
    node_aliases: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)

    def counts(self) -> dict[str, int]:
        return {"nodes": len(self.nodes), "node_aliases": len(self.node_aliases), "edges": len(self.edges)}


def build_topics(data: dict, existing_nodes: set[str]) -> TopicRows:
    """Build kg.nodes / kg.node_aliases / kg.edges from a topics snapshot (`content/topics.json`).
    Pure logic, no network or DB I/O."""
    tr = TopicRows()
    topics_meta: dict[str, dict] = data.get("topics") or {}
    made_topics: set[str] = set()
    seen_alias: set[tuple[str, str]] = set()
    seen_edge: set[tuple[str, str, str]] = set()

    def ensure_topic(slug: str) -> str | None:
        tid = f"topic:{slug}"
        if tid in made_topics or tid in existing_nodes:
            return tid
        meta = topics_meta.get(slug)
        if not meta:
            return None
        en = meta.get("en") or slug
        he = meta.get("he")
        label = f"{en} ({he})" if he and he != en else en
        attrs = {
            "origin": "sefaria_topics",
            "slug": slug,
            "en": en,
            **({"he": he} if he else {}),
            **({"subclass": meta["subclass"]} if meta.get("subclass") else {}),
            **({"description_en": meta["description_en"]} if meta.get("description_en") else {}),
            **({"description_he": meta["description_he"]} if meta.get("description_he") else {}),
            "sefaria_url": f"https://www.sefaria.org/topics/{slug}",
        }
        tr.nodes.append({"id": tid, "type": "topic", "label": label, "work": None, "degree": 0, "attrs": attrs})
        made_topics.add(tid)
        if meta.get("subclass") in PERSON_SUBCLASSES:
            tr.stats["person_topics"] += 1
        for a in meta.get("titles_en") or []:
            if a and (tid, a) not in seen_alias:
                seen_alias.add((tid, a))
                tr.node_aliases.append({"node_id": tid, "alias": a, "lang": "en"})
        for a in meta.get("titles_he") or []:
            if a and (tid, a) not in seen_alias:
                seen_alias.add((tid, a))
                tr.node_aliases.append({"node_id": tid, "alias": a, "lang": "he"})
        return tid

    def add_edge(subj: str, pred: str, obj: str, attrs: dict | None = None) -> None:
        key = (subj, pred, obj)
        if key in seen_edge:
            return
        seen_edge.add(key)
        tr.edges.append({
            "subject_id": subj, "predicate": pred, "object_id": obj,
            "origin": "sefaria_topics", "claim_id": None, "attrs": attrs or {},
        })
        tr.stats[f"edges_{pred}"] += 1

    # 1. Curated segment -> topic `about` edges (merged per (ref, topic) with all data sources)
    about_grouped: dict[tuple[str, str], dict] = {}
    for lk in data.get("ref_links") or []:
        rid = f"ref:{lk['ref']}"
        if rid not in existing_nodes:
            continue
        tid = ensure_topic(lk["topic"])
        if not tid:
            continue
        g = about_grouped.setdefault((rid, tid), {"sources": set(), "source_slugs": set(), "anchors": set()})
        g["sources"].add(lk.get("data_source") or "Sefaria")
        g["source_slugs"].add(lk.get("data_source_slug") or "sefaria")
        if lk.get("anchor_ref"):
            g["anchors"].add(lk["anchor_ref"])
    for (rid, tid), g in sorted(about_grouped.items()):
        srcs = sorted(g["sources"])
        add_edge(rid, "about", tid, {
            "data_source": srcs[0],
            "data_sources": srcs,
            "data_source_slugs": sorted(g["source_slugs"]),
            "anchor_refs": sorted(g["anchors"]),
        })

    # 2. Topic hierarchy (`is_a`, `displays_under`)
    for h in data.get("hierarchy") or []:
        pred = h.get("predicate")
        if pred not in ("is_a", "displays_under"):
            continue
        src = ensure_topic(h["from"])
        dst = ensure_topic(h["to"])
        if src and dst and src != dst:
            add_edge(src, pred, dst, {"data_source": h.get("data_source") or "sefaria"})

    # 3. Term -> topic links (`maps_to_topic`)
    for tslug, info in sorted((data.get("term_links") or {}).items()):
        term_id = f"term:{tslug}"
        if term_id not in existing_nodes:
            continue
        tid = ensure_topic(info["topic"])
        if tid:
            add_edge(term_id, "maps_to_topic", tid, {
                "method": info.get("method"),
                "matched_on": info.get("matched_on"),
            })

    # 4. Authority -> person topic links (`same_as`)
    for aslug, info in sorted((data.get("authority_links") or {}).items()):
        auth_id = f"authority:{aslug}"
        if auth_id not in existing_nodes:
            continue
        tid = ensure_topic(info["topic"])
        if tid:
            add_edge(auth_id, "same_as", tid, {
                "method": info.get("method"),
                "matched_on": info.get("matched_on"),
            })

    # Compute degree on created topic nodes for hub detection
    deg: Counter = Counter()
    for e in tr.edges:
        if e["subject_id"] in made_topics:
            deg[e["subject_id"]] += 1
        if e["object_id"] in made_topics:
            deg[e["object_id"]] += 1
    for n in tr.nodes:
        n["degree"] = deg[n["id"]]

    return tr


# ---------------------------------------------------------------- database I/O

def _cur(conn):
    from psycopg.rows import tuple_row
    return conn.cursor(row_factory=tuple_row)


def read_snapshot(path: Path = DEFAULT_TOPICS_FILE) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _db_context(conn, all_seed_sections: bool = False, sections: list[str] | None = None) -> dict:
    """Gather loaded segments, sections, terms, authorities, and term->sugya-segments from Postgres."""
    cur = _cur(conn)
    if sections:
        sec_list = sorted(set(sections))
    elif all_seed_sections:
        sec_list = [r[0] for r in cur.execute("""
            select distinct s.section from kg.segments s
            join kg.works w on w.title = s.work where w.is_seed order by s.section
        """).fetchall()]
    else:
        sec_list = [r[0] for r in cur.execute("""
            select distinct s.section from kg.edges e
            join kg.segments s on ('ref:' || s.ref) = e.object_id
            where e.predicate = 'covers' order by s.section
        """).fetchall()]

    valid_refs = {r[0] for r in cur.execute("select ref from kg.segments where section = any(%s)", [sec_list]).fetchall()}
    existing_nodes = {r[0] for r in cur.execute(
        "select id from kg.nodes where coalesce(attrs->>'origin', '') <> 'sefaria_topics'").fetchall()}

    aliases_by_node: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"en": [], "he": []})
    for nid, alias, lang in cur.execute("select node_id, alias, lang from kg.node_aliases").fetchall():
        bucket = "he" if lang == "he" else "en"
        aliases_by_node[nid][bucket].append(alias)

    terms = []
    for nid, label, attrs in cur.execute("select id, label, attrs from kg.nodes where type = 'term' order by id").fetchall():
        a = attrs or {}
        terms.append({
            "id": nid, "label": label, "he": a.get("he"), "level": a.get("level"),
            "aliases_en": aliases_by_node[nid]["en"], "aliases_he": aliases_by_node[nid]["he"],
        })

    authorities = []
    for nid, label, attrs in cur.execute("select id, label, attrs from kg.nodes where type = 'authority' order by id").fetchall():
        a = attrs or {}
        authorities.append({
            "id": nid, "label": label, "era": a.get("era"),
            "aliases_en": aliases_by_node[nid]["en"], "aliases_he": aliases_by_node[nid]["he"],
        })

    # Map term_id -> set of segment refs covered by any sugya using that term
    term_refs: dict[str, set[str]] = defaultdict(set)
    for term_id, seg_id in cur.execute("""
        select c.object_id, e.object_id
        from kg.claims c
        join kg.edges e on e.subject_id = c.subject_id and e.predicate = 'covers'
        where c.predicate = 'uses_term'
    """).fetchall():
        term_refs[term_id].add(seg_id.removeprefix("ref:"))

    return {
        "sections": sec_list,
        "valid_refs": valid_refs,
        "existing_nodes": existing_nodes,
        "terms": terms,
        "authorities": authorities,
        "term_refs": term_refs,
    }


def fetch_and_build_snapshot(
    export: Export,
    ctx: dict,
    prev: dict | None = None,
) -> dict:
    """Fetch Sefaria curated topics for `ctx['sections']`, match terms/authorities, return JSON snapshot."""
    prev = prev or {}
    manual_terms = dict(prev.get("manual_term_links") or {})
    drop_terms = set(prev.get("drop_term_links") or [])
    manual_auths = dict(prev.get("manual_authority_links") or {})
    drop_auths = set(prev.get("drop_authority_links") or [])

    catalog = fetch_catalog(export)
    ref_links = fetch_section_links(export, ctx["sections"], ctx["valid_refs"])

    # Determine which topic slugs are linked to segments of each sugya
    ref_to_topics: dict[str, set[str]] = defaultdict(set)
    for lk in ref_links:
        ref_to_topics[lk["ref"]].add(lk["topic"])

    term_sugya_topics: dict[str, set[str]] = {}
    for term_id, refs in ctx["term_refs"].items():
        ts: set[str] = set()
        for r in refs:
            ts |= ref_to_topics.get(r, set())
        term_sugya_topics[term_id] = ts

    # Candidate person slugs for authorities so we can confirm subclass == 'person' via v2/topics
    auth_cand_map = candidate_authority_slugs(ctx["authorities"], catalog)
    auth_cand_slugs = {s for pairs in auth_cand_map.values() for s, _ in pairs} | set(manual_auths.values())

    # Preliminary slugs to fetch full v2 details + hierarchy for
    ref_topic_slugs = {lk["topic"] for lk in ref_links}
    # First pass term matching (catalog-wide, refined once person_slugs are known)
    prelim_slugs = ref_topic_slugs | auth_cand_slugs | set(manual_terms.values())
    details, hierarchy = fetch_topic_details(export, sorted(prelim_slugs), max_hops=1)

    person_slugs = {s for s, d in details.items() if d.get("subclass") in PERSON_SUBCLASSES}
    term_links, term_ambiguous = match_terms(
        ctx["terms"], term_sugya_topics, catalog,
        person_slugs=person_slugs, manual=manual_terms, drop=drop_terms,
    )
    authority_links, authority_ambiguous = match_authorities(
        ctx["authorities"], catalog, details, manual=manual_auths, drop=drop_auths,
    )

    # Fetch v2 details + hierarchy for any newly matched term topics not yet fetched
    extra_slugs = sorted({info["topic"] for info in term_links.values()} - set(details))
    if extra_slugs:
        extra_details, extra_hier = fetch_topic_details(export, extra_slugs, max_hops=1)
        details.update(extra_details)
        seen_h = {(h["from"], h["predicate"], h["to"]) for h in hierarchy}
        for h in extra_hier:
            k = (h["from"], h["predicate"], h["to"])
            if k not in seen_h:
                seen_h.add(k)
                hierarchy.append(h)

    # Keep only topics referenced by ref_links, hierarchy, term_links, or authority_links
    used_slugs: set[str] = (
        ref_topic_slugs
        | {h["from"] for h in hierarchy}
        | {h["to"] for h in hierarchy}
        | {info["topic"] for info in term_links.values()}
        | {info["topic"] for info in authority_links.values()}
    )
    topics_out: dict[str, dict] = {}
    for s in sorted(used_slugs):
        raw = details.get(s) or catalog.get(s)
        if raw:
            topics_out[s] = _topic_entry(raw)

    # Keep hierarchy edges where both endpoints are in topics_out
    hierarchy_out = sorted(
        [h for h in hierarchy if h["from"] in topics_out and h["to"] in topics_out],
        key=lambda h: (h["from"], h["predicate"], h["to"]),
    )
    ref_links_out = sorted(ref_links, key=lambda r: (r["ref"], r["topic"], r["data_source_slug"]))

    return {
        "source": "Sefaria Topics API (curated links only; sefaria-users / sheets excluded)",
        "sections": ctx["sections"],
        "topics": topics_out,
        "ref_links": ref_links_out,
        "hierarchy": hierarchy_out,
        "term_links": dict(sorted(term_links.items())),
        "authority_links": dict(sorted(authority_links.items())),
        "ambiguous_terms": dict(sorted(term_ambiguous.items())),
        "ambiguous_authorities": dict(sorted(authority_ambiguous.items())),
        "manual_term_links": manual_terms,
        "drop_term_links": sorted(drop_terms),
        "manual_authority_links": manual_auths,
        "drop_authority_links": sorted(drop_auths),
    }


def replace_layer(conn, tr: TopicRows) -> dict[str, int]:
    """Atomically replace the `sefaria_topics` layer in Postgres."""
    from chavruta.load_kg import TABLES, _value
    cols = dict(TABLES)
    cur = _cur(conn)
    with conn.transaction():
        cur.execute("set constraints all deferred")
        cur.execute("delete from kg.edges where origin = 'sefaria_topics'")
        cur.execute("delete from kg.node_aliases where node_id in (select id from kg.nodes where attrs->>'origin' = 'sefaria_topics')")
        cur.execute("delete from kg.nodes where attrs->>'origin' = 'sefaria_topics'")
        for table in ("nodes", "node_aliases", "edges"):
            data = getattr(tr, table)
            if not data:
                continue
            with cur.copy(f"copy kg.{table} ({', '.join(cols[table])}) from stdin") as cp:
                for r in data:
                    cp.write_row([_value(c, r.get(c)) for c in cols[table]])
        cur.execute("set constraints all immediate")

        def one(sql: str) -> int:
            return cur.execute(sql).fetchone()[0]

        got = {
            "nodes": one("select count(*) from kg.nodes where attrs->>'origin' = 'sefaria_topics'"),
            "node_aliases": one("""select count(*) from kg.node_aliases a join kg.nodes n on n.id = a.node_id
                                   where n.attrs->>'origin' = 'sefaria_topics'"""),
            "edges": one("select count(*) from kg.edges where origin = 'sefaria_topics'"),
        }
        if got != tr.counts():
            raise RuntimeError(f"row counts differ after insert: got {got}, expected {tr.counts()}")
    return got


def summary(tr: TopicRows, snapshot: dict) -> str:
    ds_counts = Counter(lk.get("data_source", "Sefaria") for lk in snapshot.get("ref_links") or [])
    lines = [
        "rows: " + ", ".join(f"{k} {v}" for k, v in tr.counts().items()),
        "stats: " + ", ".join(f"{k} {v}" for k, v in sorted(tr.stats.items())),
        "curated link sources: " + ", ".join(f"{k} {v}" for k, v in ds_counts.most_common()),
        f"matched: {len(snapshot.get('term_links') or {})} terms, {len(snapshot.get('authority_links') or {})} authorities "
        f"(ambiguous for review: {len(snapshot.get('ambiguous_terms') or {})} terms, "
        f"{len(snapshot.get('ambiguous_authorities') or {})} authorities)",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--topics-file", type=Path, default=DEFAULT_TOPICS_FILE)
    ap.add_argument("--from-file", action="store_true", help="load from existing content/topics.json without network calls")
    ap.add_argument("--all-seed-sections", action="store_true", help="fetch links for all sections of loaded seed works")
    ap.add_argument("--sections", help="comma-separated section names (default: sections covered by loaded sugyot)")
    ap.add_argument("--refresh", action="store_true", help="ignore the HTTP download cache")
    ap.add_argument("--no-save", action="store_true", help="do not overwrite content/topics.json")
    ap.add_argument("--dry-run", action="store_true", help="build and print summary; no database writes")
    ap.add_argument("--database-url")
    a = ap.parse_args(argv)

    import psycopg

    from chavruta.migrate import migrate

    url = config.database_url(a.database_url)
    with psycopg.connect(url, autocommit=True) as conn:
        applied = migrate(conn)
        if applied:
            print("migrations applied: " + ", ".join(applied))

    with psycopg.connect(url) as conn:
        sec_arg = [s.strip() for s in a.sections.split(",") if s.strip()] if a.sections else None
        ctx = _db_context(conn, all_seed_sections=a.all_seed_sections, sections=sec_arg)
        if a.from_file:
            snap = read_snapshot(a.topics_file)
            if not snap:
                print(f"error: {a.topics_file} not found", file=sys.stderr)
                return 1
        else:
            print(f"fetching curated Sefaria topics for {len(ctx['sections'])} section(s)...")
            export = Export(config.cache_dir(), refresh=a.refresh)
            snap = fetch_and_build_snapshot(export, ctx, prev=read_snapshot(a.topics_file))
            if not a.no_save:
                a.topics_file.parent.mkdir(parents=True, exist_ok=True)
                a.topics_file.write_text(json.dumps(snap, ensure_ascii=False, indent=2) + "\n")
                print(f"wrote {a.topics_file}")

        tr = build_topics(snap, ctx["existing_nodes"])
        print(summary(tr, snap))
        if a.dry_run:
            print("dry run, nothing written")
            return 0
        replace_layer(conn, tr)
    print("loaded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
