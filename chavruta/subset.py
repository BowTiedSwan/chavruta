"""Subset definition: which works are loaded whole, and which links pull in neighbours.

A subset file (subsets/*.json) names seed works and neighbourhood rules:

    {"name": "berakhot",
     "seed_works": ["Berakhot", "Rashi on Berakhot", ...],
     "neighborhood": [{"name": "halakhic codes", "link_types": ["ein mishpat / ner mitsvah"]},
                      {"name": "verse citations", "link_types": [""], "categories": ["Tanakh"]}],
     ...}

Links between two seed works are always kept. A link with one seed end is kept when it
matches a rule (link type, and the other end's top category if the rule lists any); the
other end's section is then loaded. Untyped links have link type "".
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from chavruta.sefaria.export import Link
from chavruta.sefaria.refs import split_ref


@dataclass
class Rule:
    name: str
    link_types: list[str]
    categories: list[str] = field(default_factory=list)          # top category from the links CSV
    title_categories: list[list[str]] = field(default_factory=list)  # category-path prefixes from books.json

    def matches(self, link_type: str, other_category: str, other_path: list[str] | None = None) -> bool:
        if link_type not in self.link_types:
            return False
        if self.categories and other_category not in self.categories:
            return False
        if self.title_categories:
            path = other_path or []
            return any(path[: len(p)] == p for p in self.title_categories)
        return True


@dataclass
class Subset:
    name: str
    seed_works: list[str]
    rules: list[Rule]
    max_range_expand: int
    literal_bold_versions: list[str]
    version_preferences: dict
    raw: dict

    @classmethod
    def load(cls, path: str | Path) -> "Subset":
        raw = json.loads(Path(path).read_text())
        return cls(
            name=raw["name"],
            seed_works=raw["seed_works"],
            rules=[Rule(r["name"], r["link_types"], r.get("categories", []), r.get("title_categories", []))
                   for r in raw.get("neighborhood", [])],
            max_range_expand=int(raw.get("max_range_expand", 20)),
            literal_bold_versions=raw.get("literal_bold_versions", []),
            version_preferences=raw.get("version_preferences", {}),
            raw=raw,
        )

    def prefs(self, policy: str, lang: str) -> list[str]:
        return self.version_preferences.get(policy, {}).get(lang, [])


def resolve_title(book_part: str, titles: set[str]) -> str | None:
    """'Tur, Orach Chayim' -> 'Tur'; exact titles win ('Mishneh Torah, Reading the Shema')."""
    if book_part in titles:
        return book_part
    parts = book_part.split(", ")
    for n in range(len(parts) - 1, 0, -1):
        cand = ", ".join(parts[:n])
        if cand in titles:
            return cand
    return None


def needed_sections(ref: str) -> set[str]:
    """Section refs a link endpoint touches, textually ('Pesachim 119a:4' -> {'Pesachim 119a'}).
    The bare book part is included so depth-1 nodes (whose section is the node) match."""
    r = split_ref(ref)
    out = {r.book}
    if r.first_component:
        out.add(f"{r.book} {r.first_component}")
    if r.end_first_component:
        out.add(f"{r.book} {r.end_first_component}")
    return out


@dataclass
class Selection:
    kept: list[tuple[Link, str]]                # (link, rule name or 'seed-seed')
    needed: dict[str, set[str]]                 # index title -> section refs to load
    dropped: Counter
    unresolved_books: Counter


def select_links(links, subset: Subset, titles: set[str], paths: dict[str, list[str]] | None = None) -> Selection:
    """`paths` maps index titles to their books.json category path (for title_categories rules)."""
    paths = paths or {}
    seeds = set(subset.seed_works)
    kept: list[tuple[Link, str]] = []
    needed: dict[str, set[str]] = defaultdict(set)
    dropped: Counter = Counter()
    unresolved: Counter = Counter()
    for link in links:
        a_seed = link.book_a in seeds
        b_seed = link.book_b in seeds
        if not (a_seed or b_seed):
            continue
        if a_seed and b_seed:
            kept.append((link, "seed-seed"))
            continue
        other_book, other_cat, other_ref = (
            (link.book_b, link.cat_b, link.ref_b) if a_seed else (link.book_a, link.cat_a, link.ref_a)
        )
        title = resolve_title(other_book, titles)
        rule = next((r for r in subset.rules if r.matches(link.type, other_cat, paths.get(title or ""))), None)
        if rule is None:
            dropped[link.type or "(untyped)"] += 1
            continue
        if title is None:
            unresolved[other_book] += 1
            continue
        kept.append((link, rule.name))
        if title not in seeds:
            needed[title] |= needed_sections(other_ref)
    return Selection(kept, dict(needed), dropped, unresolved)
