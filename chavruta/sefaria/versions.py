"""Choosing one version per work and language, license-aware.

Each version JSON carries its own `license`. books.json does not, so candidates are
downloaded (cached) in preference order:

- foreign-language versions filed under English/ ("… [ru]", "… [pt]") and `merged`
  (no single license) are never candidates;
- policy 'open' drops CC-BY-NC and unknown licenses; 'demo' accepts anything;
- for neighbourhood works the first candidate covering every needed section wins;
- for seed works every candidate is scored and the first one within 5% of the best
  segment count wins, so a preferred translation beats a marginally longer one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from chavruta.sefaria.export import Export
from chavruta.sefaria.schema import TextNode, iter_segments

LICENSE_RANK = {"Public Domain": 0, "CC0": 1, "CC-BY": 2, "CC-BY-SA": 3, "CC-BY-NC": 4}
OPEN_LICENSES = {"Public Domain", "CC0", "CC-BY", "CC-BY-SA"}
_FOREIGN = re.compile(r"\[[A-Za-z]{2,3}\]\s*$")
MAX_CANDIDATES = 8


@dataclass
class Chosen:
    version_title: str
    license: str | None
    source_url: str | None
    actual_language: str | None
    segments: dict[str, tuple[TextNode, tuple[int, ...], str]] = field(default_factory=dict)  # ref -> (node, idx, html)
    considered: list[dict] = field(default_factory=list)


def license_allowed(lic: str | None, policy: str) -> bool:
    return policy == "demo" or (lic in OPEN_LICENSES)


def language_ok(v: dict, lang: str) -> bool:
    actual = (v.get("actualLanguage") or "").lower()
    if lang == "en":
        return actual in ("en", "")
    return actual in ("he", "arc", "jrb", "") or v.get("direction") == "rtl"


def candidates(export: Export, title: str, lang: str, prefs: list[str]) -> list[dict]:
    folder = "English" if lang == "en" else "Hebrew"
    entries = [
        e for e in export.version_entries(title, folder)
        if e["versionTitle"] != "merged" and not _FOREIGN.search(e["versionTitle"])
    ]
    rank = {v: i for i, v in enumerate(prefs)}
    entries.sort(key=lambda e: (rank.get(e["versionTitle"], len(prefs)), e["versionTitle"]))
    return entries[:MAX_CANDIDATES]


def collect(nodes: list[TextNode], text_root, wanted_sections: set[str] | None):
    out: dict[str, tuple[TextNode, tuple[int, ...], str]] = {}
    for node in nodes:
        for idx, raw in iter_segments(node, text_root):
            if wanted_sections is not None and node.section(idx) not in wanted_sections:
                continue
            out[node.ref(idx)] = (node, idx, raw)
    return out


def sections_of(c: Chosen) -> set[str]:
    return {node.section(idx) for node, idx, _ in c.segments.values()}


def choose(export: Export, title: str, lang: str, nodes: list[TextNode], wanted_sections: set[str] | None,
           prefs: list[str], policy: str) -> list[Chosen]:
    """[primary, *fills]. Fills only exist for neighbourhood works no single version covers
    (Tur ships one Hebrew version per part): each fill contributes only the needed sections
    still missing, so every segment comes from exactly one version."""
    entries = candidates(export, title, lang, prefs)
    # Seeds score every candidate; neighbourhood works usually stop at the first.
    export.prefetch([e["json_url"] for e in (entries if wanted_sections is None else entries[:3])])
    scored: list[tuple[Chosen, int]] = []
    considered: list[dict] = []
    for e in entries:
        try:
            v = export.version(e)
        except Exception as err:  # noqa: BLE001
            considered.append({"version": e["versionTitle"], "skipped": f"download failed: {err}"})
            continue
        lic = v.get("license")
        if not language_ok(v, lang):
            considered.append({"version": e["versionTitle"], "skipped": f"actualLanguage={v.get('actualLanguage')}"})
            continue
        if not license_allowed(lic, policy):
            considered.append({"version": e["versionTitle"], "skipped": f"license {lic} not allowed under '{policy}'"})
            continue
        segs = collect(nodes, v.get("text"), wanted_sections)
        if not segs:
            considered.append({"version": e["versionTitle"], "skipped": "no text in needed sections"})
            continue
        c = Chosen(e["versionTitle"], lic, v.get("versionSource"), v.get("actualLanguage"), segs)
        considered.append({"version": e["versionTitle"], "license": lic, "segments": len(segs)})
        if wanted_sections is not None:
            covered = sections_of(c)
            if covered >= wanted_sections:
                c.considered = considered
                return [c]
            scored.append((c, len(covered)))
        else:
            scored.append((c, len(segs)))
    if not scored:
        return []
    best = max(n for _, n in scored)
    primary = next(c for c, n in scored if n >= 0.95 * best)  # preference order is preserved in `scored`
    primary.considered = considered
    out = [primary]
    if wanted_sections is not None:
        covered = sections_of(primary)
        for c, _ in scored:
            if c is primary:
                continue
            gain = (sections_of(c) & wanted_sections) - covered
            if gain:
                c.segments = {r: v for r, v in c.segments.items() if v[0].section(v[1]) in gain}
                covered |= gain
                out.append(c)
    return out
