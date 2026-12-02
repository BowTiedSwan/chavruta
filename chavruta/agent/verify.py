"""Deterministic checks on model output. These are code, not prompts: a quote either appears in
the segment's text or it does not.

- quote_aramaic must be inside the segment's Aramaic (compared without vowels, punctuation or
  spacing differences);
- quote_en must be inside the segment's literal translation; when it is found only in the full
  English, it is Steinsaltz's gloss and is reported as such;
- segment refs must belong to the passage; move references must point at earlier moves.
"""

from __future__ import annotations

import re

from chavruta.sefaria.text import hebrew_plain

_HE_NOISE = re.compile(r"[^א-ת\s]")
_EN_NOISE = re.compile(r"[^a-z0-9\s]")
_WS = re.compile(r"\s+")
_HEBREW = re.compile(r"[\u0590-\u05FF]")


def norm_he(s: str) -> str:
    return _WS.sub(" ", _HE_NOISE.sub(" ", hebrew_plain(s or ""))).strip()


def norm_en(s: str) -> str:
    s = (s or "").lower().replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("ḥ", "h").replace("Ḥ", "h").replace("ẓ", "z").replace("ẖ", "h")
    return _WS.sub(" ", _EN_NOISE.sub(" ", s)).strip()


def contains(haystack: str, needle: str) -> bool:
    return bool(needle) and needle in haystack


def verify_moves(moves: list[dict], segments: dict[str, dict]) -> dict:
    """segments: ref -> {"he", "en_literal", "en"}. Returns per-move problems and totals."""
    problems: dict[str, list[str]] = {}
    seen: list[str] = []
    ids = [m["id"] for m in moves]
    if len(set(ids)) != len(ids):
        problems["_map"] = ["duplicate move ids"]
    he_ok = en_ok = en_checked = 0
    for m in moves:
        errs: list[str] = []
        seg = segments.get(m["segment_ref"])
        if seg is None:
            errs.append(f"segment_ref {m['segment_ref']!r} is not a segment of this passage")
        else:
            q = norm_he(m.get("quote_aramaic", ""))
            he = norm_he(seg.get("he") or "")
            if len(q.split()) < 2 and q != he:  # a one-word segment may be quoted whole
                errs.append("quote_aramaic must be at least two words of the segment's Aramaic")
            elif not contains(he, q):
                errs.append("quote_aramaic is not in this segment's Aramaic (copy it exactly)")
            else:
                he_ok += 1
            qe = norm_en(m.get("quote_en", ""))
            if qe:
                en_checked += 1
                lit = norm_en(seg.get("en_literal") or "")
                full = norm_en(seg.get("en") or "")
                if lit and contains(lit, qe):
                    en_ok += 1
                elif lit and contains(full, qe):
                    errs.append("quote_en comes from the explanatory gloss (en_full), not the literal translation")
                elif not lit and contains(full, qe):
                    en_ok += 1  # no literal layer for this version: full text is the translation
                else:
                    errs.append("quote_en is not in this segment's en_literal (copy it exactly or leave it empty)")
        for r in m.get("responds_to", []):
            if r == m["id"]:
                errs.append("a move cannot respond to itself")
            elif r not in seen:
                errs.append(f"responds_to {r!r} is not an earlier move")
        if errs:
            problems[m["id"]] = errs
        seen.append(m["id"])
    n = len(moves)
    return {
        "moves": n,
        "verified": sum(1 for m in moves if m["id"] not in problems),
        "aramaic_quote_pass": round(he_ok / n, 3) if n else None,
        "english_quote_pass": round(en_ok / en_checked, 3) if en_checked else None,
        "problems": problems,
    }


def verify_names(items: list[dict], field: str, label: str) -> list[str]:
    """Speakers and holders must be transliterated: authority ids are built from them."""
    return [f"{it.get('id') or label}: {field} {it.get(field)!r} must be in English transliteration "
            f"(as en_literal names him), not Hebrew script" for it in items if _HEBREW.search(it.get(field) or "")]


def verify_references(ids: set[str], items: list[dict], fields: tuple[str, ...]) -> list[str]:
    """Every listed move id in later stages must exist in the map."""
    out = []
    for it in items:
        for f in fields:
            v = it.get(f)
            vals = v if isinstance(v, list) else ([v] if v else [])
            for x in vals:
                if x not in ids:
                    out.append(f"{it.get('id') or it.get('move_id') or it.get('term')}: unknown move id {x!r} in {f}")
    return out


def verify_terms(terms: list[dict], segments: dict[str, dict]) -> list[str]:
    corpus = " ".join(norm_he(s.get("he") or "") for s in segments.values())
    errs = [f"term {t['term']!r}: aramaic {t['aramaic']!r} not found in the passage"
            for t in terms if not contains(corpus, norm_he(t.get("aramaic", "")))]
    errs += verify_names([t for t in terms if t.get("defined_by")], "defined_by", "term")
    return errs


def verify_inferences(inferences: list[dict], moves: list[dict], segments: dict[str, dict]) -> list[str]:
    """Deterministic symbolic checks on Talmudic inference rules (13 middot):
    - move_id must be an inference-eligible move kind and cannot cite itself or later moves as premises;
    - kal_vachomer requires KalVachomerForm + dayo_applies bool, distinct minor/major cases, and
      consistency with the dayo limit (an inference whose derived ruling exceeds its source cannot
      be marked valid_by_its_own_rules='yes' when dayo applies, nor set dayo_applies=False);
    - gezeirah_shavah requires shared_word grounded in the passage text;
    - binyan_av requires common_feature; ukimta requires distinction;
    - contradiction_between_sources requires at least one premise move when earlier moves exist."""
    from chavruta.agent.contracts import INFERENCE_MOVE_KINDS

    pos = {m["id"]: i for i, m in enumerate(moves)}
    kind_of = {m["id"]: m["kind"] for m in moves}
    corpus = " ".join(norm_he(s.get("he") or "") for s in segments.values())
    errs: list[str] = []

    for inf in inferences:
        mid = inf.get("move_id")
        kind = inf.get("kind")
        m_kind = kind_of.get(mid)
        if m_kind and m_kind not in INFERENCE_MOVE_KINDS:
            errs.append(f"{mid}: is a {m_kind} move; classify only moves of kind "
                        f"{', '.join(sorted(INFERENCE_MOVE_KINDS))} (questions, stories, verses and Mishnah citations are premises)")
        for pid in inf.get("premise_move_ids") or []:
            if pid == mid:
                errs.append(f"{mid}: premise_move_ids cannot reference itself")
            elif mid in pos and pid in pos and pos[pid] >= pos[mid]:
                errs.append(f"{mid}: premise {pid!r} is not an earlier move")

        kv = inf.get("kal_vachomer")
        dayo = inf.get("dayo_applies")
        if kind == "kal_vachomer":
            if dayo is None:
                errs.append(f"{mid}: kal_vachomer requires dayo_applies to be true or false (not null)")
            if not isinstance(kv, dict):
                errs.append(f"{mid}: kal_vachomer requires the structured kal_vachomer form "
                            "(minor_case, major_case, minor_ruling, derived_ruling, exceeds_source)")
            else:
                minor = (kv.get("minor_case") or "").strip()
                major = (kv.get("major_case") or "").strip()
                if not minor or not major:
                    errs.append(f"{mid}: kal_vachomer requires non-empty minor_case and major_case")
                elif norm_en(minor) == norm_en(major) and norm_he(minor) == norm_he(major):
                    errs.append(f"{mid}: kal_vachomer minor_case and major_case must be distinct cases")
                if not (kv.get("minor_ruling") or "").strip() or not (kv.get("derived_ruling") or "").strip():
                    errs.append(f"{mid}: kal_vachomer requires non-empty minor_ruling and derived_ruling")
                exceeds = bool(kv.get("exceeds_source"))
                if exceeds and dayo is False:
                    errs.append(f"{mid}: kal_vachomer derived_ruling exceeds minor_ruling (exceeds_source=true), "
                                "so dayo_applies cannot be false")
                if exceeds and dayo is True and inf.get("valid_by_its_own_rules") == "yes":
                    errs.append(f"{mid}: kal_vachomer violates the dayo limit (exceeds_source=true and dayo_applies=true); "
                                "valid_by_its_own_rules must be 'no' or 'contested', not 'yes'")
                if kv.get("dayo_objection_raised") and dayo is True and inf.get("valid_by_its_own_rules") == "yes":
                    errs.append(f"{mid}: a dayo objection is raised and dayo_applies=true; "
                                "valid_by_its_own_rules cannot be 'yes'")
        else:
            if dayo is not None:
                errs.append(f"{mid}: dayo_applies is only for kal_vachomer, must be null for {kind}")
            if kv is not None:
                errs.append(f"{mid}: kal_vachomer form is only for kal_vachomer, must be null for {kind}")

        if kind == "gezeirah_shavah":
            sw = (inf.get("shared_word") or "").strip()
            if not sw:
                errs.append(f"{mid}: gezeirah_shavah requires shared_word copied from the passage")
            elif not contains(corpus, norm_he(sw)):
                errs.append(f"{mid}: gezeirah_shavah shared_word {sw!r} not found in the passage text")
        elif inf.get("shared_word"):
            errs.append(f"{mid}: shared_word is only for gezeirah_shavah, must be null for {kind}")

        if kind == "binyan_av":
            if not (inf.get("common_feature") or "").strip():
                errs.append(f"{mid}: binyan_av requires common_feature (the shared characteristic)")
        elif inf.get("common_feature"):
            errs.append(f"{mid}: common_feature is only for binyan_av, must be null for {kind}")

        if kind == "ukimta":
            if not (inf.get("distinction") or "").strip():
                errs.append(f"{mid}: ukimta requires distinction (the case, scope or time restriction)")
        elif inf.get("distinction"):
            errs.append(f"{mid}: distinction is only for ukimta, must be null for {kind}")

        if kind == "contradiction_between_sources" and mid in pos and pos[mid] > 0:
            if not (inf.get("premise_move_ids") or []):
                errs.append(f"{mid}: contradiction_between_sources must cite at least one earlier move in premise_move_ids")
    return errs
