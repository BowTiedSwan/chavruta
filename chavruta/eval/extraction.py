"""Extraction eval against a hand-annotated gold set (eval/gold/*.json).

    python -m chavruta.eval.extraction                                      # score content/sugyot vs eval/gold
    python -m chavruta.eval.extraction --traces content/runs/gold-v05 --label gpt6-v05
    python -m chavruta.eval.extraction --agreement eval/gold eval/gold_b    # inter-annotator agreement
    python -m chavruta.eval.extraction --check-gold                         # validate gold files against DB

Every eval run is logged to runs/ (chavruta.runs) with dataset version, git commit, gold-file
checksums, and per-sugya breakdowns. Compare two runs with:

    python -m chavruta.runs compare <run_a> <run_b>

Metrics reported (micro-averaged across all matched gold sugyot):
  - quote_pass        share of predicted moves passing deterministic quote verification
  - segment_coverage  mean share of passage segments covered by >= 1 verified move
  - middot_pass       share of predicted inferences passing symbolic middot checks (verify_inferences)
  - move_kind_f1      multiset P/R/F1 on (segment_ref, kind)
  - speaker_f1        multiset P/R/F1 on (segment_ref, canonical speaker slug)
  - dispute_f1        holder-overlap P/R/F1 on multi-holder disputes (Jaccard >= 0.5)
  - dispute_status    share of matched disputes whose status matches gold
  - inference_f1      multiset P/R/F1 on (segment_ref, inference kind)
  - formal_middot_r   recall on formal rabbinic middot (kal_vachomer, gezeirah_shavah, binyan_av,
                      hekesh, semukhim, ukimta, contradiction_between_sources)
  - concept_recall    share of gold halakhic concepts extracted as concept terms
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from chavruta import config, runs
from chavruta.agent.verify import verify_inferences, verify_moves
from chavruta.claims import STAMS, load_term_map, slug, speakers
from chavruta.terms import resolve as resolve_term
from chavruta.terms import translit_key

DEFAULT_GOLD = config.REPO / "eval" / "gold"
DEFAULT_TRACES = config.REPO / "content" / "sugyot"

FORMAL_MIDDOT = {
    "kal_vachomer", "gezeirah_shavah", "binyan_av", "hekesh", "semukhim",
    "ukimta", "contradiction_between_sources",
}


def _prf(tp: int, pred_n: int, gold_n: int) -> dict[str, float | int]:
    p = tp / pred_n if pred_n else (1.0 if gold_n == 0 else 0.0)
    r = tp / gold_n if gold_n else (1.0 if pred_n == 0 else 0.0)
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"tp": tp, "pred": pred_n, "gold": gold_n,
            "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def _multiset_tp(pred: list, gold: list) -> int:
    cp, cg = Counter(pred), Counter(gold)
    return sum(min(cp[k], cg[k]) for k in cp if k in cg)


def _norm_speakers(name: str | None, era: str | None = None) -> list[str]:
    sps, _ = speakers(name, era)
    # Collapse stam vs stam-tannaitic when comparing speakers unless exact distinction is needed:
    # keeping canonical slugs directly from claims.speakers() stays consistent with kg.claims.
    return [f"authority:{sl}" for sl, _ in sps]


def _dispute_holders(positions: list[dict]) -> set[str]:
    holders: set[str] = set()
    for p in positions:
        if isinstance(p, str):
            holders.update(_norm_speakers(p, None))
        else:
            holders.update(_norm_speakers(p.get("holder"), p.get("holder_era")))
    return holders


def _match_disputes(pred: list[tuple[set[str], str]], gold: list[tuple[set[str], str]]) -> tuple[int, int]:
    """Greedy bipartite match of disputes by holder-set Jaccard >= 0.5.
    Returns (matched_count, status_exact_matches)."""
    pairs: list[tuple[float, int, int, int]] = []
    for i, (ph, ps) in enumerate(pred):
        for j, (gh, gs) in enumerate(gold):
            union = ph | gh
            if not union:
                continue
            jacc = len(ph & gh) / len(union)
            # Also accept when both share >=2 holders (e.g. 3-way dispute split into 2-way in one reading)
            if jacc >= 0.5 or len(ph & gh) >= 2:
                pairs.append((jacc, int(ps == gs), i, j))
    pairs.sort(key=lambda x: (-x[0], -x[1], x[2], x[3]))
    used_p, used_g = set(), set()
    matched = status_ok = 0
    for _, same_status, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matched += 1
        status_ok += same_status
    return matched, status_ok


def _concept_keys(term_name: str, term_map: dict | None = None) -> set[str]:
    keys = set()
    k = translit_key(term_name)
    if k:
        keys.add(k)
    s = slug(term_name)
    if s:
        keys.add(s)
        if term_map:
            c = resolve_term(term_map, s)
            keys.add(c)
            ck = translit_key(term_map.get("labels", {}).get(c, c))
            if ck:
                keys.add(ck)
    return keys


def _gold_to_trace_like(g: dict) -> dict:
    """Convert a gold file into the minimal trace shape so two gold folders can be scored for IAA."""
    moves = []
    for idx, m in enumerate(g.get("expected_moves", []), 1):
        moves.append({
            "id": f"M{idx}", "segment_ref": m["segment_ref"], "kind": m["kind"],
            "speaker": m.get("speaker", "stam"), "speaker_era": m.get("speaker_era", "unknown"),
            "verified": True,
        })
    by_seg: dict[str, str] = {}
    for m in moves:
        by_seg.setdefault(m["segment_ref"], m["id"])
    disputes = []
    for idx, d in enumerate(g.get("expected_disputes", []), 1):
        disputes.append({
            "id": f"D{idx}", "status": d["status"],
            "positions": [{"holder": h, "holder_era": "unknown", "move_ids": ["M1"]} for h in d["holders"]],
        })
    inferences = []
    for inf in g.get("expected_inferences", []):
        mid = by_seg.get(inf["segment_ref"])
        if mid:
            inferences.append({"move_id": mid, "kind": inf["kind"]})
    terms = [{"term": c, "kind": "concept", "aramaic": "", "meaning_here": "", "move_ids": []}
             for c in g.get("expected_concepts", [])]
    return {
        "ref": g["ref"], "lens": g.get("lens", "gemara"), "segments": g.get("segments", []),
        "moves": moves, "disputes": disputes, "inferences": inferences, "terms": terms,
        "stages": {}, "stats": {},
    }


def score_one(trace: dict, gold: dict, segments: dict[str, dict] | None = None,
              term_map: dict | None = None) -> dict:
    """Score one predicted trace against one gold annotation."""
    moves = [m for m in trace.get("moves", []) if not m.get("rejected")]
    # Grounding & symbolic middot checks
    if segments is not None:
        seg_sub = {r: segments[r] for r in [*trace.get("segments", []), *trace.get("lens_segments", [])] if r in segments}
        rep = verify_moves(moves, seg_sub)
        verified_moves = [m for m in moves if m["id"] not in rep["problems"]]
        quote_ok = len(verified_moves)
        inf_errs = verify_inferences(trace.get("inferences", []), verified_moves, seg_sub)
    else:
        verified_moves = [m for m in moves if m.get("verified", True)]
        quote_ok = len(verified_moves)
        inf_errs = verify_inferences(trace.get("inferences", []), verified_moves, {})

    gold_segs = gold.get("segments") or trace.get("segments") or []
    covered_segs = {m["segment_ref"] for m in verified_moves if m["segment_ref"] in set(gold_segs)}
    seg_cov = len(covered_segs) / len(gold_segs) if gold_segs else 1.0

    # 1. Move (segment_ref, kind) multiset
    pred_mk = [(m["segment_ref"], m["kind"]) for m in verified_moves]
    gold_mk = [(m["segment_ref"], m["kind"]) for m in gold.get("expected_moves", [])]
    mk_tp = _multiset_tp(pred_mk, gold_mk)

    # 2. Speaker (segment_ref, canonical authority) multiset
    def spk_pairs(items: list[dict]) -> list[tuple[str, str]]:
        out = []
        for m in items:
            sps = _norm_speakers(m.get("speaker"), m.get("speaker_era"))
            # collapse stam / stam-tannaitic into one anonymous bucket so era labeling differences don't double-penalize
            for sp in sps or ["authority:stam"]:
                out.append((m["segment_ref"], "authority:stam" if sp in STAMS else sp))
        return out

    pred_sp = spk_pairs(verified_moves)
    gold_sp = spk_pairs(gold.get("expected_moves", []))
    sp_tp = _multiset_tp(pred_sp, gold_sp)

    # 3. Disputes (multi-holder only, matching claims.py's rule)
    pred_disp = []
    for d in trace.get("disputes", []):
        hs = _dispute_holders(d.get("positions", []))
        if len(hs) >= 2:
            pred_disp.append((hs, d.get("status", "")))
    gold_disp = [(_dispute_holders(d.get("holders", [])), d.get("status", ""))
                 for d in gold.get("expected_disputes", [])]
    disp_tp, disp_status_ok = _match_disputes(pred_disp, gold_disp)

    # 4. Inferences (segment_ref, kind) multiset + formal middot recall
    seg_of_move = {m["id"]: m["segment_ref"] for m in verified_moves}
    pred_inf = [(seg_of_move[i["move_id"]], i["kind"])
                for i in trace.get("inferences", []) if i.get("move_id") in seg_of_move]
    gold_inf = [(i["segment_ref"], i["kind"]) for i in gold.get("expected_inferences", [])]
    inf_tp = _multiset_tp(pred_inf, gold_inf)

    pred_formal = [x for x in pred_inf if x[1] in FORMAL_MIDDOT]
    gold_formal = [x for x in gold_inf if x[1] in FORMAL_MIDDOT]
    formal_tp = _multiset_tp(pred_formal, gold_formal)

    # Symbolic middot pass count: count inferences that triggered zero errors in verify_inferences
    bad_inf_ids = {e.split(":", 1)[0].strip() for e in inf_errs}
    total_infs = len(trace.get("inferences", []))
    middot_ok = sum(1 for i in trace.get("inferences", []) if i.get("move_id") not in bad_inf_ids)

    # 5. Concept recall
    pred_concept_keys: set[str] = set()
    for t in trace.get("terms", []):
        if t.get("kind", "concept") != "concept":
            continue
        pred_concept_keys |= _concept_keys(t.get("term") or "", term_map)
        if t.get("aramaic"):
            pred_concept_keys.add(t["aramaic"].strip())
    gold_concepts = gold.get("expected_concepts", [])
    concept_hits = sum(1 for c in gold_concepts if _concept_keys(c, term_map) & pred_concept_keys)

    unresolved = sum(len(v.get("unresolved", [])) for v in (trace.get("stages") or {}).values())
    st = trace.get("stats") or {}

    return {
        "ref": gold["ref"],
        "lens": gold.get("lens", "gemara"),
        "model": trace.get("model"),
        "pipeline_version": trace.get("pipeline_version"),
        "grounding": {
            "moves": len(moves), "verified_moves": quote_ok,
            "quote_pass": round(quote_ok / len(moves), 3) if moves else 1.0,
            "segment_coverage": round(seg_cov, 3),
            "inferences": total_infs, "middot_ok": middot_ok,
            "middot_pass": round(middot_ok / total_infs, 3) if total_infs else 1.0,
            "middot_errors": inf_errs[:10],
            "unresolved_checks": unresolved,
        },
        "move_kind": _prf(mk_tp, len(pred_mk), len(gold_mk)),
        "speaker": _prf(sp_tp, len(pred_sp), len(gold_sp)),
        "dispute": {**_prf(disp_tp, len(pred_disp), len(gold_disp)),
                    "status_matches": disp_status_ok,
                    "status_accuracy": round(disp_status_ok / disp_tp, 3) if disp_tp else None},
        "inference": _prf(inf_tp, len(pred_inf), len(gold_inf)),
        "formal_middot": _prf(formal_tp, len(pred_formal), len(gold_formal)),
        "concepts": {"hits": concept_hits, "gold": len(gold_concepts),
                     "recall": round(concept_hits / len(gold_concepts), 3) if gold_concepts else 1.0},
        "cost": {k: st.get(k) for k in ("tokens_in", "tokens_out", "calls", "seconds") if st.get(k) is not None},
    }


def aggregate(per_sugya: list[dict]) -> dict:
    """Micro-average all metrics across a list of per-sugya score dicts."""
    n = len(per_sugya)
    if not n:
        return {"sugyot": 0}

    def sum_prf(key: str) -> dict:
        tp = sum(s[key]["tp"] for s in per_sugya)
        p = sum(s[key]["pred"] for s in per_sugya)
        g = sum(s[key]["gold"] for s in per_sugya)
        return _prf(tp, p, g)

    moves_tot = sum(s["grounding"]["moves"] for s in per_sugya)
    moves_ok = sum(s["grounding"]["verified_moves"] for s in per_sugya)
    infs_tot = sum(s["grounding"]["inferences"] for s in per_sugya)
    infs_ok = sum(s["grounding"]["middot_ok"] for s in per_sugya)
    disp = sum_prf("dispute")
    disp_st_ok = sum(s["dispute"]["status_matches"] for s in per_sugya)
    c_hits = sum(s["concepts"]["hits"] for s in per_sugya)
    c_gold = sum(s["concepts"]["gold"] for s in per_sugya)
    models = sorted({s["model"] for s in per_sugya if s.get("model")})
    versions = sorted({s["pipeline_version"] for s in per_sugya if s.get("pipeline_version")})
    tok_in = sum((s["cost"].get("tokens_in") or 0) for s in per_sugya)
    tok_out = sum((s["cost"].get("tokens_out") or 0) for s in per_sugya)
    secs = round(sum((s["cost"].get("seconds") or 0.0) for s in per_sugya), 1)

    return {
        "sugyot": n,
        "models": models,
        "pipeline_versions": versions,
        "quote_pass": round(moves_ok / moves_tot, 3) if moves_tot else 1.0,
        "segment_coverage": round(sum(s["grounding"]["segment_coverage"] for s in per_sugya) / n, 3),
        "middot_pass": round(infs_ok / infs_tot, 3) if infs_tot else 1.0,
        "unresolved_checks": sum(s["grounding"]["unresolved_checks"] for s in per_sugya),
        "move_kind": sum_prf("move_kind"),
        "speaker": sum_prf("speaker"),
        "dispute": {**disp, "status_matches": disp_st_ok,
                    "status_accuracy": round(disp_st_ok / disp["tp"], 3) if disp["tp"] else None},
        "inference": sum_prf("inference"),
        "formal_middot": sum_prf("formal_middot"),
        "concepts": {"hits": c_hits, "gold": c_gold, "recall": round(c_hits / c_gold, 3) if c_gold else 1.0},
        "cost": {"tokens_in": tok_in, "tokens_out": tok_out, "seconds": secs,
                 "avg_seconds": round(secs / n, 1) if secs else 0.0},
    }


def load_gold(gold_dir: Path) -> list[tuple[Path, dict]]:
    if not gold_dir.exists():
        raise SystemExit(f"gold directory not found: {gold_dir}")
    out = []
    for p in sorted(gold_dir.glob("*.json")):
        if p.name.startswith("_"):
            continue
        out.append((p, json.loads(p.read_text())))
    if not out:
        raise SystemExit(f"no gold JSON files in {gold_dir}")
    return out


def find_trace(traces_dir: Path, ref: str, lens: str = "gemara") -> Path | None:
    s = slug(ref)
    want = traces_dir / (f"{s}.json" if lens == "gemara" else f"{s}.{lens}.json")
    if want.exists():
        return want
    # Fallback: scan by (ref, lens) inside the directory
    for p in sorted(traces_dir.glob("*.json")):
        if p.name.startswith("_"):
            continue
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if d.get("ref") == ref and (d.get("lens") or "gemara").lower() == lens.lower():
            return p
    return None


def format_report(agg: dict, per_sugya: list[dict]) -> str:
    lines = [
        f"\nExtraction eval ({agg['sugyot']} sugyot; models={agg.get('models') or ['-']}, "
        f"pipeline={agg.get('pipeline_versions') or ['-']})",
        "| metric | precision | recall | f1 | extra |",
        "|---|---:|---:|---:|---|",
        f"| quote_pass | - | - | {agg['quote_pass']} | seg_cov={agg['segment_coverage']}, unresolved={agg['unresolved_checks']} |",
        f"| symbolic_middot | - | - | {agg['middot_pass']} | verify_inferences pass rate |",
        f"| move_kind | {agg['move_kind']['precision']} | {agg['move_kind']['recall']} | {agg['move_kind']['f1']} | tp={agg['move_kind']['tp']}/{agg['move_kind']['gold']} (pred {agg['move_kind']['pred']}) |",
        f"| speaker | {agg['speaker']['precision']} | {agg['speaker']['recall']} | {agg['speaker']['f1']} | tp={agg['speaker']['tp']}/{agg['speaker']['gold']} (pred {agg['speaker']['pred']}) |",
        f"| dispute | {agg['dispute']['precision']} | {agg['dispute']['recall']} | {agg['dispute']['f1']} | status_acc={agg['dispute']['status_accuracy']} ({agg['dispute']['status_matches']}/{agg['dispute']['tp']}) |",
        f"| inference | {agg['inference']['precision']} | {agg['inference']['recall']} | {agg['inference']['f1']} | tp={agg['inference']['tp']}/{agg['inference']['gold']} (pred {agg['inference']['pred']}) |",
        f"| formal_middot | {agg['formal_middot']['precision']} | {agg['formal_middot']['recall']} | {agg['formal_middot']['f1']} | tp={agg['formal_middot']['tp']}/{agg['formal_middot']['gold']} (pred {agg['formal_middot']['pred']}) |",
        f"| concepts | - | {agg['concepts']['recall']} | - | {agg['concepts']['hits']}/{agg['concepts']['gold']} |",
        f"\ncost: {agg['cost']['tokens_in']:,} in + {agg['cost']['tokens_out']:,} out tokens, {agg['cost']['seconds']}s ({agg['cost']['avg_seconds']}s/sugya)",
        "\nPer sugya:",
        "| ref | quote | middot | move_f1 | spk_f1 | disp_f1 (st) | inf_f1 | formal_r | conc_r |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for s in per_sugya:
        dst = "-" if s["dispute"]["status_accuracy"] is None else str(s["dispute"]["status_accuracy"])
        lines.append(
            f"| {s['ref']} | {s['grounding']['quote_pass']} | {s['grounding']['middot_pass']} | "
            f"{s['move_kind']['f1']} | {s['speaker']['f1']} | {s['dispute']['f1']} ({dst}) | "
            f"{s['inference']['f1']} | {s['formal_middot']['recall']} | {s['concepts']['recall']} |"
        )
    return "\n".join(lines)


def _load_segments_from_db(conn, refs: list[str]) -> dict[str, dict]:
    if not refs:
        return {}
    rows = conn.execute("select ref, he, en, en_literal from kg.segments where ref = any(%s)", [refs]).fetchall()
    return {r[0]: {"he": r[1], "en": r[2], "en_literal": r[3]} for r in rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="gold-set directory (default eval/gold)")
    ap.add_argument("--traces", type=Path, default=DEFAULT_TRACES, help="predicted traces directory (default content/sugyot)")
    ap.add_argument("--agreement", nargs=2, type=Path, metavar=("GOLD_A", "GOLD_B"),
                    help="compute inter-annotator agreement between two gold folders")
    ap.add_argument("--check-gold", action="store_true", help="validate every gold file against kg.segments")
    ap.add_argument("--label", help="run label for runs/")
    ap.add_argument("--runs-dir", type=Path, help="override runs/ directory")
    ap.add_argument("--no-db", action="store_true", help="skip Postgres quote re-verification (use trace verified flags)")
    ap.add_argument("--database-url")
    a = ap.parse_args(argv)

    if a.agreement:
        dir_a, dir_b = a.agreement
        ga = {g["ref"]: g for _, g in load_gold(dir_a)}
        gb = {g["ref"]: g for _, g in load_gold(dir_b)}
        shared = sorted(set(ga) & set(gb))
        if not shared:
            raise SystemExit(f"no overlapping refs between {dir_a} and {dir_b}")
        tmap = load_term_map(DEFAULT_TRACES)
        per = [score_one(_gold_to_trace_like(ga[r]), gb[r], None, tmap) for r in shared]
        agg = aggregate(per)
        print(f"Inter-annotator agreement ({dir_a} vs {dir_b}, {len(shared)} sugyot):")
        print(format_report(agg, per))
        return 0

    gold_entries = load_gold(a.gold)
    conn = None
    segments: dict[str, dict] | None = None
    if not a.no_db:
        try:
            import psycopg
            conn = psycopg.connect(config.database_url(a.database_url))
        except Exception as e:
            if a.check_gold:
                raise SystemExit(f"DB required for --check-gold: {e}") from e
            print(f"(DB unavailable, skipping live quote re-check: {e})", file=sys.stderr)

    try:
        if a.check_gold:
            all_refs = sorted({r for _, g in gold_entries for r in g.get("segments", [])})
            segs = _load_segments_from_db(conn, all_refs)
            errs = []
            for p, g in gold_entries:
                missing = [r for r in g.get("segments", []) if r not in segs]
                if missing:
                    errs.append(f"{p.name}: unknown segments {missing}")
                seg_set = set(g.get("segments", []))
                for m in g.get("expected_moves", []):
                    if m["segment_ref"] not in seg_set:
                        errs.append(f"{p.name}: expected_move ref {m['segment_ref']} not in segments")
                for inf in g.get("expected_inferences", []):
                    if inf["segment_ref"] not in seg_set:
                        errs.append(f"{p.name}: expected_inference ref {inf['segment_ref']} not in segments")
            if errs:
                print("\n".join(errs), file=sys.stderr)
                return 1
            print(f"ok: {len(gold_entries)} gold files valid against kg.segments ({len(all_refs)} segments)")
            return 0

        pairs: list[tuple[Path, dict, Path, dict]] = []
        missing_traces = []
        for gp, g in gold_entries:
            tp = find_trace(a.traces, g["ref"], g.get("lens", "gemara"))
            if tp is None:
                missing_traces.append(g["ref"])
                continue
            pairs.append((gp, g, tp, json.loads(tp.read_text())))
        if not pairs:
            raise SystemExit(f"no traces in {a.traces} match any gold ref in {a.gold}")
        if missing_traces:
            print(f"note: {len(missing_traces)} gold sugya(ot) missing in {a.traces}: {missing_traces}", file=sys.stderr)

        if conn is not None:
            all_refs = sorted({r for _, g, _, t in pairs
                               for r in [*g.get("segments", []), *t.get("segments", []), *t.get("lens_segments", [])]})
            segments = _load_segments_from_db(conn, all_refs)

        tmap = load_term_map(DEFAULT_TRACES)
        per_sugya = [score_one(t, g, segments, tmap) for _, g, _, t in pairs]
        agg = aggregate(per_sugya)
        print(format_report(agg, per_sugya))

        results = {"aggregate": agg, "per_sugya": per_sugya, "missing": missing_traces}
        summary = {
            "sugyot": agg["sugyot"],
            "quote_pass": agg["quote_pass"],
            "middot_pass": agg["middot_pass"],
            "move_kind_f1": agg["move_kind"]["f1"],
            "speaker_f1": agg["speaker"]["f1"],
            "dispute_f1": agg["dispute"]["f1"],
            "dispute_status": agg["dispute"]["status_accuracy"],
            "inference_f1": agg["inference"]["f1"],
            "formal_middot_r": agg["formal_middot"]["recall"],
            "concept_recall": agg["concepts"]["recall"],
        }
        path = runs.save(conn, "extraction", results, label=a.label,
                         params={"gold": str(a.gold), "traces": str(a.traces)},
                         files=[gp for gp, _, _, _ in pairs], summary=summary,
                         runs_dir=a.runs_dir)
        print(f"\nrun log: {path.relative_to(config.REPO) if path.is_relative_to(config.REPO) else path}")
    finally:
        if conn is not None:
            conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
