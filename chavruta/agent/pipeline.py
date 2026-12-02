"""The chavruta pipeline (Python port of galt-agent-pi src/pipeline.ts).

    passage ──▶ sugya-mapper ──▶ verify (code) ──▶ dispute-mapper ┐
                    ▲ one corrective retry │        inference-auditor┤──▶ codification (code) ──▶ synthesis
                    └──────────────────────┘                          ┘

The orchestrator is code, not a model. Every model stage returns a typed object through a
forced tool call; schema failures and failed checks get one corrective retry with the exact
errors, then the run continues with the failures recorded (moves that still fail are kept but
marked unverified, and the loader skips them).
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Callable

from pydantic import BaseModel, ValidationError

from chavruta.agent.contracts import DisputeMap, InferenceAudit, Synthesis, SugyaMap
from chavruta.agent.llm import LLM, Usage
from chavruta.agent.prompts import prompts_sha, system_prompt
from chavruta.agent.verify import verify_inferences, verify_moves, verify_names, verify_references, verify_terms

PIPELINE_VERSION = "0.5.0"


class StageError(RuntimeError):
    pass


def run_stage(llm: LLM, stage: str, schema: type[BaseModel], payload: dict,
              check: Callable[[BaseModel], list[str]] | None = None,
              lens: str = "gemara") -> tuple[BaseModel, Usage, list[str], int]:
    """Call, validate, check; on failure retry once with the errors. Returns
    (result, usage, remaining problems, attempts)."""
    usage = Usage()
    correction = ""
    last: list[str] = []
    result: BaseModel | None = None
    for attempt in (1, 2):
        user = "\n\n".join(x for x in [
            "Analyze the following JSON input.",
            correction,
            json.dumps(payload, ensure_ascii=False),
        ] if x)
        reply = llm.submit(system_prompt(stage, lens=lens), user, schema.model_json_schema(),
                           f"Submit the complete structured result for the {stage} stage")
        usage = usage.add(reply.usage)
        if reply.arguments is None:
            if reply.finish in ("length", "max_tokens"):
                last = ["the output was cut off at the token limit: keep every summary and explanation to one "
                        "short sentence and leave quote_en empty where it adds nothing"]
            else:
                last = [f"no submit_analysis tool call (finish_reason={reply.finish})"]
        else:
            try:
                result = schema.model_validate(reply.arguments)
                last = check(result) if check else []
            except ValidationError as e:
                last = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()[:25]]
                result = None
        if result is not None and not last:
            return result, usage, [], attempt
        correction = ("The previous attempt failed these checks. Fix every item and call submit_analysis "
                      "once with the complete corrected result:\n- " + "\n- ".join(last[:40]))
    if result is None:
        raise StageError(f"{stage} failed after two attempts: {'; '.join(last[:5])}")
    return result, usage, last, 2


def passage_payload(segments: list[dict]) -> list[dict]:
    return [{"ref": s["ref"], "aramaic": s.get("he") or "", "en_literal": s.get("en_literal") or "",
             "en_full": s.get("en") or ""} for s in segments]


def commentary_payload(segments: list[dict]) -> list[dict]:
    return [{"ref": s["ref"], "base_ref": s.get("base_ref") or "", "work": s.get("work") or "",
             "aramaic": s.get("he") or "", "en": s.get("en") or ""} for s in segments]


def analyze(llm: LLM, ref: str, segments: list[dict], codification: list[dict], log=print,
            lens: str = "gemara", lens_segments: list[dict] | None = None) -> dict:
    """segments: ordered dicts with ref, he, en, en_literal. codification: ein mishpat rows
    {segment_ref, target_ref, target_work[, en, he]}. lens: 'gemara' or a commentator reading
    ('rashi', 'tosafot', 'rambam'…); lens_segments: commentary segments attached to this passage.
    Returns the trace written to content/sugyot."""
    t0 = time.time()
    lens = (lens or "gemara").strip().lower()
    lens_segs = list(lens_segments or [])
    by_ref = {s["ref"]: s for s in segments}
    for s in lens_segs:
        by_ref.setdefault(s["ref"], s)
    passage = passage_payload(segments)
    commentary = commentary_payload(lens_segs)
    stages: dict[str, dict] = {}

    # 1-2. map + verify (verification failures drive the corrective retry)
    log(f"  sugya-mapper ({len(segments)} segments"
        + (f", lens={lens}, {len(lens_segs)} commentary" if lens != "gemara" else "") + ")…")

    def check_map(m: SugyaMap) -> list[str]:
        moves = [mv.model_dump() for mv in m.moves]
        rep = verify_moves(moves, by_ref)
        errs = [f"{mid}: {e}" for mid, es in rep["problems"].items() for e in es]
        ids = {mv.id for mv in m.moves}
        errs += verify_references(ids, [t.model_dump() for t in m.threads], ("move_ids",))
        errs += verify_names(moves, "speaker", "move")
        return errs

    map_input = {"ref": ref, "segments": passage}
    if lens != "gemara":
        map_input["lens"] = lens
        map_input["commentary"] = commentary
    smap, u, remaining, attempts = run_stage(llm, "sugya-mapper", SugyaMap, map_input, check_map, lens=lens)
    moves = [mv.model_dump() for mv in smap.moves]
    report = verify_moves(moves, by_ref)
    for mv in moves:
        mv["verified"] = mv["id"] not in report["problems"]
    stages["sugya-mapper"] = {"usage": u.__dict__, "attempts": attempts, "unresolved": remaining}
    verified_moves = [m for m in moves if m["verified"]]
    ids = {m["id"] for m in verified_moves}  # later stages may cite only moves that passed verification
    covered = {m["segment_ref"] for m in verified_moves}
    uncovered = [s["ref"] for s in segments if s["ref"] not in covered]

    # 3-4. disputes and inferences, concurrently, over the verified moves
    upstream = {"ref": ref, "segments": passage, "moves": verified_moves,
                "threads": [t.model_dump() for t in smap.threads]}
    if lens != "gemara":
        upstream["lens"] = lens
        upstream["commentary"] = commentary

    def check_disputes(d: DisputeMap) -> list[str]:
        errs = verify_references(ids, [x.model_dump() for x in d.disputes], ("resolution_move_ids",))
        for x in d.disputes:
            errs += verify_references(ids, [p.model_dump() | {"id": x.id} for p in x.positions], ("move_ids",))
            errs += verify_names([p.model_dump() | {"id": x.id} for p in x.positions], "holder", "position")
        errs += verify_references(ids, [t.model_dump() for t in d.terms], ("move_ids",))
        errs += verify_terms([t.model_dump() for t in d.terms], by_ref)
        from chavruta.claims import speakers
        for x in d.disputes:
            holders = {sl for p in x.positions for sl, _ in speakers(p.holder, p.holder_era)[0]}
            if len(holders) < 2:
                errs.append(f"{x.id}: every position has the same holder; conflicting statements of one sage or "
                            "two readings weighed by the Gemara are not a dispute: drop it")
        errs += [f"term {t.term!r}: a concept is named in a few words, not a phrase; make it a formula or leave it out"
                 for t in d.terms if t.kind == "concept" and len(t.term.split()) > 5]
        return errs

    def check_inferences(a: InferenceAudit) -> list[str]:
        infs = [i.model_dump() for i in a.inferences]
        errs = verify_references(ids, infs, ("move_id", "premise_move_ids"))
        errs += verify_inferences(infs, verified_moves, by_ref)
        return errs

    log("  dispute-mapper + inference-auditor…")
    with ThreadPoolExecutor(2) as pool:
        fd = pool.submit(run_stage, llm, "dispute-mapper", DisputeMap, upstream, check_disputes, lens)
        fi = pool.submit(run_stage, llm, "inference-auditor", InferenceAudit, upstream, check_inferences, lens)
        dmap, ud, rd, ad = fd.result()
        audit, ui, ri, ai = fi.result()
    stages["dispute-mapper"] = {"usage": ud.__dict__, "attempts": ad, "unresolved": rd}
    stages["inference-auditor"] = {"usage": ui.__dict__, "attempts": ai, "unresolved": ri}

    # 5. codification: Sefaria's ein mishpat links, attached to the moves in those segments (code)
    move_by_seg: dict[str, list[str]] = {}
    for m in verified_moves:
        move_by_seg.setdefault(m["segment_ref"], []).append(m["id"])
    codes = [{**c, "move_ids": move_by_seg.get(c["segment_ref"], [])} for c in codification]

    # 6. synthesis
    log("  synthesis…")
    syn_input = {
        "ref": ref, "topic": smap.topic, "moves": verified_moves, "threads": upstream["threads"],
        "disputes": dmap.model_dump()["disputes"], "inferences": audit.model_dump()["inferences"],
        "codification": codes,
    }
    if lens != "gemara":
        syn_input["lens"] = lens
    syn, us, rs, asyn = run_stage(llm, "synthesis", Synthesis, syn_input, lens=lens)
    stages["synthesis"] = {"usage": us.__dict__, "attempts": asyn, "unresolved": rs}

    total = Usage()
    for st in stages.values():
        total = total.add(Usage(**st["usage"]))
    trace = {
        "ref": ref,
        "lens": lens,
        "segments": [s["ref"] for s in segments],
        **({"lens_segments": [s["ref"] for s in lens_segs]} if lens_segs else {}),
        "model": llm.s.model,
        "pipeline_version": PIPELINE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "topic": smap.topic,
        "moves": moves,
        "threads": upstream["threads"],
        "disputes": dmap.model_dump()["disputes"],
        "terms": dmap.model_dump()["terms"],
        "inferences": audit.model_dump()["inferences"],
        "codification": codes,
        "synthesis": syn.model_dump(),
        "verification": {**report, "uncovered_segments": uncovered},
        "stages": stages,
        "stats": {"moves": len(moves), "verified_moves": len(verified_moves),
                  "aramaic_quote_pass": report["aramaic_quote_pass"],
                  "english_quote_pass": report["english_quote_pass"],
                  "segment_coverage": round(1 - len(uncovered) / len(segments), 3) if segments else None,
                  "disputes": len(dmap.disputes), "inferences": len(audit.inferences),
                  "tokens_in": total.input, "tokens_out": total.output, "calls": total.calls,
                  "seconds": round(time.time() - t0, 1)},
        "review": {"status": "unreviewed", "reviewer": None, "reviewed_at": None, "notes": ""},
        "run": run_info(llm),
    }
    return trace


def run_info(llm: LLM) -> dict:
    """What produced this trace: endpoint and sampling settings (no key), prompt fingerprint, code commit."""
    from chavruta.runs import git
    s = llm.s
    return {"llm": {"base_url": s.base, "model": s.model, "tool_choice": s.tool_choice, "temperature": s.temperature,
                    "max_tokens": s.max_tokens, "max_tokens_field": s.max_tokens_field},
            "pipeline_version": PIPELINE_VERSION, "prompts_sha": prompts_sha(), "git": git()}
