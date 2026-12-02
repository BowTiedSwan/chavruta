"""Run the chavruta pipeline over Talmud passages and write reviewable traces.

  python -m chavruta.agent --check                        # does the endpoint return tool calls?
  python -m chavruta.agent "Berakhot 2a-13a" --jobs 3     # split into sugyot, one trace per sugya
  python -m chavruta.agent "Berakhot 2a-13a" --split-only # split and save the plan, check it, stop
  python -m chavruta.agent "Berakhot 2a-9b" --dry-run     # saved sugyot and sizes, no model calls
  python -m chavruta.agent "Berakhot 2a" --by-amud        # one trace per amud instead
  python -m chavruta.agent "Berakhot 2a:1-8" --whole      # exactly this range as one passage

By default a ref is divided into sugyot first (chavruta.agent.split): the passages are the sugyot
that start inside the ref, and the split is saved in content/plans/ so reruns match.
Writes content/sugyot/<slug>.json per passage with review.status "unreviewed". Existing files are
skipped unless --force; reviewed files are never overwritten. The model endpoint comes from
LLM_BASE_URL / LLM_MODEL / LLM_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from chavruta import config

DEFAULT_OUT = config.REPO / "content" / "sugyot"


def slug(ref: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", ref.lower()).strip("-")


def seg_no(ref: str) -> str:
    return ref.rsplit(":", 1)[-1]


def passages(conn, ref: str, whole: bool = False) -> list[tuple[str, list[dict]]]:
    """A ref -> [(label, segments)]. Sections and segment ranges inside one section are one
    passage; a ref that spans sections is split into one passage per section unless `whole`."""
    from chavruta.server.queries import resolve
    res = resolve(conn, ref, max_segments=100_000)
    if "error" in res:
        raise SystemExit(f"{ref}: {res['error']}")
    segs = [dict(s) for s in res["segments"]]
    sections = list(dict.fromkeys(s["section"] for s in segs))
    if whole or len(sections) == 1:
        return [(ref, segs)]
    sizes = {r["section"]: r["n"] for r in conn.execute(
        "select section, count(*) as n from kg.segments where section = any(%s) group by section", [sections]).fetchall()}
    out = []
    for sec in sections:
        part = [s for s in segs if s["section"] == sec]
        label = sec if len(part) == sizes.get(sec) else (
            f"{sec}:{seg_no(part[0]['ref'])}" + (f"-{seg_no(part[-1]['ref'])}" if len(part) > 1 else ""))
        out.append((label, part))
    return out


def codification(conn, refs: list[str]) -> list[dict]:
    rows = conn.execute("""select e.subject_id, e.object_id, n.work from kg.edges e
                           join kg.nodes n on n.id = e.object_id
                           where e.predicate = 'ein_mishpat' and e.subject_id = any(%s)
                           order by e.subject_id, n.work, e.object_id""", [[f"ref:{r}" for r in refs]]).fetchall()
    return [{"segment_ref": r["subject_id"].removeprefix("ref:"), "target_ref": r["object_id"].removeprefix("ref:"),
             "target_work": r["work"]} for r in rows]


def is_reviewed(path: Path) -> bool:
    """Reviewed traces are never overwritten: their claim ids are append-only in the graph."""
    try:
        return json.loads(path.read_text()).get("review", {}).get("status") in ("reviewed", "approved")
    except (OSError, ValueError, AttributeError):
        return False


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def check(llm) -> int:
    schema = {"type": "object", "additionalProperties": False, "required": ["ok", "model"],
              "properties": {"ok": {"type": "boolean"}, "model": {"type": "string"}}}
    print(f"endpoint {llm.s.base}  model {llm.s.model}  key {'set' if llm.s.key else 'NOT SET'}")
    reply = llm.submit("Return the result only by calling the submit_analysis tool.",
                       "Call submit_analysis with ok=true and model set to the name of your model.",
                       schema, "Connectivity check")
    print(f"finish_reason {reply.finish}  via {reply.via}  arguments {reply.arguments}  "
          f"tokens {reply.usage.input}/{reply.usage.output}  {reply.usage.seconds}s")
    print(f"tool_choice {llm.s.tool_choice}  temperature {llm.s.temperature}  {llm.s.max_tokens_field} {llm.s.max_tokens}")
    if reply.via == "tool_call":
        print("ok: tool calls work" + ("" if llm.s.tool_choice == "forced" else
              " (forced tool_choice was rejected; using auto, the prompt asks for the tool)"))
        return 0
    if reply.via == "text":
        print("works, but the backend ignored tool_choice and answered in text; the pipeline falls back to "
              "parsing JSON from the text, which is less reliable")
        return 0
    print("no structured result came back; text was:", (reply.text or "")[:500])
    return 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m chavruta.agent", description=__doc__.split("\n")[0])
    ap.add_argument("refs", nargs="*", help="Talmud refs: 'Berakhot 2a', 'Berakhot 2a-13a', 'Berakhot 2a:3-9'")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--force", action="store_true", help="re-run passages that already have output")
    ap.add_argument("--whole", action="store_true", help="the ref exactly, as one passage")
    ap.add_argument("--by-amud", action="store_true", help="one passage per amud/section instead of per sugya")
    ap.add_argument("--plans", type=Path, help="where sugya splits are saved (default content/plans)")
    ap.add_argument("--jobs", type=int, default=1, help="passages to run concurrently (default 1)")
    ap.add_argument("--max-segments", type=int, default=80, help="skip passages longer than this (default 80)")
    ap.add_argument("--dry-run", action="store_true", help="list passages and sizes; no model calls")
    ap.add_argument("--split-only", action="store_true", help="split into sugyot and save the plan, then stop")
    ap.add_argument("--check", action="store_true", help="one tiny forced-tool call to test the endpoint")
    ap.add_argument("--database-url")
    a = ap.parse_args(argv)

    from chavruta.agent.llm import LLM
    if a.check:
        return check(LLM())
    if not a.refs:
        ap.error("give at least one ref, or --check")

    import psycopg
    from psycopg.rows import dict_row

    from chavruta.agent.split import sugya_passages
    shared: dict = {}

    def get_llm():
        if "llm" not in shared:
            shared["llm"] = LLM()
        return shared["llm"]

    work: list[tuple[str, list[dict], list[dict], Path]] = []
    with psycopg.connect(config.database_url(a.database_url), row_factory=dict_row, autocommit=True) as conn:
        for ref in a.refs:
            units = (passages(conn, ref, a.whole) if a.whole or a.by_amud else
                     sugya_passages(conn, get_llm, ref, dry_run=a.dry_run, **({"plan_dir": a.plans} if a.plans else {})))
            for label, segs in units:
                path = a.out / f"{slug(label)}.json"
                chars = sum(len(s.get("he") or "") + len(s.get("en") or "") for s in segs)
                status = ("reviewed, kept" if is_reviewed(path) else
                          "exists" if path.exists() and not a.force else
                          f"too long (> {a.max_segments} segments)" if len(segs) > a.max_segments else "run")
                print(f"{label:28} {len(segs):4} segments {chars:7} chars  {status}")
                if status == "run":
                    work.append((label, segs, codification(conn, [s["ref"] for s in segs]), path))
    if a.dry_run or a.split_only or not work:
        print(f"{len(work)} passage(s) to run" + (" (dry run)" if a.dry_run else " (split only)" if a.split_only else ""))
        return 0

    from chavruta.agent.pipeline import analyze
    llm = get_llm()
    print(f"model {llm.s.model} at {llm.s.base}; {len(work)} passage(s), {a.jobs} at a time")
    lock = threading.Lock()

    def log_for(label):
        def log(msg):
            with lock:
                print(f"[{label}] {msg.strip()}", flush=True)
        return log

    def one(label, segs, codes, path):
        trace = analyze(llm, label, segs, codes, log_for(label))
        write_json(path, trace)
        return trace

    results, failed = [], []
    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        futs = {pool.submit(one, *w): w for w in work}
        for f in as_completed(futs):
            label, _, _, path = futs[f]
            try:
                t = f.result()
            except Exception as e:  # keep going; report at the end
                failed.append((label, f"{type(e).__name__}: {e}"))
                log_for(label)(f"FAILED {type(e).__name__}: {e}")
                continue
            st = t["stats"]
            results.append((label, st))
            unresolved = sum(len(v["unresolved"]) for v in t["stages"].values())
            log_for(label)(f"wrote {path.relative_to(config.REPO) if path.is_relative_to(config.REPO) else path}: "
                           f"{st['verified_moves']}/{st['moves']} moves verified, "
                           f"{st['disputes']} disputes, {st['inferences']} inferences, "
                           f"coverage {st['segment_coverage']}, {unresolved} unresolved check(s), "
                           f"{st['tokens_in']}+{st['tokens_out']} tokens, {st['seconds']}s")

    if results:
        tin = sum(s["tokens_in"] for _, s in results)
        tout = sum(s["tokens_out"] for _, s in results)
        mv = sum(s["moves"] for _, s in results)
        ok = sum(s["verified_moves"] for _, s in results)
        print(f"\n{len(results)} passage(s): {ok}/{mv} moves verified, {tin}+{tout} tokens")
    try:
        from chavruta import runs
        from chavruta.agent.pipeline import PIPELINE_VERSION
        from chavruta.agent.prompts import prompts_sha
        summary = {"passages": len(results), "failed": len(failed),
                   "moves": sum(s["moves"] for _, s in results), "verified_moves": sum(s["verified_moves"] for _, s in results),
                   "tokens_in": sum(s["tokens_in"] for _, s in results), "tokens_out": sum(s["tokens_out"] for _, s in results)}
        with psycopg.connect(config.database_url(a.database_url)) as conn:
            path = runs.save(conn, "agent", {**summary, "pipeline_version": PIPELINE_VERSION, "prompts_sha": prompts_sha(),
                                             "passages_run": {label: st for label, st in results},
                                             "failed_passages": dict(failed)},
                             label=f"{llm.s.model}", llm=llm, params={**vars(a), "refs": a.refs}, summary=summary)
        print(f"run log: {path.relative_to(config.REPO) if path.is_relative_to(config.REPO) else path}")
    except Exception as e:  # the traces are written; a failed log must not fail the run
        print(f"(run log not written: {type(e).__name__}: {e})", file=sys.stderr)
    for label, err in failed:
        print(f"FAILED {label}: {err}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
