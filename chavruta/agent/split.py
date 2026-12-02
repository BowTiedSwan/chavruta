"""Sugya splitter: divide a run of Talmud into sugyot before mapping, so passages follow the
argument instead of the page.

A ref selects the sugyot that START inside it; the last one may run past the ref's end (up to
EXTEND segments) so it is not cut mid-argument. Splits are saved per work in
content/plans/<work>.json and reused: a rerun gives the same passages, file names and claim ids,
and only stretches that no saved sugya covers are sent to the model.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel

from chavruta import config
from chavruta.agent.contracts import SugyaSplit
from chavruta.sefaria.refs import split_ref

PLAN_DIR = config.REPO / "content" / "plans"
WINDOW = 200     # segments per splitter call
EXTEND = 40      # segments past the requested end that the last sugya may run into
MAX_LEN = 45     # longest sugya accepted without a corrective retry
SEG_COLS = ("ref, work, section, ord, en, en_literal, he, en_version, en_license, he_version, he_license")


def _slug(s: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def label_for(segs: list[dict]) -> str:
    """Sefaria-style ref for a contiguous run: 'Berakhot 2a:6-14', 'Berakhot 2a:13-2b:4'."""
    first, last = segs[0]["ref"], segs[-1]["ref"]
    if len(segs) == 1:
        return first
    if segs[0]["section"] == segs[-1]["section"]:
        return f"{first}-{last.rsplit(':', 1)[-1]}"
    return f"{first}-{split_ref(last).start}"


def splitter_payload(segs: list[dict]) -> dict:
    return {"segments": [{"ref": s["ref"], "aramaic": " ".join((s.get("he") or "").split()[:20]),
                          "english": (s.get("en") or "")[:300]} for s in segs]}


def split_stretch(llm, segs: list[dict], log=print, window: int = WINDOW, max_len: int = MAX_LEN) -> list[dict]:
    """Contiguous ordered segments -> [{start, end, title}] (indices into segs) covering all of them."""
    from chavruta.agent.pipeline import run_stage
    out: list[dict] = []
    i = 0
    while i < len(segs):
        win = segs[i: i + window]
        final = i + window >= len(segs)
        index = {s["ref"]: k for k, s in enumerate(win)}

        def check(r: BaseModel) -> list[str]:
            errs = []
            starts = [x.start_ref for x in r.sugyot]
            if starts[0] != win[0]["ref"]:
                errs.append(f"the first sugya must start at {win[0]['ref']!r}, not {starts[0]!r}")
            bad = [s for s in starts if s not in index]
            errs += [f"start_ref {s!r} is not one of the given segments" for s in bad]
            ks = [index[s] for s in starts if s in index]
            if ks != sorted(set(ks)):
                errs.append("start_refs must be in order and distinct")
            ends = ks[1:] + [len(win)]
            errs += [f"sugya starting at {win[a]['ref']} has {b - a} segments; split it at its clearest turn "
                     f"(at most {max_len})" for a, b in zip(ks, ends) if b - a > max_len and (final or b < len(win))]
            return errs

        log(f"  sugya-splitter: {win[0]['ref']} … {win[-1]['ref']} ({len(win)} segments)")
        res, _, remaining, _ = run_stage(llm, "sugya-splitter", SugyaSplit, splitter_payload(win), check)
        ks = sorted({index[x.start_ref] for x in res.sugyot if x.start_ref in index} | {0})
        titles = {index[x.start_ref]: x.title for x in res.sugyot if x.start_ref in index}
        if remaining:
            log(f"  sugya-splitter: accepted with {len(remaining)} unresolved check(s): {remaining[:2]}")
        bounds = [(a, b - 1) for a, b in zip(ks, ks[1:] + [len(win)])]
        if not final and len(bounds) > 1:
            bounds = bounds[:-1]  # the last one may be cut by the window: split it again with what follows
        for a, b in bounds:
            out.append({"start": i + a, "end": i + b, "title": titles.get(a, "")})
        i += bounds[-1][1] + 1
    return out


class Plan:
    def __init__(self, work: str, plan_dir: Path = PLAN_DIR):
        self.work = work
        self.path = plan_dir / f"{_slug(work)}.json"
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.sugyot: list[dict] = data.get("sugyot", [])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sugyot.sort(key=lambda x: x["start_ord"])
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"work": self.work, "sugyot": self.sugyot}, ensure_ascii=False, indent=2) + "\n")
        tmp.replace(self.path)


def _rows(conn, work: str, lo: int, hi: int) -> list[dict]:
    return [dict(r) for r in conn.execute(f"select {SEG_COLS} from kg.segments where work = %s and ord between %s and %s "
                                          "order by ord", [work, lo, hi]).fetchall()]


def sugya_passages(conn, llm_factory, ref: str, log=print, dry_run: bool = False, plan_dir: Path = PLAN_DIR,
                   window: int = WINDOW, extend: int = EXTEND, max_len: int = MAX_LEN) -> list[tuple[str, list[dict]]]:
    """A ref -> [(label, segments)] for the sugyot that start inside it, splitting what the plan
    does not cover yet. llm_factory is called only when the model is needed."""
    from chavruta.server.queries import resolve
    res = resolve(conn, ref, max_segments=100_000)
    if "error" in res:
        raise SystemExit(f"{ref}: {res['error']}")
    work = res["work"]
    lo, hi = res["segments"][0]["ord"], res["segments"][-1]["ord"]
    plan = Plan(work, plan_dir)
    ords = {r["ref"]: r["ord"] for r in conn.execute(
        "select ref, ord from kg.segments where ref = any(%s)",
        [[x for p in plan.sugyot for x in (p["start"], p["end"])]]).fetchall()}
    for p in plan.sugyot:  # refs are the stable key; ords are refreshed from the loaded corpus
        if p["start"] not in ords or p["end"] not in ords:
            raise SystemExit(f"{plan.path}: {p['start']}–{p['end']} is not in the loaded corpus")
        p["start_ord"], p["end_ord"] = ords[p["start"]], ords[p["end"]]
    covered = {o for p in plan.sugyot for o in range(p["start_ord"], p["end_ord"] + 1)}

    o = lo
    llm = None
    changed = False
    while o <= hi:
        if o in covered:
            o += 1
            continue
        b = o
        while b + 1 <= hi and b + 1 not in covered:
            b += 1
        nxt = min([p["start_ord"] for p in plan.sugyot if p["start_ord"] > b], default=None)
        limit = min(hi + extend, nxt - 1) if nxt is not None else hi + extend
        stretch = _rows(conn, work, o, limit)
        if dry_run:
            log(f"  {stretch[0]['ref']} … {stretch[-1]['ref']}: {len(stretch)} segments not split yet (dry run)")
            o = b + 1
            continue
        llm = llm or llm_factory()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for s in split_stretch(llm, stretch, log, window, max_len):
            if stretch[s["start"]]["ord"] > b:
                break  # starts after the requested range: left for a later run
            seg = stretch[s["start"]: s["end"] + 1]
            plan.sugyot.append({"start": seg[0]["ref"], "end": seg[-1]["ref"], "label": label_for(seg),
                                "title": s["title"], "model": llm.s.model, "created_at": now,
                                "start_ord": seg[0]["ord"], "end_ord": seg[-1]["ord"]})
            covered |= set(range(seg[0]["ord"], seg[-1]["ord"] + 1))
            changed = True
        o = b + 1
    if changed:
        plan.save()

    out = []
    for p in sorted(plan.sugyot, key=lambda x: x["start_ord"]):
        if lo <= p["start_ord"] <= hi:
            segs = _rows(conn, work, p["start_ord"], p["end_ord"])
            out.append((label_for(segs), segs))
    return out
