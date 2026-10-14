"""Retrieval eval sets derived from Sefaria's own links (no hand labelling).

    python -m chavruta.eval.ground_truth [--out eval/data] [--work Berakhot]

ein_mishpat.jsonl     query: a Gemara segment; relevant: the Mishneh Torah / Shulchan Arukh /
                      Tur / SMaG places Sefaria's ein mishpat links send it to
mesorat_hashas.jsonl  query: a Gemara segment; relevant: its parallel passages

Targets are segment refs or, where Sefaria links a whole siman/mitzvah (Tur, SMaG),
section refs. Score a retrieved segment as a hit when its ref equals a segment target
or its section equals a section target.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import psycopg

from chavruta import config

SQL = """
select e.subject_id, e.object_id, o.type as object_type, o.work as object_work
from kg.edges e
join kg.nodes s on s.id = e.subject_id
join kg.nodes o on o.id = e.object_id
where e.origin = 'sefaria' and e.predicate = %s and s.type = 'segment' and s.work = %s
"""


def build_set(conn, predicate: str, work: str) -> list[dict]:
    rel: dict[str, list[dict]] = defaultdict(list)
    for subj, obj, otype, owork in conn.execute(SQL, [predicate, work]).fetchall():
        rel[subj].append({"id": obj.removeprefix("ref:"), "level": otype, "work": owork})
    refs = [s.removeprefix("ref:") for s in rel]
    texts = {r[0]: r[1:] for r in conn.execute(
        "select ref, en, en_literal, he_plain from kg.segments where ref = any(%s)", [refs]).fetchall()}
    out = []
    for subj, targets in sorted(rel.items()):
        ref = subj.removeprefix("ref:")
        en, en_literal, he_plain = texts.get(ref, (None, None, None))
        out.append({"query_ref": ref, "en": en, "en_literal": en_literal, "he_plain": he_plain,
                    "relevant": sorted(targets, key=lambda t: t["id"])})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--database-url")
    ap.add_argument("--work", default="Berakhot")
    ap.add_argument("--out", default=str(config.REPO / "eval" / "data"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with psycopg.connect(config.database_url(a.database_url)) as conn:
        for name, predicate in (("ein_mishpat", "ein_mishpat"), ("mesorat_hashas", "mesorat_hashas")):
            rows = build_set(conn, predicate, a.work)
            path = out / f"{name}.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            n_targets = sum(len(r["relevant"]) for r in rows)
            by_work = Counter(t["work"] for r in rows for t in r["relevant"])
            levels = Counter(t["level"] for r in rows for t in r["relevant"])
            print(f"{name}: {len(rows)} queries, {n_targets} targets "
                  f"({n_targets / max(len(rows), 1):.1f}/query), levels {dict(levels)}")
            print(f"  top target works: {by_work.most_common(6)}")
            print(f"  -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
