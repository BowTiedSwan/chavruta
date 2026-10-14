"""Retrieval eval on the link-derived sets (eval/data/*.jsonl from chavruta.eval.ground_truth).

    python -m chavruta.eval.retrieval                    # both sets, all methods available
    python -m chavruta.eval.retrieval --set ein_mishpat --methods fts,vector,rrf

Task per set:
  ein_mishpat     Gemara segment -> where it is codified. Candidates: Halakhah works only.
  mesorat_hashas  Gemara segment -> parallel passages. Candidates: Talmud, Mishnah, Tosefta,
                  Midrash base texts (no commentaries), excluding the query's own amud.

Methods:
  fts     English keyword search: the query's rarest stemmed terms (document frequency
          over kg.segments) OR-ed, ranked by ts_rank_cd
  vector  exact cosine search (index disabled so filters cannot starve the result list)
          using the query segment's stored embedding
  rrf     reciprocal-rank fusion of the two (k configurable)

A retrieved segment is a hit when its ref equals a segment target or its section equals a
section target (Tur and SMaG are linked at siman/mitzvah level). Reported: hit@k (share of
queries with any hit in the top k), recall@k (share of all targets found), MRR@10, and
recall@10 per target work.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import psycopg

from chavruta import config
from chavruta.embed import settings

KS = (1, 5, 10, 20)
POOL = 50

SCOPES = {
    "ein_mishpat": ("w.categories[1] = 'Halakhah'", False),
    "mesorat_hashas": ("w.categories[1] = any(array['Talmud','Mishnah','Tosefta','Midrash']) "
                       "and cardinality(w.base_titles) = 0", True),
}

FTS_SQL = """
select s.ref, s.section
from kg.segments s join kg.works w on w.title = s.work,
     (select to_tsquery('simple', string_agg(quote_literal(x), ' | ')) as q from unnest(%(terms)s::text[]) x) q
where s.tsv_en @@ q.q and {scope} {exclude}
order by ts_rank_cd(s.tsv_en, q.q) desc, s.ref
limit %(pool)s
"""

VEC_SQL = """
select s.ref, s.section
from kg.embeddings e
join kg.segments s on s.ref = e.ref
join kg.works w on w.title = s.work
where e.model = %(model)s and e.field = %(field)s and {scope} {exclude}
order by e.embedding <=> (select embedding from kg.embeddings
                          where ref = %(qref)s and model = %(model)s and field = %(field)s)
limit %(pool)s
"""


def load_set(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_hit(ref: str, section: str, target: dict) -> bool:
    return ref == target["id"] if target["level"] == "segment" else section == target["id"]


def rrf(lists: list[list[tuple[str, str]]], k: int) -> list[tuple[str, str]]:
    score: dict[tuple[str, str], float] = defaultdict(float)
    for lst in lists:
        for rank, item in enumerate(lst, 1):
            score[item] += 1 / (k + rank)
    return sorted(score, key=lambda x: (-score[x], x[0]))[:POOL]


def metrics(results: list[tuple[dict, list[tuple[str, str]]]]) -> dict:
    n = len(results)
    out: dict = {"queries": n}
    total_targets = sum(len(q["relevant"]) for q, _ in results)
    for k in KS:
        hits = 0
        found = 0
        for q, ranked in results:
            top = ranked[:k]
            matched = [t for t in q["relevant"] if any(is_hit(r, s, t) for r, s in top)]
            hits += bool(matched)
            found += len(matched)
        out[f"hit@{k}"] = round(hits / max(n, 1), 3)
        out[f"recall@{k}"] = round(found / max(total_targets, 1), 3)
    rr = 0.0
    for q, ranked in results:
        for i, (r, s) in enumerate(ranked[:10], 1):
            if any(is_hit(r, s, t) for t in q["relevant"]):
                rr += 1 / i
                break
    out["mrr@10"] = round(rr / max(n, 1), 3)
    per: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for q, ranked in results:
        top = ranked[:10]
        for t in q["relevant"]:
            per[t["work"]][1] += 1
            per[t["work"]][0] += any(is_hit(r, s, t) for r, s in top)
    out["recall@10_by_work"] = {w: round(f / tot, 3) for w, (f, tot) in
                                sorted(per.items(), key=lambda x: -x[1][1])[:8]}
    return out


def document_frequencies(conn) -> dict[str, int]:
    return dict(conn.execute("select word, ndoc from ts_stat('select tsv_en from kg.segments')").fetchall())


def rare_terms(conn, text: str, df: dict[str, int], n: int) -> list[str]:
    lex = [r[0] for r in conn.execute("select lexeme from unnest(to_tsvector('english', %s))", [text]).fetchall()]
    lex = [x for x in lex if df.get(x, 0) >= 2]  # a term only the query itself has cannot match anything
    return sorted(lex, key=lambda x: (df[x], x))[:n]


def run(conn, name: str, queries: list[dict], methods: list[str], field: str, model: str, rrf_k: int,
        df: dict[str, int], fts_terms: int) -> dict:
    scope, exclude_own_section = SCOPES[name]
    exclude = "and s.section <> %(qsection)s and s.ref <> %(qref)s" if exclude_own_section else "and s.ref <> %(qref)s"
    sections = dict(conn.execute("select ref, section from kg.segments where ref = any(%s)",
                                 [[q["query_ref"] for q in queries]]).fetchall())
    embedded = {r[0] for r in conn.execute(
        "select ref from kg.embeddings where model = %s and field = %s and ref = any(%s)",
        [model, field, [q["query_ref"] for q in queries]]).fetchall()}
    has_vectors = conn.execute(
        """select count(*) from kg.embeddings e join kg.segments s on s.ref = e.ref
           join kg.works w on w.title = s.work where e.model = %s and e.field = %s and """ + scope,
        [model, field]).fetchone()[0]
    want_vec = any(m in ("vector", "rrf") for m in methods)
    if want_vec and (not embedded or not has_vectors):
        print(f"  {name}: no '{field}' embeddings for queries ({len(embedded)}) or candidates ({has_vectors}); "
              "vector and rrf skipped")
        methods = [m for m in methods if m == "fts"]
    if want_vec and embedded:
        missing = len(queries) - len(embedded)
        if missing:
            print(f"  {name}: {missing} queries have no embedding; vector/rrf are scored on the "
                  f"{len(embedded)} that do (fts on all)")
    per_method: dict[str, list] = {m: [] for m in methods}
    t0 = time.time()
    with conn.transaction():
        conn.execute("set local enable_indexscan = off")  # exact vector search under filters
        for q in queries:
            params = {"qref": q["query_ref"], "qsection": sections.get(q["query_ref"], ""),
                      "pool": POOL, "model": model, "field": field}
            fts = []
            if ("fts" in methods or "rrf" in methods) and q.get("en"):
                terms = rare_terms(conn, q["en"], df, fts_terms)
                if terms:
                    fts = [tuple(r) for r in conn.execute(FTS_SQL.format(scope=scope, exclude=exclude),
                                                          {**params, "terms": terms}).fetchall()]
            vec = []
            if q["query_ref"] in embedded and ("vector" in methods or "rrf" in methods):
                vec = [tuple(r) for r in conn.execute(VEC_SQL.format(scope=scope, exclude=exclude), params).fetchall()]
            if "fts" in methods:
                per_method["fts"].append((q, fts))
            if q["query_ref"] in embedded:
                if "vector" in methods:
                    per_method["vector"].append((q, vec))
                if "rrf" in methods:
                    per_method["rrf"].append((q, rrf([fts, vec], rrf_k)))
    out = {m: metrics(r) for m, r in per_method.items()}
    out["_seconds"] = round(time.time() - t0, 1)
    return out


def table(name: str, res: dict) -> str:
    cols = ["queries", "hit@1", "hit@5", "hit@10", "hit@20", "recall@10", "recall@20", "mrr@10"]
    lines = [f"\n{name}", "| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for m, r in res.items():
        if m.startswith("_"):
            continue
        lines.append(f"| {m} | " + " | ".join(str(r[c]) for c in cols) + " |")
    for m, r in res.items():
        if not m.startswith("_"):
            lines.append(f"  {m} recall@10 by target work: {r['recall@10_by_work']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--database-url")
    ap.add_argument("--set", action="append", choices=list(SCOPES), help="default: both")
    ap.add_argument("--methods", default="fts,vector,rrf")
    ap.add_argument("--field", default="en", help="embedding field used for the vector method")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--fts-terms", type=int, default=16, help="rarest query terms used by fts")
    ap.add_argument("--limit", type=int, help="first N queries per set (quick runs)")
    ap.add_argument("--data", default=str(config.REPO / "eval" / "data"))
    ap.add_argument("--out", default=str(config.REPO / "eval" / "results"))
    a = ap.parse_args(argv)
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    model = settings()["model"]
    results = {}
    with psycopg.connect(config.database_url(a.database_url)) as conn:
        df = document_frequencies(conn)
        for name in a.set or list(SCOPES):
            queries = load_set(Path(a.data) / f"{name}.jsonl")[: a.limit]
            results[name] = run(conn, name, queries, methods, a.field, model, a.rrf_k, df, a.fts_terms)
            print(table(name, results[name]))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"retrieval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"model": model, "field": a.field, "rrf_k": a.rrf_k, "fts_terms": a.fts_terms,
                                "limit": a.limit, "results": results}, indent=2))
    print(f"\nresults: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
