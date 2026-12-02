"""Retrieval eval on the link-derived sets (eval/data/*.jsonl from chavruta.eval.ground_truth).

    python -m chavruta.eval.retrieval                    # both sets, all methods available
    python -m chavruta.eval.retrieval --set ein_mishpat --methods fts,vector,rrf
    python -m chavruta.eval.retrieval --set ein_mishpat --methods vector \
        --vectors en:en en:en,he_plain he_plain:he_plain,en     # language comparison
    python -m chavruta.eval.retrieval --methods vector --label meivin-vs-bge \
        --vectors he_plain:he_plain he_plain:he_plain@meivin \
        --fuse en:en he_plain:he_plain@meivin                   # embedding models side by side

Every run is logged to runs/ (chavruta.runs): metrics plus a manifest with the git commit,
dataset version, eval file checksums and the full spec of every embedding model used. Compare
runs with `python -m chavruta.runs compare <run> <run>`.

Task per set:
  ein_mishpat     Gemara segment -> where it is codified. Candidates: Halakhah works only.
  mesorat_hashas  Gemara segment -> parallel passages. Candidates: Talmud, Mishnah, Tosefta,
                  Midrash base texts (no commentaries), excluding the query's own amud.

Methods:
  fts     English keyword search: the query's rarest stemmed terms (document frequency
          over kg.segments) OR-ed, ranked by ts_rank_cd
  vector  exact cosine search (index disabled so filters cannot starve the result list)
          using the query segment's stored embedding. Each --vectors config "q:c1,c2" embeds
          the query from field q and scores a candidate by its best match across fields c1,c2,
          so "en:en,he_plain" lets an English query reach Hebrew-only texts (Tur, SMaG).
          An embedder alias picks the model: "he_plain:he_plain@meivin" (both sides Meivin),
          "he_plain@meivin-query:he_plain@meivin" (query side with the [QUERY] prefix). No alias
          means bge. Query and candidate models must share dimensions.
  rrf     reciprocal-rank fusion of fts and the first vector config; --fts-weight scales the
          keyword list (1.0 = plain RRF)
  fuse    reciprocal-rank fusion of the vector configs named in --fuse, e.g. en:en he_plain:he_plain:
          two monolingual rankings merged (bge-m3 matches English to rabbinic Hebrew poorly, so
          one cross-lingual index underperforms two single-language ones)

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
from dataclasses import dataclass
from pathlib import Path

import psycopg

from chavruta import config, embedders, runs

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
select s.ref, s.section, min(e.embedding <=> %(qvec)s::vector) as d
from kg.embeddings e
join kg.segments s on s.ref = e.ref
join kg.works w on w.title = s.work
where e.model = %(model)s and e.field = any(%(fields)s) and {scope} {exclude}
group by s.ref, s.section
order by d, s.ref
limit %(pool)s
"""


@dataclass(frozen=True)
class VecCfg:
    qfield: str
    qmodel: str
    cfields: tuple[str, ...]
    cmodel: str
    qalias: str = ""
    calias: str = ""

    @property
    def inner(self) -> str:
        q = self.qfield + (f"@{self.qalias}" if self.qalias else "")
        c = "+".join(self.cfields) + (f"@{self.calias}" if self.calias else "")
        return f"{q}>{c}"


def parse_vector_config(spec: str) -> VecCfg:
    """'q[@alias]:c1,c2[@alias]'. No candidate alias = bge; no query alias = the candidate's model."""
    left, _, right = spec.partition(":")
    right = right or left.split("@")[0]
    qf, _, qa = left.strip().partition("@")
    cf, _, ca = right.strip().partition("@")
    cspec = embedders.get(ca or "bge")
    qspec = embedders.get(qa) if qa else cspec
    if qspec.dims != cspec.dims:
        raise SystemExit(f"{spec}: query model {qspec.model} ({qspec.dims}-d) and candidate model "
                         f"{cspec.model} ({cspec.dims}-d) are different vector spaces")
    return VecCfg(qf.strip(), qspec.model, tuple(x.strip() for x in cf.split(",") if x.strip()), cspec.model,
                  qa.strip(), ca.strip())


def vector_label(cfg: VecCfg) -> str:
    return f"vector[{cfg.inner}]"


def load_set(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_hit(ref: str, section: str, target: dict) -> bool:
    return ref == target["id"] if target["level"] == "segment" else section == target["id"]


def rrf(lists: list[list[tuple[str, str]]], k: int, weights: list[float] | None = None,
        eligible: list[set[str]] | None = None) -> list[tuple[str, str]]:
    """Reciprocal-rank fusion. When `eligible` is given (one set of candidate refs per list),
    each item's fused score is divided by the total weight of the lists it could appear in, so
    single-language works (e.g. Hebrew-only Tur) are not diluted against bilingual works."""
    score: dict[tuple[str, str], float] = defaultdict(float)
    ws = weights if weights is not None else [1.0] * len(lists)
    for w, lst in zip(ws, lists):
        for rank, item in enumerate(lst, 1):
            score[item] += w / (k + rank)
    if eligible is not None:
        for item in list(score):
            denom = sum(w for w, el in zip(ws, eligible) if item[0] in el)
            if denom > 0:
                score[item] /= denom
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


def run(conn, name: str, queries: list[dict], methods: list[str], vectors: list[VecCfg],
        rrf_k: int, fts_weight: float, df: dict[str, int], fts_terms: int,
        fuse: list[VecCfg] | None = None) -> dict:
    scope, exclude_own_section = SCOPES[name]
    exclude = "and s.section <> %(qsection)s and s.ref <> %(qref)s" if exclude_own_section else "and s.ref <> %(qref)s"
    qrefs = [q["query_ref"] for q in queries]
    sections = dict(conn.execute("select ref, section from kg.segments where ref = any(%s)", [qrefs]).fetchall())

    # which vector configs can run: query vectors exist and candidates have vectors
    usable: list[VecCfg] = []
    qvecs: dict[tuple[str, str], dict[str, str]] = {}
    fuse = fuse or []
    all_configs = vectors + [f for f in fuse if f not in vectors]
    coverage: dict[str, dict] = {}
    if any(m in ("vector", "rrf") for m in methods) or fuse:
        for cfg in all_configs:
            label = vector_label(cfg)
            key = (cfg.qfield, cfg.qmodel)
            if key not in qvecs:
                qvecs[key] = dict(conn.execute(
                    "select ref, embedding::text from kg.embeddings where model = %s and field = %s and ref = any(%s)",
                    [cfg.qmodel, cfg.qfield, qrefs]).fetchall())
            n_cand = conn.execute(
                """select count(distinct e.ref) from kg.embeddings e join kg.segments s on s.ref = e.ref
                   join kg.works w on w.title = s.work where e.model = %s and e.field = any(%s) and """ + scope,
                [cfg.cmodel, list(cfg.cfields)]).fetchone()[0]
            coverage[label] = {"query_vectors": len(qvecs[key]), "candidate_vectors": n_cand}
            if not qvecs[key] or not n_cand:
                print(f"  {name}: {label} skipped: {len(qvecs[key])} query vectors, {n_cand} candidate vectors")
                continue
            if len(qvecs[key]) < len(queries):
                print(f"  {name}: {label} scored on {len(qvecs[key])} of {len(queries)} queries "
                      f"(the rest lack '{cfg.qfield}' vectors from {cfg.qmodel})")
            usable.append(cfg)
    want_rrf = "rrf" in methods and any(u in vectors for u in usable)
    first_vec = next((u for u in usable if u in vectors), None)
    rrf_label = f"rrf[fts x{fts_weight:g} + {vector_label(first_vec)}]" if want_rrf else ""
    fuse_ok = [f for f in fuse if f in usable]
    fuse_label = "fuse[" + " | ".join(f.inner for f in fuse_ok) + "]" if len(fuse_ok) >= 2 else ""
    fuse_norm_label = "fuse_norm[" + " | ".join(f.inner for f in fuse_ok) + "]" if len(fuse_ok) >= 2 else ""
    fuse_eligible: dict[VecCfg, set[str]] = {}
    if fuse_norm_label:
        for cfg in fuse_ok:
            fuse_eligible[cfg] = {r[0] for r in conn.execute(
                """select distinct e.ref from kg.embeddings e join kg.segments s on s.ref = e.ref
                   join kg.works w on w.title = s.work
                   where e.model = %s and e.field = any(%s) and """ + scope,
                [cfg.cmodel, list(cfg.cfields)]).fetchall()}

    per_method: dict[str, list] = defaultdict(list)
    t0 = time.time()
    with conn.transaction():
        conn.execute("set local enable_indexscan = off")  # exact vector search under filters
        for q in queries:
            params = {"qref": q["query_ref"], "qsection": sections.get(q["query_ref"], ""), "pool": POOL}
            fts: list[tuple[str, str]] = []
            if ("fts" in methods or want_rrf) and q.get("en"):
                terms = rare_terms(conn, q["en"], df, fts_terms)
                if terms:
                    fts = [tuple(r) for r in conn.execute(FTS_SQL.format(scope=scope, exclude=exclude),
                                                          {**params, "terms": terms}).fetchall()]
            if "fts" in methods:
                per_method["fts"].append((q, fts))
            ranked: dict[VecCfg, list[tuple[str, str]]] = {}
            for cfg in usable:
                qv = qvecs[(cfg.qfield, cfg.qmodel)].get(q["query_ref"])
                if qv is None:
                    continue
                vec = [(r[0], r[1]) for r in conn.execute(
                    VEC_SQL.format(scope=scope, exclude=exclude),
                    {**params, "qvec": qv, "fields": list(cfg.cfields), "model": cfg.cmodel}).fetchall()]
                ranked[cfg] = vec
                if "vector" in methods and cfg in vectors:
                    per_method[vector_label(cfg)].append((q, vec))
                if want_rrf and cfg == first_vec:
                    per_method[rrf_label].append((q, rrf([fts, vec], rrf_k, [fts_weight, 1.0])))
            if fuse_label:
                lists = [ranked[f] for f in fuse_ok if f in ranked]
                if len(lists) == len(fuse_ok):
                    per_method[fuse_label].append((q, rrf(lists, rrf_k)))
                    per_method[fuse_norm_label].append(
                        (q, rrf(lists, rrf_k, eligible=[fuse_eligible[f] for f in fuse_ok])))
    out = {m: metrics(r) for m, r in per_method.items()}
    out["_seconds"] = round(time.time() - t0, 1)
    out["_coverage"] = coverage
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
    ap.add_argument("--vectors", nargs="+", default=["en:en"],
                    help='vector configs "queryfield:candfield[,candfield]", e.g. en:en en:en,he_plain')
    ap.add_argument("--field", help="shorthand for --vectors FIELD:FIELD")
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--fts-weight", type=float, default=1.0, help="weight of the keyword list in rrf")
    ap.add_argument("--fuse", nargs="+", default=[], help='vector configs to fuse, e.g. en:en he_plain:he_plain')
    ap.add_argument("--fts-terms", type=int, default=16, help="rarest query terms used by fts")
    ap.add_argument("--limit", type=int, help="first N queries per set (quick runs)")
    ap.add_argument("--data", default=str(config.REPO / "eval" / "data"))
    ap.add_argument("--label", help="name for the run log, e.g. meivin-vs-bge")
    ap.add_argument("--runs-dir", help="where run logs go (default runs/)")
    a = ap.parse_args(argv)
    methods = [m.strip() for m in a.methods.split(",") if m.strip()]
    vectors = [parse_vector_config(f"{a.field}:{a.field}")] if a.field else [parse_vector_config(v) for v in a.vectors]
    fuse = [parse_vector_config(f) for f in a.fuse]
    models = sorted({m for c in vectors + fuse for m in (c.qmodel, c.cmodel)})
    sets = a.set or list(SCOPES)
    results = {}
    with psycopg.connect(config.database_url(a.database_url)) as conn:
        df = document_frequencies(conn)
        for name in sets:
            queries = load_set(Path(a.data) / f"{name}.jsonl")[: a.limit]
            results[name] = run(conn, name, queries, methods, vectors, a.rrf_k, a.fts_weight, df, a.fts_terms, fuse)
            print(table(name, results[name]))
        path = runs.save(conn, "eval", results, label=a.label, models=models,
                         params={**vars(a), "vectors": [vector_label(c) for c in vectors],
                                 "fuse": [vector_label(c) for c in fuse]},
                         files=[Path(a.data) / f"{n}.jsonl" for n in sets],
                         runs_dir=Path(a.runs_dir) if a.runs_dir else None)
    print(f"\nrun log: {path.relative_to(config.REPO) if path.is_relative_to(config.REPO) else path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
