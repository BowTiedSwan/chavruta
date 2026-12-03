"""Read-only queries behind the MCP tools. Every function takes an open psycopg connection
(dict rows) and returns plain JSON-able data."""

from __future__ import annotations

import math
from collections import defaultdict

import httpx

from chavruta.embed import embed, settings, to_vector
from chavruta.sefaria.refs import split_ref
from chavruta.sefaria.text import has_hebrew, hebrew_plain
from chavruta.server.graph import GraphOptions, build_graph, is_hub

SNIPPET_EN = 320
SNIPPET_HE = 200
RRF_K = 60
FTS_WEIGHT = 0.3   # the eval: keyword at full weight lowered MRR (0.59 -> 0.50) on ein mishpat

ATTRIBUTION = ("Texts and links from Sefaria (sefaria.org). Each text has its own license, given per "
               "segment in en_license / he_license; the William Davidson Talmud is CC-BY-NC. Cite "
               "Sefaria and the ref.")


def sefaria_url(ref: str) -> str:
    r = split_ref(ref)
    book = r.book.replace(" ", "_")
    return f"https://www.sefaria.org/{book}.{r.start.replace(':', '.')}" if r.start else f"https://www.sefaria.org/{book}"


def clip(s: str | None, n: int) -> str | None:
    if not s:
        return None
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def segment_card(row: dict, full: bool = False) -> dict:
    out = {
        "ref": row["ref"],
        "work": row["work"],
        "section": row["section"],
        "en": row["en"] if full else clip(row["en"], SNIPPET_EN),
        "he": row["he"] if full else clip(row["he"], SNIPPET_HE),
        "license": {"en": row.get("en_license"), "he": row.get("he_license")},
        "url": sefaria_url(row["ref"]),
    }
    if full:
        out["en_literal"] = row.get("en_literal")
        out["version"] = {"en": row.get("en_version"), "he": row.get("he_version")}
    return out


SEG_COLS = "s.ref, s.work, s.section, s.ord, s.en, s.en_literal, s.he, s.en_version, s.en_license, s.he_version, s.he_license"


def segments_by_ref(conn, refs: list[str]) -> dict[str, dict]:
    rows = conn.execute(f"select {SEG_COLS} from kg.segments s where s.ref = any(%s)", [refs]).fetchall()
    return {r["ref"]: r for r in rows}


# ------------------------------------------------------------------ dataset

def dataset_version(conn) -> dict:
    row = conn.execute("""select id, loaded_at, subset, license_policy, loader_version,
                                 export->>'links_updated' as export_updated, row_counts
                          from kg.dataset_versions order by id desc limit 1""").fetchone()
    if not row:
        return {}
    row = dict(row)
    row["loaded_at"] = row["loaded_at"].isoformat()
    return row


def dataset_status(conn) -> dict:
    emb = conn.execute("""select e.model, e.field, count(*) as n, m.dims, m.license
                          from kg.embeddings e left join kg.embedding_models m on m.model = e.model
                          group by 1, 2, 4, 5 order by 1, 2""").fetchall()
    works = conn.execute("""select w.categories[1] as category, count(distinct w.title) as works, count(*) as segments
                            from kg.segments s join kg.works w on w.title = s.work group by 1 order by 3 desc""").fetchall()
    sug = conn.execute("""select count(*) as sugyot,
                                 count(*) filter (where attrs->'review'->>'status' in ('reviewed', 'approved')) as reviewed
                          from kg.nodes where type = 'sugya'""").fetchone()
    claims = conn.execute("select predicate, count(*) as n from kg.claims group by 1 order by 2 desc").fetchall()
    return {"dataset": dataset_version(conn), "embeddings": emb, "categories": works,
            "chavruta": {**sug, "claims": {r["predicate"]: r["n"] for r in claims}}}


# ------------------------------------------------------------------ ref resolution

def resolve(conn, ref: str, max_segments: int = 200) -> dict:
    """A ref -> its segments in order. Accepts segments ('Berakhot 2a:3'), sections
    ('Berakhot 2a', 'Tur, Orach Chayim 90'), intermediate prefixes ('Rashi on Berakhot 2a:1')
    and ranges ('Berakhot 2a:3-7', 'Berakhot 37b:13-38a:1')."""
    ref = ref.strip()
    r = split_ref(ref)

    def span(prefix: str):
        return conn.execute(
            """select work, min(ord) as lo, max(ord) as hi from kg.segments
               where ref = %(p)s or section = %(p)s or ref like %(like)s group by work""",
            {"p": prefix, "like": prefix.replace("%", r"\%").replace("_", r"\_") + ":%"}).fetchall()

    start = span(f"{r.book} {r.start}" if r.start else r.book)
    if len(start) != 1:
        return {"ref": ref, "error": "ref not found in the loaded corpus" if not start else "ambiguous ref"}
    work, lo, hi = start[0]["work"], start[0]["lo"], start[0]["hi"]
    if r.end:
        sp, ep = r.start.split(":"), r.end.split(":")
        end = span(f"{r.book} {':'.join(sp[: len(sp) - len(ep)] + ep)}")
        if len(end) == 1 and end[0]["work"] == work and end[0]["hi"] >= lo:
            hi = end[0]["hi"]
    rows = conn.execute(f"""select {SEG_COLS} from kg.segments s where s.work = %s and s.ord between %s and %s
                            order by s.ord limit %s""", [work, lo, hi, max_segments]).fetchall()
    kind = conn.execute("select type from kg.nodes where id = %s", [f"ref:{ref}"]).fetchone()
    return {"ref": ref, "work": work, "kind": kind["type"] if kind else ("range" if r.end else "prefix"),
            "segments": rows, "truncated": (hi - lo + 1) > max_segments}


# ------------------------------------------------------------------ search

def _filters(category: list[str] | None, work: list[str] | None, args: dict) -> str:
    sql = ""
    if category:
        sql += " and w.categories[1] = any(%(cats)s)"
        args["cats"] = category
    if work:
        sql += " and s.work = any(%(works)s)"
        args["works"] = work
    return sql


def keyword_hits(conn, query: str, category, work, n: int) -> list[tuple[str, float]]:
    args: dict = {"q": query, "n": n}
    flt = _filters(category, work, args)
    if has_hebrew(query):
        args["hq"] = hebrew_plain(query)
        rows = conn.execute(f"""select s.ref, word_similarity(%(hq)s, s.he_plain) as score
                                from kg.segments s join kg.works w on w.title = s.work
                                where %(hq)s <%% s.he_plain {flt} order by score desc, s.ref limit %(n)s""", args).fetchall()
        return [(r["ref"], float(r["score"])) for r in rows]
    rows = conn.execute(f"""select s.ref, ts_rank_cd(s.tsv_en, q) as score
                            from kg.segments s join kg.works w on w.title = s.work,
                                 websearch_to_tsquery('english', %(q)s) q
                            where s.tsv_en @@ q {flt} order by score desc, s.ref limit %(n)s""", args).fetchall()
    if len(rows) < n:  # AND found too little: OR the terms (morpheus-comms gateway fallback)
        rows += conn.execute(f"""select s.ref, ts_rank_cd(s.tsv_en, x.q) * 0.5 as score
                                 from kg.segments s join kg.works w on w.title = s.work,
                                      (select to_tsquery('simple', string_agg(quote_literal(lexeme), ' | ')) as q
                                       from unnest(to_tsvector('english', %(q)s))) x
                                 where s.tsv_en @@ x.q {flt} order by score desc, s.ref limit %(n)s""", args).fetchall()
    seen: dict[str, float] = {}
    for r in rows:
        seen.setdefault(r["ref"], float(r["score"]))
    return list(seen.items())[:n]


def vector_hits(conn, query: str, category, work, n: int, fields: list[str] | None) -> tuple[list[tuple[str, float]], str | None]:
    cfg = settings()
    if not cfg["key"]:
        return [], "EMBED_API_KEY is not set"
    have = [r["field"] for r in conn.execute(
        "select distinct field from kg.embeddings where model = %s", [cfg["model"]]).fetchall()]
    fields = [f for f in (fields or have) if f in have]
    if not fields:
        return [], f"no embeddings for model {cfg['model']} (run chavruta.embed)"
    try:
        with httpx.Client(timeout=30) as client:
            vec = to_vector(embed([query[:6000]], cfg, client, retries=1)[0])
    except Exception as e:  # noqa: BLE001 - any failure falls back to keyword
        return [], f"embedding the query failed: {e}"
    args: dict = {"v": vec, "model": cfg["model"], "fields": fields, "n": n}
    flt = _filters(category, work, args)
    with conn.transaction():
        conn.execute("set local enable_indexscan = off")  # exact search; filters cannot starve results
        rows = conn.execute(f"""select s.ref, min(e.embedding <=> %(v)s::vector) as d
                                from kg.embeddings e join kg.segments s on s.ref = e.ref
                                join kg.works w on w.title = s.work
                                where e.model = %(model)s and e.field = any(%(fields)s) {flt}
                                group by s.ref order by d, s.ref limit %(n)s""", args).fetchall()
    # ascending distance puts NaN (a zero vector) last; drop it rather than rank it
    return [(r["ref"], 1 - float(r["d"])) for r in rows if not math.isnan(float(r["d"]))], None


def search(conn, query: str, mode: str = "vector", category: list[str] | None = None,
           work: list[str] | None = None, limit: int = 10, fields: list[str] | None = None) -> dict:
    limit = max(1, min(limit, 50))
    pool = max(50, limit * 3)
    note = None
    vec: list[tuple[str, float]] = []
    kw: list[tuple[str, float]] = []
    if mode in ("vector", "hybrid"):
        vec, note = vector_hits(conn, query, category, work, pool, fields)
    if mode in ("keyword", "hybrid") or not vec:
        kw = keyword_hits(conn, query, category, work, pool)
    if mode == "vector" and vec:
        ranked = vec
        used = "vector"
    elif mode == "hybrid" and vec:
        score: dict[str, float] = defaultdict(float)
        for w, lst in ((FTS_WEIGHT, kw), (1.0, vec)):
            for i, (ref, _) in enumerate(lst, 1):
                score[ref] += w / (RRF_K + i)
        ranked = sorted(score.items(), key=lambda x: (-x[1], x[0]))
        used = "hybrid"
    else:
        ranked = kw
        used = "keyword" if mode == "keyword" else "keyword (fallback)"
    ranked = ranked[:limit]
    rows = segments_by_ref(conn, [r for r, _ in ranked])
    results = [{**segment_card(rows[r]), "score": round(s, 4)} for r, s in ranked if r in rows]
    out = {"mode": used, "results": results}
    if note:
        out["note"] = note
    return out


def similar_passages(conn, ref: str, category: list[str] | None = None, work: list[str] | None = None,
                     limit: int = 10, fields: list[str] | None = None) -> dict:
    """Passages elsewhere in the corpus that read like `ref`, found without Sefaria's links:
    one ranking per stored field of the source (English vs English, Aramaic/Hebrew vs Hebrew),
    merged by reciprocal rank. The eval: on ein mishpat, English alone reached Tur 3% recall@10
    and Hebrew alone 31%; English stays stronger for Mishneh Torah, so both are kept."""
    res = resolve(conn, ref, max_segments=5)
    if "error" in res:
        return res
    model = settings()["model"]
    src = [s["ref"] for s in res["segments"]]
    secs = sorted({s["section"] for s in res["segments"]})
    args: dict = {"model": model, "refs": src}
    fsql = ""
    if fields:
        fsql = " and field = any(%(fields)s)"
        args["fields"] = fields
    vecs = conn.execute(f"""select ref, field, embedding::text as v from kg.embeddings
                            where model = %(model)s and ref = any(%(refs)s) {fsql} order by ref, field""", args).fetchall()
    if not vecs:
        return {"ref": ref, "error": f"no {model} embeddings for this passage (run chavruta.embed)"}
    limit = max(1, min(limit, 50))
    pool = max(50, limit * 3)
    lists: list[tuple[str, list[str]]] = []
    with conn.transaction():
        conn.execute("set local enable_indexscan = off")
        for v in vecs:
            qargs: dict = {"v": v["v"], "model": model, "field": v["field"], "secs": secs, "pool": pool}
            flt = _filters(category, work, qargs)
            rows = conn.execute(f"""select s.ref, e.embedding <=> %(v)s::vector as d
                                    from kg.embeddings e join kg.segments s on s.ref = e.ref
                                    join kg.works w on w.title = s.work
                                    where e.model = %(model)s and e.field = %(field)s
                                      and s.section <> all(%(secs)s) {flt}
                                    order by d, s.ref limit %(pool)s""", qargs).fetchall()
            lists.append((v["field"], [r["ref"] for r in rows if not math.isnan(float(r["d"]))]))
    score: dict[str, float] = defaultdict(float)
    best: dict[str, dict[str, int]] = defaultdict(dict)
    for field, lst in lists:
        for i, r in enumerate(lst, 1):
            score[r] += 1 / (RRF_K + i)
            best[r][field] = min(best[r].get(field, i), i)
    used_fields = sorted({f for f, _ in lists})
    if score and len(used_fields) > 1:
        # divide by the number of source lists whose field each candidate actually has, so
        # Hebrew-only works (Tur, SMaG) are not diluted against bilingual works
        cand_fields: dict[str, set[str]] = defaultdict(set)
        for r in conn.execute(
            """select ref, field from kg.embeddings
               where model = %s and field = any(%s) and ref = any(%s)""",
            [model, used_fields, list(score)],
        ).fetchall():
            cand_fields[r["ref"]].add(r["field"])
        for ref_id in list(score):
            denom = sum(1 for f, _ in lists if f in cand_fields[ref_id])
            if denom > 0:
                score[ref_id] /= denom
    ranked = sorted(score.items(), key=lambda x: (-x[1], x[0]))[:limit]
    rows = segments_by_ref(conn, [r for r, _ in ranked])
    return {"ref": ref, "source_segments": src, "fields": used_fields,
            "results": [{**segment_card(rows[r]), "score": round(sc, 5), "rank_by_field": best[r]}
                        for r, sc in ranked if r in rows]}


# ------------------------------------------------------------------ links and halakha

def _segment_ids(conn, ref: str) -> tuple[list[str], dict]:
    res = resolve(conn, ref)
    if "error" in res:
        return [], res
    ids = [f"ref:{s['ref']}" for s in res["segments"]]
    if res["kind"] == "section":
        ids.append(f"ref:{ref}")
    return ids, res


def links(conn, ref: str, predicates: list[str] | None = None, limit: int = 100) -> dict:
    ids, res = _segment_ids(conn, ref)
    if not ids:
        return res
    args: dict = {"ids": ids, "n": max(1, min(limit, 500))}
    pred = ""
    if predicates:
        pred = " and e.predicate = any(%(preds)s)"
        args["preds"] = predicates
    rows = conn.execute(f"""
        select e.subject_id, e.predicate, e.object_id, e.origin,
               e.attrs->>'link_type' as link_type, e.attrs->>'data_source' as data_source,
               case when e.subject_id = any(%(ids)s) then e.object_id else e.subject_id end as other,
               case when e.subject_id = any(%(ids)s) then 'out' else 'in' end as direction
        from kg.edges e
        where (e.subject_id = any(%(ids)s) or e.object_id = any(%(ids)s)) and e.origin <> 'structure' {pred}
        order by e.predicate, e.subject_id, e.object_id limit %(n)s""", args).fetchall()
    others = list({r["other"] for r in rows})
    nodes = {n["id"]: n for n in conn.execute("select id, type, label, work from kg.nodes where id = any(%s)", [others]).fetchall()}
    seg = segments_by_ref(conn, [o.removeprefix("ref:") for o in others])
    grouped: dict[str, list] = defaultdict(list)
    for r in rows:
        o = nodes.get(r["other"], {})
        s = seg.get(r["other"].removeprefix("ref:"))
        grouped[r["predicate"]].append({
            "from": r["subject_id"].removeprefix("ref:") if r["direction"] == "out" else None,
            "ref": r["other"].removeprefix("ref:"), "type": o.get("type"), "work": o.get("work"),
            **({"label": o["label"]} if o.get("label") and not s else {}),
            "direction": r["direction"], "origin": r["origin"],
            **({"data_source": r["data_source"]} if r.get("data_source") else {}),
            "en": clip(s["en"], 200) if s else None, "he": clip(s["he"], 140) if s else None,
        })
    return {"ref": ref, "kind": res["kind"], "links": dict(grouped), "count": len(rows)}


def trace_halakha(conn, ref: str) -> dict:
    """Gemara (or Mishnah) passage -> where it is codified, via Sefaria's ein mishpat links."""
    ids, res = _segment_ids(conn, ref)
    if not ids:
        return res
    rows = conn.execute("""select e.subject_id, e.object_id, n.type, n.work
                           from kg.edges e join kg.nodes n on n.id = e.object_id
                           where e.predicate = 'ein_mishpat' and e.subject_id = any(%s)
                           order by n.work, e.object_id""", [ids]).fetchall()
    by_target: dict[str, dict] = {}
    for r in rows:
        t = by_target.setdefault(r["object_id"], {"ref": r["object_id"].removeprefix("ref:"), "level": r["type"],
                                                  "work": r["work"], "from": []})
        t["from"].append(r["subject_id"].removeprefix("ref:"))
    seg_targets = [t["ref"] for t in by_target.values() if t["level"] == "segment"]
    sec_targets = [t["ref"] for t in by_target.values() if t["level"] == "section"]
    seg = segments_by_ref(conn, seg_targets)
    sec_first = {r["section"]: r for r in conn.execute(
        f"""select distinct on (s.section) {SEG_COLS} from kg.segments s
            where s.section = any(%s) order by s.section, s.ord""", [sec_targets]).fetchall()}
    works: dict[str, list] = defaultdict(list)
    for t in by_target.values():
        row = seg.get(t["ref"]) if t["level"] == "segment" else sec_first.get(t["ref"])
        works[t["work"]].append({**t, "from": sorted(set(t["from"])),
                                 "text": segment_card(row) if row else None})
    return {"ref": ref, "codified_in": dict(works), "count": len(by_target),
            "note": None if by_target else "no ein mishpat links for this passage in the loaded subset"}


# ------------------------------------------------------------------ chavruta analyses

MOVE_KEYS = ("id", "segment_ref", "kind", "speaker", "speaker_era", "in_the_name_of", "quote_aramaic", "quote_en",
             "summary", "responds_to", "cites", "verified")
NODE_PREFIXES = ("ref:", "work:", "authority:", "sugya:", "dispute:", "term:", "topic:")


def sugya_map(conn, ref: str, include_unverified: bool = False, lens: str | None = None) -> dict:
    """Chavruta pipeline output for the sugyot that cover any segment of `ref`."""
    ids, res = _segment_ids(conn, ref)
    if not ids:
        return res
    rows = conn.execute("""select distinct n.id, n.attrs, e.origin from kg.edges e join kg.nodes n on n.id = e.subject_id
                           where e.predicate = 'covers' and e.object_id = any(%s) order by n.id""", [ids]).fetchall()
    if lens:
        want = lens.strip().lower()
        rows = [r for r in rows if (r["attrs"].get("lens") or "gemara").lower() == want]
    if not rows:
        note = (f"no chavruta analysis loaded for this passage under lens {lens!r} yet" if lens
                else "no chavruta analysis loaded for this passage yet")
        return {"ref": ref, "sugyot": [], "note": note}
    out = []
    for r in rows:
        a = r["attrs"]
        moves = [{k: m.get(k) for k in MOVE_KEYS} for m in a.get("moves", [])
                 if include_unverified or (m.get("verified") and not m.get("rejected"))]
        out.append({
            "id": r["id"], "ref": a.get("ref"), "lens": a.get("lens") or "gemara",
            "topic": a.get("topic"), "segments": a.get("segments"),
            "review": a.get("review"), "reviewed": r["origin"] == "reviewed",
            "model": a.get("model"), "pipeline_version": a.get("pipeline_version"), "created_at": a.get("created_at"),
            "synthesis": a.get("synthesis"), "threads": a.get("threads"), "moves": moves,
            "disputes": a.get("disputes"), "inferences": a.get("inferences"), "terms": a.get("terms"),
            "codification": a.get("codification"),
            "verification": {k: (a.get("stats") or {}).get(k) for k in
                             ("moves", "verified_moves", "aramaic_quote_pass", "english_quote_pass", "segment_coverage")},
        })
    return {"ref": ref, "sugyot": out, "count": len(out),
            "note": "Machine analysis checked by code against the text; unreviewed unless reviewed=true."}


def compare_lenses(conn, ref: str) -> dict:
    """Compare different readings (lenses: gemara, rashi, tosafot, rambam…) stored for `ref`:
    summaries, disputes, inferences, and concepts whose definitions differ across readings."""
    data = sugya_map(conn, ref)
    if "error" in data:
        return data
    sugyot = data["sugyot"]
    if not sugyot:
        return {"ref": ref, "lenses": [], "note": "no chavruta analyses loaded for this passage yet"}

    by_lens: dict[str, list[dict]] = defaultdict(list)
    for s in sugyot:
        by_lens[s["lens"]].append(s)

    lenses = []
    for lens_name, items in sorted(by_lens.items()):
        lenses.append({
            "lens": lens_name,
            "sugya_ids": [i["id"] for i in items],
            "topics": [i["topic"] for i in items if i.get("topic")],
            "summaries": [(i.get("synthesis") or {}).get("summary") for i in items if (i.get("synthesis") or {}).get("summary")],
            "moves": sum(len(i.get("moves") or []) for i in items),
            "disputes": sum(len(i.get("disputes") or []) for i in items),
            "inferences": sum(len(i.get("inferences") or []) for i in items),
        })

    disputes_by_lens = {
        lens_name: [
            {"question": d.get("question"), "status": d.get("status"), "resolution": d.get("resolution"),
             "distinction": d.get("distinction") or None,
             "holders": [p.get("holder") for p in d.get("positions") or []]}
            for i in items for d in (i.get("disputes") or [])
        ]
        for lens_name, items in sorted(by_lens.items())
    }

    inferences_by_lens = {
        lens_name: [
            {"move_id": inf.get("move_id"), "kind": inf.get("kind"),
             "valid_by_its_own_rules": inf.get("valid_by_its_own_rules"),
             "dayo_applies": inf.get("dayo_applies")}
            for i in items for inf in (i.get("inferences") or [])
        ]
        for lens_name, items in sorted(by_lens.items())
    }

    # concepts compared across lenses: flag where multiple lenses define the same term differently
    term_readings: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for lens_name, items in sorted(by_lens.items()):
        for i in items:
            for t in i.get("terms") or []:
                if t.get("kind", "concept") != "concept":
                    continue
                key = (t.get("term") or t.get("aramaic") or "").strip().lower()
                if key:
                    term_readings[key][lens_name].append({
                        "term": t.get("term"), "aramaic": t.get("aramaic"),
                        "defined_by": t.get("defined_by"), "meaning_here": t.get("meaning_here"),
                    })
    term_comparison = []
    for key, per_lens in sorted(term_readings.items()):
        if len(per_lens) < 2:
            continue
        meanings = {(r.get("meaning_here") or "").strip().lower() for rs in per_lens.values() for r in rs if r.get("meaning_here")}
        term_comparison.append({"term": key, "readings": dict(per_lens), "differs": len(meanings) > 1})

    return {
        "ref": ref,
        "lenses": lenses,
        "disputes_by_lens": disputes_by_lens,
        "inferences_by_lens": inferences_by_lens,
        "shared_terms": term_comparison,
        "note": None if len(by_lens) >= 2 else "only one lens loaded for this passage; run chavruta.agent --lens <name> to compare",
    }


def node_claims(conn, node_id: str, predicate: str | None = None, limit: int = 50) -> dict:
    """Claims where a node (authority, term, dispute, sugya, ref) is subject or object."""
    node = conn.execute("select id, type, label, attrs from kg.nodes where id = %s", [node_id]).fetchone()
    if not node:
        return {"node": node_id, "error": "no such node (use search_nodes to find the id)"}
    args: dict = {"id": node_id, "n": max(1, min(limit, 200))}
    pred = ""
    if predicate:
        pred = " and c.predicate = %(p)s"
        args["p"] = predicate
    rows = conn.execute(f"""select c.id, c.subject_id, c.predicate, c.object_id, c.sources, c.quote, c.notes,
                                   c.confidence, c.reviewed_by is not null as reviewed, c.attrs,
                                   s.label as subject_label, o.label as object_label
                            from kg.claims c join kg.nodes s on s.id = c.subject_id join kg.nodes o on o.id = c.object_id
                            where (c.subject_id = %(id)s or c.object_id = %(id)s) {pred}
                            order by c.predicate, c.id limit %(n)s""", args).fetchall()
    counts = conn.execute("""select predicate, count(*) as n from kg.claims
                             where subject_id = %s or object_id = %s group by 1 order by 2 desc""",
                          [node_id, node_id]).fetchall()
    tree = {}
    if node["type"] == "term":
        up = conn.execute("""select n.id, n.label from kg.edges e join kg.nodes n on n.id = e.object_id
                             where e.subject_id = %s and e.predicate = 'broader' order by n.label""", [node_id]).fetchall()
        down = conn.execute("""select n.id, n.label,
                                      (select count(*) from kg.claims c where c.object_id = n.id
                                         and c.predicate = 'uses_term') as sugyot
                               from kg.edges e join kg.nodes n on n.id = e.subject_id
                               where e.object_id = %s and e.predicate = 'broader' order by sugyot desc, n.label""",
                            [node_id]).fetchall()
        defs = [
            {"authority": {"id": r["subject_id"], "label": r["subject_label"]},
             "definition": r["notes"], "lens": r["attrs"].get("lens"), "sugya": r["attrs"].get("sugya"),
             "sources": r["sources"]}
            for r in rows if r["predicate"] == "defines"
        ]
        stopics = [
            {"id": r["id"], "label": r["label"], "match_method": r["method"],
             **{k: r["attrs"][k] for k in ("description_en", "sefaria_url") if r["attrs"].get(k)}}
            for r in conn.execute("""select n.id, n.label, n.attrs, e.attrs->>'method' as method
                                     from kg.edges e join kg.nodes n on n.id = e.object_id
                                     where e.subject_id = %s and e.predicate = 'maps_to_topic'
                                     order by n.label""", [node_id]).fetchall()
        ]
        tree = {"broader": up, "narrower": down,
                **({"definitions": defs} if defs else {}),
                **({"sefaria_topics": stopics} if stopics else {})}
    elif node["type"] == "authority":
        pt = conn.execute("""select n.id, n.label, n.attrs from kg.edges e join kg.nodes n on n.id = e.object_id
                             where e.subject_id = %s and e.predicate = 'same_as' limit 1""", [node_id]).fetchone()
        if pt:
            tree = {"sefaria_topic": {
                "id": pt["id"], "label": pt["label"],
                **{k: pt["attrs"][k] for k in ("description_en", "description_he", "sefaria_url") if pt["attrs"].get(k)},
            }}
    elif node["type"] == "topic":
        is_a = conn.execute("""select n.id, n.label from kg.edges e join kg.nodes n on n.id = e.object_id
                               where e.subject_id = %s and e.predicate = 'is_a' order by n.label""", [node_id]).fetchall()
        disp = conn.execute("""select n.id, n.label from kg.edges e join kg.nodes n on n.id = e.object_id
                               where e.subject_id = %s and e.predicate = 'displays_under' order by n.label""", [node_id]).fetchall()
        sub = conn.execute("""select n.id, n.label, e.predicate from kg.edges e join kg.nodes n on n.id = e.subject_id
                              where e.object_id = %s and e.predicate in ('is_a', 'displays_under')
                              order by n.label""", [node_id]).fetchall()
        lterms = conn.execute("""select n.id, n.label, e.attrs->>'method' as method
                                 from kg.edges e join kg.nodes n on n.id = e.subject_id
                                 where e.object_id = %s and e.predicate = 'maps_to_topic'
                                 order by n.label""", [node_id]).fetchall()
        lauths = conn.execute("""select n.id, n.label from kg.edges e join kg.nodes n on n.id = e.subject_id
                                 where e.object_id = %s and e.predicate = 'same_as' order by n.label""", [node_id]).fetchall()
        seg_count = conn.execute("""select count(*) as n from kg.edges
                                    where object_id = %s and predicate = 'about'""", [node_id]).fetchone()["n"]
        segs = [{"ref": r["subject_id"].removeprefix("ref:"), "data_source": r["data_source"]}
                for r in conn.execute("""select subject_id, attrs->>'data_source' as data_source
                                         from kg.edges where object_id = %s and predicate = 'about'
                                         order by subject_id limit %s""", [node_id, args["n"]]).fetchall()]
        tree = {
            "is_a": is_a, "displays_under": disp, "subtopics": sub,
            "linked_terms": lterms, "linked_authorities": lauths,
            "about_segment_count": seg_count, "about_segments": segs,
        }
    return {"node": {"id": node["id"], "type": node["type"], "label": node["label"],
                     **{k: node["attrs"][k] for k in ("era", "he", "level", "gloss", "lens",
                                                      "subclass", "description_en", "description_he", "sefaria_url")
                        if node["attrs"].get(k)}},
            "by_predicate": {r["predicate"]: r["n"] for r in counts},
            **tree,
            "claims": [{**{k: r[k] for k in ("id", "predicate", "sources", "quote", "notes", "confidence", "reviewed")},
                        "subject": {"id": r["subject_id"], "label": r["subject_label"]},
                        "object": {"id": r["object_id"], "label": r["object_label"]},
                        "sugya": r["attrs"].get("sugya"),
                        **{k: r["attrs"][k] for k in ("lens", "kind", "valid_by_its_own_rules", "dayo_applies",
                                                      "kal_vachomer", "shared_word", "common_feature", "distinction")
                           if r["attrs"].get(k) is not None}}
                       for r in rows]}


# ------------------------------------------------------------------ nodes and graph

def search_nodes(conn, query: str, type: str | None = None, limit: int = 10) -> list[dict]:
    return conn.execute("select * from kg.search_nodes(%s, %s, %s)", [query, type, limit]).fetchall()


def _degrees(conn, ids: list[str], origins: list[str], predicates: list[str] | None) -> dict[str, int]:
    args: dict = {"ids": ids, "origins": origins}
    pred = ""
    if predicates:
        pred = " and predicate = any(%(preds)s)"
        args["preds"] = predicates
    rows = conn.execute(f"""select n, count(*) as d from (
                              select subject_id as n from kg.edges where subject_id = any(%(ids)s) and origin = any(%(origins)s) {pred}
                              union all
                              select object_id from kg.edges where object_id = any(%(ids)s) and origin = any(%(origins)s) {pred}
                            ) x group by n""", args).fetchall()
    return {r["n"]: r["d"] for r in rows}


def passage_graph(conn, ref: str, depth: int = 2, max_nodes: int = 60, predicates: list[str] | None = None,
                  hub_threshold: int = 25, expand_hubs: list[str] | None = None,
                  include_structure: bool = False) -> dict:
    root = ref if ref.startswith(NODE_PREFIXES) else f"ref:{ref}"
    node = conn.execute("select id, type from kg.nodes where id = %s", [root]).fetchone()
    if not node:
        return {"ref": ref, "error": "not a node in the graph (use a segment or section ref, e.g. 'Berakhot 2a:1')"}
    origins = ["sefaria", "sefaria_topics", "chavruta", "reviewed"] + (["structure"] if include_structure else [])
    opts = GraphOptions(root=root, depth=max(1, min(depth, 3)), max_nodes=max(5, min(max_nodes, 300)),
                        hub_threshold=hub_threshold, expand_hubs=[h if h.startswith(NODE_PREFIXES) else f"ref:{h}"
                                                                  for h in (expand_hubs or [])])
    types: dict[str, str] = {root: node["type"]}
    degree: dict[str, int] = {}
    edges: dict[str, dict] = {}
    frontier, visited = [root], {root}
    for _ in range(opts.depth):
        degree.update(_degrees(conn, frontier, origins, predicates))
        for r in conn.execute("select id, type from kg.nodes where id = any(%s)", [frontier]).fetchall():
            types[r["id"]] = r["type"]
        expand = [n for n in frontier if not is_hub(n, opts, degree, types)]
        if not expand:
            break
        args: dict = {"ids": expand, "origins": origins}
        pred = ""
        if predicates:
            pred = " and predicate = any(%(preds)s)"
            args["preds"] = predicates
        rows = conn.execute(f"""select subject_id, predicate, object_id, origin from kg.edges
                                where (subject_id = any(%(ids)s) or object_id = any(%(ids)s))
                                  and origin = any(%(origins)s) {pred}""", args).fetchall()
        nxt = set()
        for r in rows:
            edges.setdefault(f"{r['subject_id']}|{r['predicate']}|{r['object_id']}", dict(r))
            for n in (r["subject_id"], r["object_id"]):
                if n not in visited:
                    visited.add(n)
                    nxt.add(n)
        frontier = sorted(nxt)
        if not frontier:
            break
    leftover = [n for n in visited if n not in degree]
    if leftover:
        degree.update(_degrees(conn, leftover, origins, predicates))
    for r in conn.execute("select id, type from kg.nodes where id = any(%s)", [list(visited)]).fetchall():
        types[r["id"]] = r["type"]

    g = build_graph(list(edges.values()), degree, types, opts)
    info = {r["id"]: r for r in conn.execute("select id, type, label, work from kg.nodes where id = any(%s)",
                                             [g["nodes"]]).fetchall()}
    collapsed = {}
    if g["hubs"]:
        args = {"ids": g["hubs"], "origins": origins}
        for r in conn.execute("""select n, predicate, count(*) as c from (
                                   select subject_id as n, predicate from kg.edges where subject_id = any(%(ids)s) and origin = any(%(origins)s)
                                   union all
                                   select object_id, predicate from kg.edges where object_id = any(%(ids)s) and origin = any(%(origins)s)
                                 ) x group by n, predicate""", args).fetchall():
            collapsed.setdefault(r["n"], {"neighbors": degree.get(r["n"], 0), "by_predicate": {}})["by_predicate"][r["predicate"]] = r["c"]
    nodes = []
    for n in g["nodes"]:
        i = info.get(n, {})
        item = {"id": n, "type": i.get("type"), "label": i.get("label"), "work": i.get("work"),
                "distance": g["distance"][n], "degree": degree.get(n, 0)}
        if n in collapsed:
            item["collapsed"] = collapsed[n]
        nodes.append(item)
    return {"root": root, "nodes": nodes,
            "edges": [{"subject": e["subject_id"], "predicate": e["predicate"], "object": e["object_id"],
                       "origin": e["origin"]} for e in g["edges"]],
            "truncated": g["truncated"], "reachable": g["reachable"]}
