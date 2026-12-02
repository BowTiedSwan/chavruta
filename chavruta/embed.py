"""Fill kg.embeddings for segments whose text is new or changed. Resumable: commits per batch.

    python -m chavruta.embed --dry-run                        # what would be embedded, rough token count
    python -m chavruta.embed                                  # English (`en`) of every segment, bge-m3
    python -m chavruta.embed --category Halakhah --work Berakhot   # only what the ein mishpat eval needs
    python -m chavruta.embed --field he_plain                 # Hebrew/Aramaic, same multilingual model
    python -m chavruta.embed --embedder meivin --field he_plain --like-model bge
                                                              # Meivin, exactly the segments bge-m3 has

--embedder picks a model from chavruta.embedders (bge, meivin, meivin-first, meivin-int8,
meivin-query); its spec is recorded in kg.embedding_models and each run in runs/.
Env (or repo .env) for bge: EMBED_API_KEY, EMBED_BASE_URL (default https://api.mordiem.com/api/v1),
EMBED_MODEL (default text-embedding-bge-m3, 1024-d). Any OpenAI-compatible /embeddings works.
Exit 2 when the endpoint reports no credit (re-run after the reset to resume), 1 on other failures.
Port of morpheus-comms ingest/embed.py; rows are keyed by (ref, model, field) and carry
md5(text), so a reload of kg.* never forces re-embedding.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time

import httpx

from chavruta import config

DIM = 1024
FIELDS = ("en", "en_literal", "he_plain")
NO_CREDIT_WORDS = ("credit", "quota", "balance", "insufficient", "billing", "payment", "reserve funds")


class NoCredit(Exception):
    pass


def settings() -> dict:
    e = config.env()
    return {
        "base": e.get("EMBED_BASE_URL", "https://api.mordiem.com/api/v1").rstrip("/"),
        "key": e.get("EMBED_API_KEY", ""),
        "model": e.get("EMBED_MODEL", "text-embedding-bge-m3"),
    }


def embed(texts: list[str], cfg: dict, client: httpx.Client, retries: int = 5) -> list[list[float]]:
    headers = {"Authorization": f"Bearer {cfg['key']}"} if cfg["key"] else {}
    delay = 2.0
    err = ""
    for attempt in range(retries + 1):
        try:
            r = client.post(f"{cfg['base']}/embeddings", headers=headers,
                            json={"model": cfg["model"], "input": texts})
        except httpx.HTTPError as e:
            err = f"{type(e).__name__}: {e}"
        else:
            if r.status_code == 200:
                data = sorted(r.json()["data"], key=lambda d: d.get("index", 0))
                vecs = [d["embedding"] for d in data]
                want = cfg.get("dims", DIM)
                if len(vecs) != len(texts) or any(len(v) != want for v in vecs):
                    raise RuntimeError(f"bad embedding response: {len(vecs)} vectors, "
                                       f"dims {sorted({len(v) for v in vecs})}, want {want}")
                return vecs
            body = r.text[:300]
            if r.status_code == 402 or (r.status_code == 429 and any(w in body.lower() for w in NO_CREDIT_WORDS)):
                raise NoCredit(f"HTTP {r.status_code}: {body}")
            if r.status_code in (401, 403):
                raise RuntimeError(f"HTTP {r.status_code} (check EMBED_API_KEY): {body}")
            if r.status_code not in (408, 409, 429) and r.status_code < 500:
                raise RuntimeError(f"HTTP {r.status_code}: {body}")
            err = f"HTTP {r.status_code}: {body}"
            ra = r.headers.get("retry-after")
            if ra and ra.isdigit():
                delay = max(delay, float(ra))
        if attempt == retries:
            break
        print(f"  retry in {delay:.0f}s ({err[:120]})", file=sys.stderr)
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError(f"giving up after {retries + 1} tries: {err}")


def to_vector(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


def md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def pending_sql(field: str, works: list[str], categories: list[str], like_model: str | None = None) -> tuple[str, list]:
    """Segments whose `field` text has no embedding for this model, or a stale one. With
    like_model, only segments that already have a current `field` embedding from that model, so two
    models are compared on exactly the same texts."""
    assert field in FIELDS
    where = [f"coalesce(s.{field}, '') <> ''",
             f"""not exists (select 1 from kg.embeddings e where e.ref = s.ref and e.model = %(model)s
                 and e.field = %(field)s and e.content_hash = md5(s.{field}))"""]
    args: dict = {}
    if like_model:
        where.append(f"""exists (select 1 from kg.embeddings l where l.ref = s.ref and l.model = %(like)s
                         and l.field = %(field)s and l.content_hash = md5(s.{field}))""")
        args["like"] = like_model
    if works or categories:
        where.append("(s.work = any(%(works)s) or w.categories[1] = any(%(cats)s))")
        args.update(works=works, cats=categories)
    sql = f"""from kg.segments s join kg.works w on w.title = s.work where {' and '.join(where)}"""
    return sql, [args]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--database-url")
    ap.add_argument("--embedder", default="bge", help="bge (default), meivin, meivin-first, meivin-int8, meivin-query")
    ap.add_argument("--field", choices=FIELDS, default="en")
    ap.add_argument("--work", action="append", default=[], help="limit to these works (repeatable)")
    ap.add_argument("--category", action="append", default=[], help="limit to top categories, e.g. Halakhah")
    ap.add_argument("--like-model", help="only segments this other embedder/model already has (same field)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-chars", type=int, help="override the http embedder's input cut (default 6000)")
    ap.add_argument("--limit", type=int, help="stop after N segments")
    ap.add_argument("--label", help="name for the run log")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    from chavruta import embedders, runs
    spec = embedders.get(a.embedder)
    if a.max_chars:
        spec.max_chars = a.max_chars
    like = embedders.get(a.like_model).model if a.like_model else None
    import psycopg
    frm, (args,) = pending_sql(a.field, a.work, a.category, like)
    args.update(model=spec.model, field=a.field)
    cut = spec.max_chars or 10**9
    with psycopg.connect(config.database_url(a.database_url)) as conn:
        total, chars = conn.execute(f"select count(*), coalesce(sum(least(length(s.{a.field}), %(mc)s)), 0) {frm}",
                                    {**args, "mc": cut}).fetchone()
        todo = min(total, a.limit) if a.limit else total
        print(f"{total} segments need '{a.field}' embeddings with {spec.model} ({spec.backend}, {spec.dims}-d, "
              f"input {spec.max_input()}, {spec.chunking}) (~{chars:,} chars); doing {todo}")
        if a.dry_run:
            have = conn.execute("select field, count(*) from kg.embeddings where model = %s group by 1 order by 1",
                                [spec.model]).fetchall()
            print("  already embedded with this model: " + (", ".join(f"{f} {n:,}" for f, n in have) or "none"))
            for cat, n, c in conn.execute(
                    f"select w.categories[1], count(*), coalesce(sum(least(length(s.{a.field}), %(mc)s)), 0) {frm} "
                    "group by 1 order by 2 desc", {**args, "mc": cut}).fetchall():
                print(f"  pending {cat}: {n:,} segments, ~{c:,} chars")
            return 0
        if not todo:
            return 0
        if spec.backend == "http" and not settings()["key"]:
            print("EMBED_API_KEY is not set (add it to .env)", file=sys.stderr)
            return 1
        embedder = embedders.make(spec)
        embedders.register(conn, spec)
        conn.commit()
        done = 0
        status = "done"
        t0 = time.time()
        while done < todo:
            n = min(a.batch_size, todo - done)
            rows = conn.execute(
                f"select s.ref, s.{a.field} {frm} order by w.is_seed desc, s.work, s.ord limit %(n)s",
                {**args, "n": n}).fetchall()
            if not rows:
                break
            try:
                vecs = embedder.embed([t for _, t in rows])
            except NoCredit as e:
                print(f"no credit on the embeddings endpoint; stopping after {done} this run. "
                      f"Re-run later to resume: {e}", file=sys.stderr)
                status = "no-credit"
                break
            except RuntimeError as e:
                print(f"embedding failed after {done} this run: {e}", file=sys.stderr)
                status = f"failed: {e}"
                break
            with conn.cursor() as cur:
                cur.executemany(
                    """insert into kg.embeddings (ref, model, field, content_hash, embedding)
                       values (%s, %s, %s, %s, %s::vector)
                       on conflict (ref, model, field) do update
                         set content_hash = excluded.content_hash, embedding = excluded.embedding,
                             embedded_at = now()""",
                    [(ref, spec.model, a.field, md5(text), to_vector(v)) for (ref, text), v in zip(rows, vecs)],
                )
            conn.commit()
            done += len(rows)
            if done % (a.batch_size * 20) == 0 or done == todo:
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  {done}/{todo}  ({rate:.1f}/s, ~{(todo - done) / max(rate, 1e-6) / 60:.0f} min left)")
        seconds = round(time.time() - t0, 1)
        results = {"status": status, "embedded": done, "pending_before": total, "seconds": seconds,
                   "field": a.field, "like_model": like, **({"chunking": embedder.stats} if hasattr(embedder, "stats") else {})}
        path = runs.save(conn, "embed", results, label=a.label or f"{spec.alias}-{a.field}", models=[spec.model],
                         params=vars(a))
    print(f"embedded {done} in {seconds}s; run log {path.relative_to(config.REPO) if path.is_relative_to(config.REPO) else path}")
    return {"done": 0, "no-credit": 2}.get(status, 1)


if __name__ == "__main__":
    sys.exit(main())
