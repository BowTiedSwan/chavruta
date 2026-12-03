"""Load the Chavruta knowledge graph from the Sefaria export into Postgres.

    python -m chavruta.load_kg --subset subsets/berakhot.json [--license-policy demo|open]
                               [--dry-run] [--report report.json] [--refresh]
                               [--allow-history-loss] [--content DIR | --no-claims]
                               [--database-url URL]

One transaction (the nnn-mcp load-kg pattern): check that no reviewed claim would
disappear, delete every kg.* table except kg.embeddings, insert with COPY, verify row
counts, record a kg.dataset_versions row. Any failure rolls back and the previous load
stays live. Chavruta traces in content/sugyot are built into claims in the same load
(see chavruta.claims), so a reload keeps them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from psycopg.types.json import Jsonb

from chavruta import config
from chavruta.build import Rows, build
from chavruta.sefaria.export import Export
from chavruta.subset import Subset

LOADER_VERSION = "0.1.0"

# insert order (parents first); deletes run in reverse. kg.embeddings is never touched.
TABLES: list[tuple[str, list[str]]] = [
    ("works", ["title", "he_title", "categories", "is_seed", "complex", "base_titles", "era", "comp_date", "attrs"]),
    ("versions", ["work", "lang", "version_title", "role", "license", "source_url", "actual_language", "segments"]),
    ("segments", ["ref", "work", "section", "ord", "en", "en_literal", "he", "he_plain",
                  "en_version", "en_license", "he_version", "he_license"]),
    ("nodes", ["id", "type", "label", "work", "degree", "attrs"]),
    ("node_aliases", ["node_id", "alias", "lang"]),
    ("claims", ["id", "subject_id", "predicate", "object_id", "sources", "quote", "confidence", "extracted_by",
                "reviewed_by", "reviewed_at", "notes", "attrs"]),
    ("edges", ["subject_id", "predicate", "object_id", "origin", "claim_id", "attrs"]),
]
JSON_COLS = {"attrs"}


def _value(col: str, v):
    return Jsonb(v) if col in JSON_COLS and v is not None else v


def write(conn, rows: Rows, meta: dict, allow_history_loss: bool = False) -> None:
    counts = rows.counts()
    with conn.transaction():
        conn.execute("set constraints all deferred")

        if not allow_history_loss:
            prev = {r[0] for r in conn.execute("select id from kg.claims where reviewed_at is not null")}
            nxt = {c["id"] for c in rows.claims if c.get("reviewed_at")}
            lost = sorted(prev - nxt)
            if lost:
                raise RuntimeError(
                    f"append-only violation: {len(lost)} reviewed claim(s) would disappear, e.g. {lost[0]}. "
                    "Re-run with --allow-history-loss only after confirming the change is intended.")

        for table, _ in reversed(TABLES):
            conn.execute(f"delete from kg.{table}")
        for table, cols in TABLES:
            data = getattr(rows, table)
            if not data:
                continue
            with conn.cursor().copy(f"copy kg.{table} ({', '.join(cols)}) from stdin") as cp:
                for r in data:
                    cp.write_row([_value(c, r.get(c)) for c in cols])

        # Check the deferred foreign keys now, inside the block, so a dangling ref rolls back
        # here even when the caller's connection turned this block into a savepoint.
        conn.execute("set constraints all immediate")

        got = {t: conn.execute(f"select count(*) from kg.{t}").fetchone()[0] for t, _ in TABLES}
        bad = {t: (got[t], counts[t]) for t in got if got[t] != counts[t]}
        if bad:
            raise RuntimeError(f"row counts differ after insert (got, expected): {bad}")

        conn.execute(
            """insert into kg.dataset_versions
               (subset, export, config, license_policy, row_counts, warnings, licenses, loader_version)
               values (%s, %s, %s, %s, %s, %s, %s, %s)""",
            [meta["subset"], Jsonb(meta["export"]), Jsonb(meta["config"]), meta["license_policy"],
             Jsonb(counts), Jsonb(rows.warnings), Jsonb(rows.licenses), LOADER_VERSION],
        )


def add_claims(rows: Rows, content: Path | None = None) -> None:
    """Append the chavruta layer built from content/sugyot (raises on stale or bad traces)."""
    from chavruta.claims import DEFAULT_CONTENT, build_claims, load_term_map, read_traces
    content = content or DEFAULT_CONTENT
    traces = read_traces(content)
    if not traces:
        return
    cr = build_claims(traces, {s["ref"]: s for s in rows.segments}, {n["id"] for n in rows.nodes},
                      load_term_map(content))
    for t in ("nodes", "node_aliases", "claims", "edges"):
        getattr(rows, t).extend(getattr(cr, t))
    rows.warnings.extend(cr.warnings.rows())
    rows.stats["chavruta"] = dict(cr.stats)


def add_topics(rows: Rows, topics_file: Path | None = None) -> None:
    """Append the Sefaria curated topic ontology layer from content/topics.json (offline)."""
    from chavruta.topics import DEFAULT_TOPICS_FILE, build_topics, read_snapshot
    snap = read_snapshot(topics_file or DEFAULT_TOPICS_FILE)
    if not snap:
        return
    tr = build_topics(snap, {n["id"] for n in rows.nodes})
    for t in ("nodes", "node_aliases", "edges"):
        getattr(rows, t).extend(getattr(tr, t))
    rows.stats["sefaria_topics"] = dict(tr.stats)


def summarize(rows: Rows) -> str:
    s = rows.stats
    lines = ["", "rows: " + ", ".join(f"{k} {v}" for k, v in rows.counts().items())]
    lines.append("nodes by type: " + json.dumps(s.get("nodes_by_type", {})))
    lines.append("edges by origin: " + json.dumps(s.get("edges_by_origin", {})))
    lines.append("Sefaria edges by predicate: " + json.dumps(s.get("sefaria_edges_by_predicate", {})))
    lines.append("links kept by rule: " + json.dumps(s.get("links_kept_by_rule", {})))
    if s.get("chavruta"):
        lines.append("chavruta claims: " + json.dumps(s["chavruta"]))
    if s.get("sefaria_topics"):
        lines.append("sefaria topics: " + json.dumps(s["sefaria_topics"]))
    lines.append("")
    lines.append("seed works:")
    seeds = {w["title"] for w in rows.works if w["is_seed"]}
    for title in sorted(seeds):
        lic = rows.licenses.get(title, {})
        n = s.get("segments_by_work", {}).get(title, 0)
        parts = [f"{lang}: " + " + ".join(f"{v['version']} ({v['license']})" for v in vs) for lang, vs in lic.items()]
        lines.append(f"  {title}: {n} segments | " + " | ".join(parts))
    others = [w["title"] for w in rows.works if not w["is_seed"]]
    lines.append(f"neighbourhood works: {len(others)}, "
                 f"{sum(s.get('segments_by_work', {}).get(t, 0) for t in others)} segments")
    if rows.warnings:
        lines.append("")
        lines.append(f"warnings ({sum(w['count'] for w in rows.warnings)} total):")
        for w in rows.warnings[:12]:
            lines.append(f"  {w['count']:>6}  {w['where']}: {w['issue']}  e.g. {w['examples'][:3]}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--subset", default="subsets/berakhot.json")
    ap.add_argument("--license-policy", choices=("demo", "open"), default="demo",
                    help="demo: any license (William Davidson is CC-BY-NC); open: Public Domain/CC0/CC-BY/CC-BY-SA only")
    ap.add_argument("--database-url")
    ap.add_argument("--dry-run", action="store_true", help="build rows and print the summary; no database writes")
    ap.add_argument("--report", help="write stats, warnings and version choices to this JSON file")
    ap.add_argument("--refresh", action="store_true", help="ignore the download cache")
    ap.add_argument("--allow-history-loss", action="store_true")
    ap.add_argument("--content", type=Path, help="chavruta traces to load as claims (default content/sugyot)")
    ap.add_argument("--no-claims", action="store_true", help="load the Sefaria rows only")
    ap.add_argument("--topics-file", type=Path, help="curated Sefaria topics snapshot (default content/topics.json)")
    ap.add_argument("--no-topics", action="store_true", help="skip loading the Sefaria topic ontology layer")
    a = ap.parse_args(argv)

    t0 = time.time()
    subset = Subset.load(a.subset)
    export = Export(config.cache_dir(), refresh=a.refresh)
    rows = build(export, subset, a.license_policy)
    if not a.no_claims:
        add_claims(rows, a.content)
    if not a.no_topics:
        add_topics(rows, a.topics_file)
    print(summarize(rows))
    if a.report:
        Path(a.report).write_text(json.dumps(
            {"counts": rows.counts(), "stats": rows.stats, "warnings": rows.warnings, "licenses": rows.licenses},
            ensure_ascii=False, indent=2))
        print(f"\nreport: {a.report}")
    if a.dry_run:
        print(f"\ndry run, nothing written ({time.time() - t0:.0f}s)")
        return 0

    import psycopg
    meta = {"subset": subset.name, "export": export.record_export(), "config": subset.raw,
            "license_policy": a.license_policy}
    with psycopg.connect(config.database_url(a.database_url)) as conn:
        write(conn, rows, meta, a.allow_history_loss)
    print(f"\nloaded in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
