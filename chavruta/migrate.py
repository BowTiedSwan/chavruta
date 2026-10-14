"""Apply db/migrations/*.sql that have not run yet.

    python -m chavruta.migrate [--database-url URL]

Docker runs every migration on a fresh volume (initdb); this catches up existing
databases. Applied files are recorded in public.chavruta_migrations. A database whose
kg schema predates the table is baselined at 001.
"""

from __future__ import annotations

import argparse
import sys

import psycopg

from chavruta import config

MIGRATIONS = config.REPO / "db" / "migrations"


def migrate(conn) -> list[str]:
    conn.execute("create table if not exists public.chavruta_migrations "
                 "(name text primary key, applied_at timestamptz not null default now())")
    done = {r[0] for r in conn.execute("select name from public.chavruta_migrations")}
    files = sorted(MIGRATIONS.glob("*.sql"))
    if not done:
        has_kg = conn.execute("select exists (select 1 from information_schema.tables "
                              "where table_schema = 'kg' and table_name = 'works')").fetchone()[0]
        if has_kg:  # created by docker initdb: every file present at first boot has run
            pk = conn.execute("""select string_agg(a.attname, ',' order by a.attname)
                                 from pg_index i join pg_attribute a
                                   on a.attrelid = i.indrelid and a.attnum = any(i.indkey)
                                 where i.indrelid = 'kg.embeddings'::regclass and i.indisprimary""").fetchone()[0]
            baseline = [f.name for f in files if f.name.startswith("001")]
            if pk == "field,model,ref":
                baseline += [f.name for f in files if f.name.startswith("002")]
            for name in baseline:
                conn.execute("insert into public.chavruta_migrations (name) values (%s)", [name])
            done |= set(baseline)
    applied = []
    for f in files:
        if f.name in done:
            continue
        with conn.transaction():
            conn.execute(f.read_text())
            conn.execute("insert into public.chavruta_migrations (name) values (%s)", [f.name])
        applied.append(f.name)
    return applied


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--database-url")
    a = ap.parse_args(argv)
    with psycopg.connect(config.database_url(a.database_url), autocommit=True) as conn:
        applied = migrate(conn)
    print("migrations applied: " + (", ".join(applied) if applied else "none (up to date)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
