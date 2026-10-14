# chavruta

A Sefaria corpus, knowledge graph and (later) argument-analysis agent. Step 1 is here: the
graph schema and a loader that pulls a subset of the public Sefaria export into Postgres.

Patterns are taken from three earlier repos:

- **nnn-mcp**: the `kg.*` read model. Postgres is derived and disposable, the loader rebuilds
  it in one transaction, edges carry an `origin`, aliases + trigram search resolve names,
  and every load is recorded in `kg.dataset_versions`.
- **morpheus-comms**: Postgres 16 + pg_trgm + pgvector in one compose file, migrations run
  on first boot, generated `tsvector` columns, resumable embedding (next step).
- **galt-agent-pi**: the typed extraction pipeline that will fill `kg.claims` (later step).

## Quick start

```bash
cp .env.example .env            # set POSTGRES_PASSWORD
bash scripts/up.sh              # all of the below in one go (Docker Desktop must be running)

docker compose up -d            # pgvector/pgvector:pg16 on 127.0.0.1:5434, schema applied on first boot
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'

.venv/bin/python -m chavruta.load_kg --dry-run          # build everything, write nothing
.venv/bin/python -m chavruta.load_kg                     # load (about 45 s with a warm cache)
.venv/bin/python -m chavruta.eval.ground_truth           # eval sets -> eval/data/*.jsonl
.venv/bin/pytest                                         # unit tests; DB tests need TEST_DATABASE_URL
```

The first run downloads books.json (22 MB), the 13 link CSVs (520 MB) and about 500 version
files into `.cache/sefaria/`. Later runs read the cache; `--refresh` ignores it.

## What the Berakhot subset loads

`subsets/berakhot.json` (Sefaria export of 2026-10-01, `--license-policy demo`):

| | |
|---|---|
| Seed works (loaded whole) | Berakhot 2,749 segments, Rashi 3,138, Tosafot 501, Mishnah Berakhot 57 |
| Neighbourhood | 238 works, 33,289 segments: only the sections that kept links point into |
| Nodes | 39,734 segments, 2,321 sections, 242 works, 9 authorities |
| Sefaria edges | 10,366: commentary 3,641, ein mishpat 3,040, verse citations 1,611, mesorat hashas 1,527, Yerushalmi parallels 445, mishnah-in-talmud 94 |
| Structure edges | 42,125 (segment → section → work, commentary → base work, work → author) |
| Warnings | 30 (dead refs in Sefaria's links, a few Sifra/Otzar Midrashim node names) |

Neighbourhood rules: ein mishpat links (Mishneh Torah, Shulchan Arukh, Tur, SMaG), mesorat
hashas (Talmudic parallels), related passage (Yerushalmi), and untyped links into Tanakh
books proper (not Tanakh commentaries, which share the `Tanakh` top category).

Eval sets from the same load: **ein mishpat** 749 Gemara segments → 3,039 code targets;
**mesorat hashas** 798 segments → 1,464 parallels.

## Design notes

**Reloads never cost embeddings.** The loader deletes and reinserts every `kg.*` table except
`kg.embeddings`, which is keyed by ref + model and stores the hash of the text it embedded.

**Versions and licenses.** Each version JSON carries its own license; books.json does not.
Candidates are downloaded in the preference order from the subset file. `demo` accepts any
license; `open` keeps only Public Domain, CC0, CC-BY and CC-BY-SA. Foreign-language versions
filed under `English/` (`… [ru]`) and `merged` (no single license) are never used. Under
`open`, Berakhot loads A. Cohen's 1921 English (Public Domain) and the Wikisource Aramaic
(CC-BY-SA) instead of the Davidson edition (CC-BY-NC). When no
single version covers a work (Tur ships one Hebrew version per part), other versions fill
the missing sections only. Every segment records its version and license per language.

**Literal vs gloss.** In the William Davidson English, bold is the literal translation and
plain text is Steinsaltz's explanation. `segments.en_literal` keeps only the bold, so
quotes can be checked against the Gemara rather than the gloss.

**Hebrew search.** `he` keeps vowels; `he_plain` strips vowels, cantillation and parasha
markers for the `simple` tsvector and the trigram index.

**Edges.** Sefaria links are undirected upstream; here they point from the seed corpus
outward (and from commentary to base text between seeds). Ranges expand to up to 20
segments; longer ranges attach to the first segment with `attrs.truncated_to_first`.
Siman- or mitzvah-level refs (Tur, SMaG) attach to section nodes, and `nodes.degree` is
computed at load time for hub collapsing. SMaG Positive Commandments 27 already has 178
links in this subset.

**Load safety.** One transaction. Reviewed claims are append-only (`--allow-history-loss` to
override). Foreign keys are checked before commit and row counts are verified, so a broken
load rolls back and the previous one stays live.

## Layout

```
db/migrations/001_kg.sql     schema: works, versions, segments, nodes, node_aliases, claims, edges, embeddings
subsets/berakhot.json        seed works, neighbourhood rules, version preferences per policy
chavruta/sefaria/            export client + cache, refs, schema walking, text cleaning, version choice
chavruta/subset.py           link selection and needed sections
chavruta/build.py            every row built in memory, warnings aggregated
chavruta/load_kg.py          CLI + the one-transaction write
chavruta/migrate.py          applies db/migrations/*.sql not yet recorded
chavruta/embed.py            resumable, hash-checked embeddings into kg.embeddings
chavruta/eval/ground_truth.py   ein mishpat / mesorat hashas eval sets from the loaded edges
chavruta/eval/retrieval.py   fts / vector / rrf scored on those sets
tests/fake_embeddings.py     lexical stand-in for an /embeddings endpoint (tests only)
```

## Step 2: embeddings and retrieval eval

Add `EMBED_API_KEY=` to `.env` (mordiem by default; any OpenAI-compatible endpoint with a
1024-d model works via `EMBED_BASE_URL` / `EMBED_MODEL`), then:

```bash
.venv/bin/python -m chavruta.migrate                 # existing databases: adds migration 002
.venv/bin/python -m chavruta.embed --dry-run         # 33,428 English segments, ~3.8M tokens
.venv/bin/python -m chavruta.embed --work Berakhot --category Halakhah   # just what ein mishpat needs
.venv/bin/python -m chavruta.embed                   # everything else; resumable, exit 2 = out of credit
.venv/bin/python -m chavruta.eval.retrieval          # fts / vector / rrf on both eval sets (~6 min)
```

Embedding is resumable and hash-checked: re-running skips segments whose text is unchanged,
and a reload of `kg.*` never discards vectors. `--field he_plain` embeds the Hebrew/Aramaic
into the same space (bge-m3 is multilingual) as a separate field.

The eval scopes each task the way a user would: ein mishpat searches Halakhah works only;
mesorat hashas searches Talmud, Mishnah, Tosefta and Midrash base texts, excluding the
query's own amud. Vector search is exact (index scan disabled) so filters cannot starve
the candidate list. Results land in `eval/results/`.

## Next

1. MCP server (FastMCP + REST shim, from morpheus-comms): `hybrid_search`, `get_segment`,
   `get_passage`, `search_nodes`, `passage_graph` (nnn-mcp `buildGraph`: hub collapsing,
   deterministic truncation), every response stamped with the dataset version and licenses.
2. The chavruta pipeline writing reviewed claims to `content/`.
3. Front end (trimmed mor-archive-fe): search, text reader with links, chavruta chat.
