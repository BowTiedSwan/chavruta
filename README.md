# chavruta

A Talmudic reasoning knowledge graph, retrieval benchmark, and read-only MCP server built on
the public Sefaria export.

## What this is for

Sefaria's export gives you a citation graph — it tells you that Rashi comments on a line of
Gemara, or that *ein mishpat* links Berakhot 2a to Mishneh Torah — but not what anyone is
arguing, which question a sage is answering, how a claim is derived, or where authorities
disagree. **chavruta** adds that missing argument and ontological layer on top of Sefaria's
texts and links:

- **Typed sugya structure**: splits passages into sugyot and maps each move (Mishnah, baraita,
  verse, statement, question, challenge, answer, support, refutation, resolution, *teiku*,
  story) with speaker, era, transmission chain, and exact Aramaic / literal-English quotes
  verified in code against the corpus before anything enters the graph.
- **Disputes, derivations, and concepts**: tracks *machlokot* (genuine disputes vs.
  reconciled by distinction / *ukimta*), hermeneutical derivations (*kal vachomer*, *gezeirah
  shavah*, *binyan av*, *hekesh*, *sevara*, *ukimta*), and a normalized concept/topic
  hierarchy across sugyot.
- **Grounded retrieval and evals**: combines Postgres full-text/trigram search, bilingual
  vector search (English and Hebrew/Aramaic ranked separately and fused), and reproducible
  retrieval benchmarks against Sefaria's own *ein mishpat* and *mesorat hashas* links.

## What it is useful for

- **Sugya study and argument inspection**: inspect a passage's back-and-forth as a structured
  graph — who challenges whom, why an answer is rejected or narrowed, and which codifications
  attach to each move.
- **Tracing Gemara to halakha**: follow a Talmudic passage to Mishneh Torah, Shulchan Arukh,
  Tur, and SMaG via *ein mishpat* links and bilingual semantic similarity (for unlinked
  parallels), while stopping short of issuing halakhic rulings (*psak*).
- **Cross-sugya inquiry**: query an authority's positions across passages, find where a
  halakhic concept or hermeneutical method recurs, and traverse multi-hop citation + argument
  neighbourhoods.
- **Verified context layer for AI agents**: expose texts, per-segment licenses, verified
  quotes, typed claims, and disputes over MCP or REST so downstream agents reason over
  grounded provenance rather than unverified summaries (a schema that also transfers to
  legal precedent, policy, or scientific literature).
- **Evaluating Judaic retrieval models**: benchmark general multilingual embeddings
  (`bge-m3`) against Hebrew/Aramaic-specialized models (`Meivin-Embed-0.1`) on real rabbinic
  cross-reference tasks.

## Lineage

Patterns are taken from three earlier repos:

- **nnn-mcp**: the `kg.*` read model. Postgres is derived and disposable, the loader rebuilds
  it in one transaction, edges carry an `origin`, aliases + trigram search resolve names,
  and every load is recorded in `kg.dataset_versions`.
- **morpheus-comms**: Postgres 16 + `pg_trgm` + `pgvector` in one compose file, migrations run
  on first boot, generated `tsvector` columns, resumable embedding, and the MCP/REST server.
- **[galt-agent-pi](https://github.com/BowTiedSwan/galt-agent-pi)**: the deterministic
  multi-stage extraction pipeline with schema-validated `submit_analysis` calls and code-level
  verification, adapted here for Talmudic reasoning (`chavruta.agent` → `kg.claims`).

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
chavruta/embedders.py        embedding models (bge-m3 over HTTP, Meivin over local ONNX) and their specs
chavruta/runs.py             run log: manifest + results per run in runs/, list and compare
chavruta/eval/ground_truth.py   ein mishpat / mesorat hashas eval sets from the loaded edges
chavruta/eval/retrieval.py   fts / vector / rrf scored on those sets
chavruta/eval/extraction.py  extraction eval against hand-mapped gold sugyot + inter-annotator agreement
eval/gold/                   hand-mapped Berakhot Ch. 1 gold sugyot for extraction eval
chavruta/server/             MCP server: app (transport, auth, REST shim), queries, graph
chavruta/agent/              chavruta pipeline: contracts, LLM client, prompts, split, verify, pipeline, CLI
chavruta/terms.py            concept normalization and topic hierarchy -> content/terms.json
chavruta/claims.py           content/sugyot -> sugya/dispute/term/authority nodes, claims, edges
chavruta/topics.py           Sefaria curated topic ontology -> content/topics.json -> topic: nodes/edges
content/sugyot/              pipeline output, one JSON trace per passage, reviewed by hand
content/topics.json          curated Sefaria topics snapshot + term/authority mappings (reviewed by hand)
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

## Results so far (bge-m3, Sefaria export of 2026-10-01)

Eval sets come from Sefaria's own links, so nothing is hand-labelled. hit@10: share of queries
with a correct target in the top 10. MRR@10: how high the first correct target ranks.

**ein mishpat** (749 Gemara segments → their codification; candidates: Halakhah works)

| method | hit@1 | hit@10 | recall@10 | MRR@10 | Tur recall@10 |
|---|---|---|---|---|---|
| keyword | 0.08 | 0.43 | 0.14 | 0.18 | 0.03 |
| vector, English → English | 0.50 | 0.79 | 0.32 | 0.59 | 0.03 |
| keyword ×0.3 + vector (RRF) | 0.46 | 0.81 | 0.33 | 0.57 | 0.04 |
| vector, English → English + Hebrew | 0.50 | 0.79 | 0.33 | 0.59 | 0.05 |
| vector, Aramaic → Hebrew | 0.44 | 0.69 | 0.35 | 0.52 | 0.31 |
| both languages, rankings fused (RRF) | **0.51** | **0.82** | 0.36 | **0.60** | 0.10 |
| **both languages, eligibility-normalized RRF (`fuse_norm`)** | 0.50 | 0.77 | **0.41** | 0.59 | **0.38** |

**mesorat hashas** (798 Gemara segments → parallels; candidates: Talmud, Mishnah, Tosefta, Midrash)

| method | hit@1 | hit@10 | recall@10 | MRR@10 |
|---|---|---|---|---|
| keyword | 0.04 | 0.26 | 0.19 | 0.10 |
| vector, English → English | 0.31 | 0.59 | 0.47 | 0.40 |
| keyword + vector (RRF) | 0.26 | 0.59 | 0.45 | 0.37 |
| **both languages, eligibility-normalized RRF (`fuse_norm`)** | **0.32** | **0.62** | **0.49** | **0.42** |

What this decided:
- Vector search is the default. Keyword fusion never improved MRR (same finding as the
  morpheus-comms Slack benchmark).
- bge-m3 barely matches English queries to rabbinic Hebrew (Tur 3% → 5%), but Aramaic →
  Hebrew reaches Tur at 31%. The two languages are complementary, so similarity search runs
  one ranking per language and merges them (`--fuse` in the eval, `similar_passages` in
  the server) instead of relying on one cross-lingual index.
- Plain RRF dilutes single-language works: on *ein mishpat*, Tur dropped from `0.31` to `0.10`
  (no English vector); on *mesorat hashas*, tractates without Hebrew vectors collapsed plain
  fusion to MRR `0.17`. Dividing each candidate's fused score by the number of lists it has an
  embedding for (`fuse_norm`, also used in `similar_passages`) fixes both: Tur jumps to `0.38`
  (ein mishpat overall `recall@20`: `0.47` → `0.50`) and *mesorat hashas* beats English-only on
  every metric (`hit@10`: `0.59` → `0.62`, `MRR@10`: `0.40` → `0.42`), with a small hit@10/MRR
  tradeoff on bilingual codes (`0.82` → `0.77` / `0.60` → `0.59`).
- Sefer Mitzvot Gadol stays low (`0.09` with `fuse_norm`): its segments average 6,400 characters
  and are cut at 6,000 before embedding. Chunking long segments (the morpheus-comms 90-word
  finding) is the next retrieval fix.

## Experiment: Meivin-Embed-0.1 for Hebrew/Aramaic

So far one model embeds both languages: bge-m3 through mordiem, on `en` and on `he_plain`.
[Meivin-Embed-0.1](https://huggingface.co/ArieLLL123/Meivin-Embed-0.1) is trained for retrieval
in Hebrew and Jewish Aramaic (Bavli, Yerushalmi, Biblical). It is 256-d, runs locally through
ONNX, and has no English, so it is tested on `he_plain` against bge-m3 on the same segments.

- **Model ids encode everything that changes the vectors.** One example is
  `meivin-embed-0.1-fp32-t256-mean`. The full spec (repository revision, ONNX file, token limit,
  chunking, `[PASSAGE]`/`[QUERY]` role, license) is stored in `kg.embedding_models`.
  Migration 004 lets 1024-d and 256-d vectors sit in the same table.
- **Long texts.** Meivin reads at most 256 tokens; bge-m3 got 6000 characters. Long segments
  (Tur, SMaG) are cut into 256-token windows and the window vectors averaged (`meivin`);
  `meivin-first` keeps only the first window, so the effect of chunking can be measured.
- **Every run is logged** in `runs/` with the git commit, packages, dataset version, eval file
  checksums, embedding model specs and parameters. Compare runs with `python -m chavruta.runs
  compare`.
- **License.** Meivin is under the Meivin Non-Commercial License 1.0: no use in a profit-seeking
  system without the author's written permission, with attribution required (Ariel Daniely —
  Judaic Semantic Embedding project, Otzaria). The William Davidson texts (CC-BY-NC) already
  put the demo corpus under the same kind of restriction.

```bash
# 0. once: request access on the model page (the author approves manually), then log in
.venv/bin/pip install -e '.[dev,meivin]'
.venv/bin/hf auth login
.venv/bin/python -m chavruta.migrate                      # 004: several embedding models

# 1. logged baseline, same configs as the earlier bge-m3 results (exact search: should reproduce them)
.venv/bin/python -m chavruta.eval.retrieval --methods vector --label baseline-bge \
    --vectors en:en he_plain:he_plain --fuse en:en he_plain:he_plain

# 2. Meivin on exactly the segments bge-m3 has (dry run first: count and size)
.venv/bin/python -m chavruta.embed --embedder meivin --field he_plain --like-model bge --dry-run
.venv/bin/python -m chavruta.embed --embedder meivin --field he_plain --like-model bge
.venv/bin/python -m chavruta.embed --embedder meivin-query --field he_plain --like-model bge --work Berakhot   # optional: [QUERY] role for the eval queries

# 3. Meivin alone, Meivin with the query prefix, and English bge + Hebrew Meivin fused
.venv/bin/python -m chavruta.eval.retrieval --methods vector --label meivin \
    --vectors he_plain:he_plain he_plain:he_plain@meivin he_plain@meivin-query:he_plain@meivin \
    --fuse en:en he_plain:he_plain@meivin

# 4. side by side
.venv/bin/python -m chavruta.runs compare baseline-bge meivin
```

Ablations use the same commands with `--embedder meivin-first` or `meivin-int8`; reference them in
eval configs as `he_plain:he_plain@meivin-first`. The agent pipeline does not use embeddings, so the
traces need no rerun; each trace now records its LLM settings, prompt fingerprint and commit, and
each agent batch is logged in `runs/` too.

## Step 3: MCP server

```bash
.venv/bin/pip install -e '.[dev]'            # adds mcp, uvicorn, starlette
.venv/bin/python -m chavruta.server          # http://127.0.0.1:8090/mcp (morpheus-comms uses 8080)
claude mcp add --transport http chavruta http://127.0.0.1:8090/mcp
```

Stateless Streamable HTTP with JSON responses, plus a REST shim (`GET /api/tools`,
`POST /api/tools/{name}`) and `GET /health`, as in morpheus-comms. Without
`CHAVRUTA_MCP_TOKEN` it serves loopback only; with it, every route but `/health` needs
`Authorization: Bearer …`. Every response carries `_meta`: the dataset version and the
attribution line. All tools are read-only.

| Tool | What it does |
|---|---|
| `search` | `vector` (default), `keyword` (Hebrew uses trigram matching) or `hybrid` (keyword weighted 0.3); filter by category or work; falls back to keyword without a key |
| `get_passage` | a segment, amud, siman, commentary unit or range, with `en_literal`, Hebrew, versions and licenses |
| `links` | cross-references grouped by type, with direction and snippets |
| `trace_halakha` | Gemara → Mishneh Torah / Shulchan Arukh / Tur / SMaG via ein mishpat, with the code texts |
| `similar_passages` | passages that read like a ref, linked or not: per-language rankings merged |
| `search_nodes` | works and authorities by name, alias or Hebrew title |
| `passage_graph` | multi-hop neighbourhood (nnn-mcp `buildGraph`): hubs collapsed, best-first truncation |
| `dataset_status` | export, subset, row counts, embedding coverage |

Search defaults to vector because of the eval: on ein mishpat, vector reached MRR@10 0.59
against 0.50 for plain RRF with keyword.

## Step 4: chavruta pipeline

A Python port of galt-agent-pi's pipeline. The orchestrator is code; each model stage returns a
typed object through a `submit_analysis` tool call (forced where the model allows it; Opus 5.5
does not, so the client falls back to `auto` and the prompt requires the tool).

```
ref ─▶ sugya-splitter ─▶ passages (saved in content/plans/<work>.json)
passage ─▶ sugya-mapper ─▶ verify (code) ─▶ dispute-mapper ┐
               ▲ one retry with the errors  inference-auditor ┘─▶ ein mishpat (code) ─▶ synthesis
```

- **Passages are sugyot, not amudim.** The splitter divides the ref into units of argument
  (a sugya may cross the amud line); a ref selects the sugyot that start inside it, and the last
  one may run up to 40 segments past its end. The split is saved per tractate and reused, so a
  rerun gives the same passages, file names and claim ids; only uncovered stretches go to the
  model. `--by-amud` and `--whole` bypass it.

- **Moves**: mishnah, baraita, verse, statement, question, challenge, answer, support,
  refutation, resolution, teiku, story; speaker and era; `responds_to` earlier moves only.
- **Verification (code)**: `quote_aramaic` must appear in that segment's Aramaic (vowels and
  punctuation ignored); `quote_en` must come from `en_literal`, and a quote found only in the
  Steinsaltz gloss is rejected as gloss. Failures go back to the model once with the exact
  errors; moves that still fail are kept, marked `verified: false`, and later stages may cite
  only verified moves.
- **Checks that go back to the model** besides quotes: speakers, position holders and term
  definers must be transliterated (authority ids are built from them); inferences may only be
  attached to moves that derive a point (statement, baraita, challenge, answer, support,
  refutation, resolution) and are checked symbolically in code (`verify_inferences`): `kal_vachomer`
  requires structured `minor_case`/`major_case`/`minor_ruling`/`derived_ruling`/`exceeds_source`
  slots and enforces the *dayo* limit; `gezeirah_shavah` requires a `shared_word` grounded in the
  passage; `binyan_av` requires `common_feature`; `ukimta` requires `distinction`.
- **Codification** is not asked of the model: Sefaria's ein mishpat links (enriched with
  codifier text snippets from `kg.segments`) are attached to the moves in the linked segments
  and passed to `synthesis` so it can summarize how each codifier rules without issuing *psak*.
- **Lenses (`--lens`)**: default is `gemara`. Passing `--lens rashi`, `--lens tosafot`, or
  `--lens rambam` feeds the linked commentary/code segments alongside the Gemara, verifies quotes
  against both, and writes `<slug>.<lens>.json` so multiple readings of the same sugya coexist
  in the graph and can be diffed.

```bash
# .env: LLM_BASE_URL, LLM_MODEL, LLM_API_KEY (any OpenAI-compatible endpoint with tool calls)
.venv/bin/pip install -e '.[dev]'                         # adds pydantic
.venv/bin/python -m chavruta.agent --check                 # one tiny call: do tool calls come back?
.venv/bin/python -m chavruta.agent "Berakhot 2a-13a" --split-only  # split, save the plan, stop
.venv/bin/python -m chavruta.agent "Berakhot 2a-13a" --jobs 3   # one trace per sugya (reuses the plan)
.venv/bin/python -m chavruta.agent "Berakhot 2a-13a" --dry-run  # saved sugyot and sizes, no model calls
.venv/bin/python -m chavruta.agent "Berakhot 2a:1-5" --whole --lens rashi  # commentary reading lens
.venv/bin/python -m chavruta.agent "Berakhot 2a" --by-amud --out content/runs/x   # per amud, for comparisons
```

Each trace holds the moves, threads, disputes, terms, inferences, codification, synthesis,
verification report (quote pass rates, uncovered segments), per-stage attempts, unresolved
checks and token usage, and `review.status: "unreviewed"`.

### Into the graph

```bash
.venv/bin/python -m chavruta.terms                # concept clean-up -> content/terms.json (review it)
.venv/bin/python -m chavruta.claims --dry-run     # build and check, write nothing
.venv/bin/python -m chavruta.claims               # replace the chavruta layer (applies migration 003)
```

`chavruta.terms` first merges transliteration variants in code (a spelling key that ignores
hyphens, ch/kh/h, tz/ts, y/i, v/b, doubled letters and a word-final h), then sends the rest to
the model to group same-concept entries and drop non-concepts. Only slugs not yet in
`terms.json` are processed, so rerun it after each batch. The loader applies the map; a slug the
map has ruled on keeps its own id instead of being merged by its Aramaic. A slug listed in
`keep_separate` (split out by a reviewer) is never merged again; hand edits are logged in `manual`.

A second pass gives every concept its canonical Hebrew/Aramaic headword (חצות, not עד חצות) and up
to two broader topics, so concepts from different sugyot meet: `term:chatzot-laila -broader->
term:zmanei-keriat-shema`. Concept nodes are labelled with the Hebrew first ("חצות לילה (chatzot
laila)"), the transliteration stays as an alias, and topic nodes carry `attrs.level = "topic"`.
`node_claims` on a term lists its broader topics and narrower concepts. The run prints how many
sugyot each concept and each topic connects. `--redo-hierarchy` recomputes headwords and topics.

Speakers are normalized at load: aliases ("Reish Lakish" = Rabbi Shimon ben Lakish, "the Sages"
= the Rabbis), joint names ("Rav and Shmuel") become one claim per sage, and transmission chains
("X citing Y", or `in_the_name_of` from pipeline 0.4) keep X as speaker with Y in
`attrs.in_the_name_of`. Disputes whose positions all have one holder are dropped (they are
contradictions); pipeline 0.4 rejects them at generation.

| From the trace | In kg.* |
|---|---|
| the passage | `sugya:<slug>` node holding the full map; `covers` edges to its segments |
| move that challenges / answers / supports / refutes / resolves an earlier move | claim between the two speakers' `authority:` nodes (stam-to-stam left out) |
| dispute with ≥2 positions on verified moves | `dispute:<slug>-dN` node, `in_sugya` edge, a `holds` claim per position, plus `disputes_genuinely` or `reconciled_by_distinction` edges between holding authorities |
| inference | `ref:<segment> -derived_via-> term:<method>` (kal-vachomer, ukimta, sevara…) with structured middot fields in `attrs` |
| term of kind concept | `sugya -uses_term-> term:<slug>`, via `content/terms.json` (variants merged, non-concepts dropped); plus `authority -defines-> term:<slug>` when attributed (`defined_by` or non-gemara lens); argument formulas stay in the sugya node |

Claim ids are deterministic (`claim:berakhot-2a-6-14-m3-challenges-m1`; non-gemara lenses add
`-lens-<lens>`). Each segment may belong to at most one trace per lens; overlapping traces in the
same lens fail the load. Quotes are re-checked
against the loaded text: a move marked verified that no longer matches fails the load; moves
that never verified are skipped. `python -m chavruta.load_kg` builds the same layer, so a full
reload keeps it.

Review by editing the JSON: `"review": {"status": "reviewed", "reviewer": "…", "reviewed_at":
"2026-10-14T12:00:00Z"}` promotes the trace (confidence high, edges origin `reviewed`,
append-only from then on, and the agent will not overwrite the file); `"status": "rejected"`
leaves it out; `"rejected": true` on a move leaves that move out.

MCP tools added: `sugya_map(ref, lens=…)` (the analysis covering a passage, optionally filtered by
lens), `compare_lenses(ref)` (diff summaries, disputes, inferences, and concept definitions across
readings), and `node_claims(node_id)` (what an authority, term or dispute takes part in across
sugyot, including per-authority term definitions). `search_nodes` finds them, and `passage_graph`
accepts `sugya:`, `dispute:` and `term:` roots (and expands hubs across all node prefixes).

### Extraction eval

Ten Berakhot Chapter 1 sugyot (69 segments, covering Mishnah disputes, *kal vachomer*, *gezeirah
shavah*, *ukimta*, and zero-dispute/aggadic passages) live in `eval/gold/` (`status: "draft"`
until human-reviewed). `chavruta.eval.extraction` scores trace directories against the gold set,
re-runs symbolic `verify_inferences` checks, logs results to `runs/`, and supports pairwise
inter-annotator agreement (`--iaa DIR_A DIR_B`).

```bash
.venv/bin/python -m chavruta.eval.extraction --check-gold
.venv/bin/python -m chavruta.eval.extraction --label opus-v03-baseline
.venv/bin/python -m chavruta.eval.extraction --traces content/runs/gold-v05 --label gpt6-v05
.venv/bin/python -m chavruta.runs compare opus-v03-baseline gpt6-v05
```

| run | model / pipeline | quote | symbolic middot | move F1 (R) | speaker F1 (R) | dispute F1 (st) | formal middot R | concepts R | tokens (in / out) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `opus-v03-baseline` | `claude-opus-5-5` / `0.3.0` | 1.000 | 0.780 | 0.761 (0.814) | 0.674 (0.721) | 0.471 (1.000) | 0.800 | 0.640 | 248k / 81k |
| `gpt6-v05` | `gpt-6-astra` / `0.5.0` | 1.000 | **1.000** | 0.563 (0.756) | 0.571 (**0.767**) | 0.429 (1.000) | 0.800 | **0.840** | 188k / 32k |

Pipeline `0.5.0` lifts symbolic middot verification from 0.78 to 1.00, lifts concept recall from
0.64 to 0.84, and eliminates false-positive single-holder disputes on all 4 zero-dispute sugyot;
`gpt-6-astra` splits passages more finely (145 predicted moves vs. 86 gold / 98 Opus), lowering
move precision while improving speaker and inference recall at 60% fewer output tokens.

### Sefaria curated topic ontology

```bash
.venv/bin/python -m chavruta.topics              # fetch (cached), write content/topics.json, load
.venv/bin/python -m chavruta.topics --from-file  # offline reload from content/topics.json
```

Imports Sefaria's curated topic graph (Aspaklaria, Sefaria, Sefaria Learning Team, Sefer HaAggadah;
user-sheet links `sefaria-users` / `is_sheet` excluded) as a separate `sefaria_topics` layer
(migration `005_topics.sql`):

- `ref:<segment> -about-> topic:<slug>` with `data_source` attribution (`2,209` edges across Berakhot Ch. 1).
- `topic:<child> -is_a->` (`636`) and `-displays_under->` (`360`) hierarchy edges (`615` topic nodes, `3,066` aliases).
- `term:<slug> -maps_to_topic-> topic:<slug>` (`79` matched concepts, disambiguated via sugya co-occurrence for homonyms like *avel* / mourning).
- `authority:<slug> -same_as-> topic:<slug>` (`62` matched sages and commentators — including Rashi, Tosafot, Rambam, Tur, Shulchan Aruch, and Talmudic figures — carrying biographical descriptions and Sefaria URLs).

`search_nodes(type="topic")`, `links()` (`about` with `data_source`), `node_claims()` (topic hierarchy, linked terms/authorities, authority biographies), and `passage_graph("topic:…")` all read this layer directly, and `chavruta.load_kg` reloads it offline from `content/topics.json`.

## Next

1. Human-review the 10 draft gold sugyot in `eval/gold/` (and add a second annotator pass with
   `--iaa`), plus review `ambiguous_terms` / `ambiguous_authorities` in `content/topics.json`.
2. Run the `Meivin-Embed-0.1` Hebrew/Aramaic embedding benchmark once HuggingFace access is approved,
   and chunk long `SMaG` segments (>6,000 chars) in `HttpEmbedder`.
3. Front end (trimmed mor-archive-fe): search, text reader with links, sugya graph viewer, and
   chavruta chat over this MCP server.
