-- Chavruta knowledge graph read model.
--
-- Postgres is a DERIVED, DISPOSABLE read model (the nnn-mcp pattern). Sources of truth:
--   1. the Sefaria export (texts, schemas, links), recorded per load in kg.dataset_versions;
--   2. content/ in this repo: reviewed chavruta claims (later step).
-- Only `python -m chavruta.load_kg` writes kg.*, in one transaction that deletes and
-- reloads every table EXCEPT kg.embeddings, which is keyed by ref + content hash and
-- survives reloads so embedding spend is never repeated for unchanged text.

create extension if not exists pg_trgm;
create extension if not exists vector;

create schema if not exists kg;

-- One row per successful load. MCP responses get stamped with the latest one.
create table kg.dataset_versions (
  id             bigint generated always as identity primary key,
  loaded_at      timestamptz not null default now(),
  subset         text        not null,          -- subset config name, e.g. 'berakhot'
  export         jsonb       not null,          -- export object generations/updated times, books.json sha256
  config         jsonb       not null,          -- subset config as loaded
  license_policy text        not null,          -- 'demo' (any license) | 'open' (no NC / unknown)
  row_counts     jsonb       not null,
  warnings       jsonb       not null default '[]',
  licenses       jsonb       not null,          -- {work: {en: {version, license}, he: {...}}}
  loader_version text        not null
);

-- Sefaria indexes (books). Seed works are loaded whole; neighbourhood works only in
-- the sections that some kept link points into.
create table kg.works (
  title       text primary key,                 -- Sefaria index title
  he_title    text,
  categories  text[]  not null,
  is_seed     boolean not null,
  complex     boolean not null,                 -- SchemaNode tree (e.g. Tur) vs single jagged array
  base_titles text[]  not null default '{}',    -- for commentaries: the texts they comment on
  era         text,
  comp_date   int[],
  attrs       jsonb   not null default '{}'
);

-- Versions used per work and language: one primary, plus 'fill' versions that supply
-- only sections the primary lacks (Tur ships one Hebrew version per part).
create table kg.versions (
  work            text not null references kg.works(title) deferrable initially deferred,
  lang            text not null check (lang in ('en', 'he')),
  version_title   text not null,
  role            text not null check (role in ('primary', 'fill')),
  license         text,
  source_url      text,
  actual_language text,
  segments        int  not null,
  primary key (work, lang, version_title)
);

-- Text at segment level (the embedding and citation unit).
create table kg.segments (
  ref        text primary key,                  -- Sefaria ref, e.g. 'Berakhot 2a:3'
  work       text not null references kg.works(title) deferrable initially deferred,
  section    text not null,                     -- top-level unit, e.g. 'Berakhot 2a'
  ord        int  not null,                     -- document order within the work
  en         text,                              -- English, HTML and footnotes stripped
  en_literal text,                              -- Davidson-style bold = literal translation only
  he         text,                              -- Hebrew/Aramaic, HTML stripped, vowels kept
  he_plain   text,                              -- vowels, cantillation and markers stripped
  en_version text,                              -- provenance per segment, for attribution
  en_license text,
  he_version text,
  he_license text,
  tsv_en tsvector generated always as (to_tsvector('english', coalesce(en, ''))) stored,
  tsv_he tsvector generated always as (to_tsvector('simple', coalesce(he_plain, ''))) stored
);
create index segments_work_ord on kg.segments (work, ord);
create index segments_section on kg.segments (section);
create index segments_tsv_en on kg.segments using gin (tsv_en);
create index segments_tsv_he on kg.segments using gin (tsv_he);
create index segments_he_trgm on kg.segments using gin (he_plain gin_trgm_ops);

-- Graph nodes. Text nodes use the Sefaria ref as id ('ref:Berakhot 2a:3'); everything
-- else gets a typed slug ('work:Berakhot', 'authority:rashi', later 'dispute:...').
create table kg.nodes (
  id      text primary key check (id ~ '^(work|ref|authority|term|sugya|dispute|ruling):.+$'),
  type    text not null check (type in ('work', 'section', 'segment', 'authority', 'term', 'sugya', 'dispute', 'ruling')),
  label   text not null,
  work    text,                                 -- for section/segment nodes
  degree  int  not null default 0,              -- Sefaria-link degree, computed at load (hub detection)
  attrs   jsonb not null default '{}',
  sources text[] not null default '{}'
);
create index nodes_type on kg.nodes (type);
create index nodes_work on kg.nodes (work);
create index nodes_label_trgm on kg.nodes using gin (lower(label) gin_trgm_ops);

create table kg.node_aliases (
  node_id text not null references kg.nodes(id) on delete cascade deferrable initially deferred,
  alias   text not null,
  lang    text,
  primary key (node_id, alias)
);
create index node_aliases_alias on kg.node_aliases (lower(alias));
create index node_aliases_trgm on kg.node_aliases using gin (lower(alias) gin_trgm_ops);

-- Claims ledger: facts extracted by chavruta, loaded from content/ (later step).
-- Every claim cites at least one ref; the loader fails when a ref does not resolve
-- or a quote does not match the cited segment. Reviewed claims are append-only.
create table kg.claims (
  id           text primary key check (id ~ '^claim:[a-z0-9]+(-[a-z0-9]+)*$'),
  subject_id   text not null references kg.nodes(id) deferrable initially deferred,
  predicate    text not null check (predicate in ('holds', 'disputes', 'challenges', 'answers', 'rules_like', 'derived_via', 'cites', 'defines')),
  object_id    text not null references kg.nodes(id) deferrable initially deferred,
  sources      text[] not null check (cardinality(sources) > 0),
  quote        text,
  confidence   text not null check (confidence in ('high', 'medium', 'low')),
  extracted_by text not null,                   -- model + pipeline version
  reviewed_by  text,
  reviewed_at  timestamptz,
  notes        text
);

-- Every typed edge. origin says where it came from:
--   structure  segment → section → work, commentary → base work, work → author
--   sefaria    the export's links CSVs (undirected upstream; oriented from the seed corpus outward)
--   chavruta   materialized from kg.claims, unreviewed
--   reviewed   materialized from kg.claims, reviewed
create table kg.edges (
  id         bigint generated always as identity primary key,
  subject_id text not null references kg.nodes(id) deferrable initially deferred,
  predicate  text not null,
  object_id  text not null references kg.nodes(id) deferrable initially deferred,
  origin     text not null check (origin in ('structure', 'sefaria', 'chavruta', 'reviewed')),
  claim_id   text references kg.claims(id) deferrable initially deferred,
  attrs      jsonb not null default '{}'
);
create index edges_subject on kg.edges (subject_id);
create index edges_object on kg.edges (object_id);
create index edges_predicate on kg.edges (predicate);
create index edges_origin on kg.edges (origin);

-- Embedding cache. NOT touched by the loader: rows are keyed by ref + model and carry
-- the hash of the text that was embedded, so a reload never forces re-embedding and a
-- changed text is detected by hash mismatch.
create table kg.embeddings (
  ref          text not null,
  model        text not null,
  field        text not null,                  -- which segment column was embedded
  content_hash text not null,                  -- md5 of that column's text
  embedding    vector(1024) not null,
  embedded_at  timestamptz not null default now(),
  primary key (ref, model)
);
create index embeddings_hnsw on kg.embeddings using hnsw (embedding vector_cosine_ops);

-- Fuzzy lookup over node labels and aliases (port of nnn-mcp kg.search_entities).
-- Transliteration variants are the main lookup problem here: "kal vachomer",
-- "qal wa-homer", "קל וחומר" should all land on one node.
create or replace function kg.search_nodes(q text, p_type text default null, p_limit int default 10)
returns table (id text, type text, label text, work text, matched text, score real)
language sql stable
set search_path = kg, public, pg_temp
as $$
  with needle as (select lower(trim(q)) as n),
  hits as (
    select x.id, x.label as matched,
           greatest(similarity(lower(x.label), n.n),
                    case when lower(x.id) = n.n then 1.0 else 0 end,
                    case when lower(x.label) like n.n || '%' then 0.9 else 0 end) as score
    from nodes x, needle n
    where x.type not in ('segment', 'section')
      and (lower(x.label) % n.n or lower(x.label) like '%' || n.n || '%' or lower(x.id) = n.n)
    union all
    select a.node_id, a.alias,
           greatest(similarity(lower(a.alias), n.n), case when lower(a.alias) = n.n then 1.0 else 0 end)
    from node_aliases a, needle n
    where lower(a.alias) % n.n or lower(a.alias) like '%' || n.n || '%'
  ),
  best as (
    select distinct on (h.id) h.id, h.matched, h.score from hits h order by h.id, h.score desc
  )
  select x.id, x.type, x.label, x.work, b.matched, b.score::real
  from best b join nodes x on x.id = b.id
  where (p_type is null or x.type = p_type)
  order by b.score desc, x.label
  limit least(greatest(p_limit, 1), 50);
$$;

comment on schema kg is 'Chavruta read model. Rebuilt by chavruta.load_kg; kg.embeddings survives reloads.';
