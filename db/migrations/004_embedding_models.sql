-- Several embedding models side by side (bge-m3 at 1024 dimensions, Meivin at 256): the vector
-- column loses its fixed dimension, and kg.embedding_models records what produced each model id
-- (backend, repository and revision, input limit, chunking, prefix role, license), so every
-- stored vector and every eval run can be traced to an exact configuration.
-- All vector search here is exact (index scans are disabled under filters), so the HNSW index on
-- the old fixed-width column is dropped rather than rebuilt per model. Idempotent.
drop index if exists kg.embeddings_hnsw;
alter table kg.embeddings alter column embedding type vector;

create table if not exists kg.embedding_models (
  model         text primary key,               -- the id stored in kg.embeddings.model
  alias         text,                           -- short name used on the command line (bge, meivin)
  backend       text not null,                  -- http (OpenAI-compatible) | meivin-onnx
  provider      text,                           -- endpoint host, or Hugging Face repo
  revision      text,                           -- repo commit the weights were downloaded at
  dims          int  not null,
  max_input     text,                           -- '6000 chars', '256 tokens'
  chunking      text,                           -- truncate | first | mean (long texts)
  role          text,                           -- passage | query, for models trained with prefixes
  license       text,
  config        jsonb not null default '{}',
  registered_at timestamptz not null default now()
);
