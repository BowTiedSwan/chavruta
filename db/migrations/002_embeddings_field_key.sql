-- One embedding per (ref, model, field): English and Hebrew of the same segment can both
-- be embedded with a multilingual model such as bge-m3.
alter table kg.embeddings drop constraint embeddings_pkey;
alter table kg.embeddings add primary key (ref, model, field);
create index if not exists embeddings_model_field on kg.embeddings (model, field);
