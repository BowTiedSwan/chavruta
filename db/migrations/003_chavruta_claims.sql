-- Claims from the chavruta pipeline (content/sugyot): argument relations between authorities
-- (challenges, answers, supports, refutes, resolves), positions in disputes (holds), inference
-- methods (derived_via) and terms a sugya uses (uses_term). attrs keeps the sugya, move ids and
-- the inference judgement. Idempotent: docker initdb may already have run it.
alter table kg.claims drop constraint if exists claims_predicate_check;
alter table kg.claims add constraint claims_predicate_check check (predicate in (
  'holds', 'disputes', 'challenges', 'answers', 'supports', 'refutes', 'resolves',
  'rules_like', 'derived_via', 'cites', 'defines', 'uses_term'));
alter table kg.claims add column if not exists attrs jsonb not null default '{}';
create index if not exists claims_subject on kg.claims (subject_id);
create index if not exists claims_object on kg.claims (object_id);
create index if not exists claims_predicate on kg.claims (predicate);
