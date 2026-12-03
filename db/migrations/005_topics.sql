-- Sefaria curated topic ontology layer (topic: nodes, curated ref->topic 'about' links,
-- topic hierarchy 'is_a'/'displays_under', and links from chavruta terms/authorities).
-- Idempotent: safe to re-run on existing databases.

alter table kg.nodes drop constraint if exists nodes_id_check;
alter table kg.nodes add constraint nodes_id_check
  check (id ~ '^(work|ref|authority|term|sugya|dispute|ruling|topic):.+$');

alter table kg.nodes drop constraint if exists nodes_type_check;
alter table kg.nodes add constraint nodes_type_check
  check (type in ('work', 'section', 'segment', 'authority', 'term', 'sugya', 'dispute', 'ruling', 'topic'));

alter table kg.edges drop constraint if exists edges_origin_check;
alter table kg.edges add constraint edges_origin_check
  check (origin in ('structure', 'sefaria', 'sefaria_topics', 'chavruta', 'reviewed'));
