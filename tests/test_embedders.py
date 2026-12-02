"""Meivin ONNX embedder with a toy tokenizer and a fake session; several models in one table;
eval and run logs across models."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chavruta import embedders  # noqa: E402

tokenizers = pytest.importorskip("tokenizers")


def toy_tokenizer(words):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[QUERY]", "[PASSAGE]", *words])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["[CLS]", "[SEP]", "[QUERY]", "[PASSAGE]"])
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok.enable_truncation(max_length=999)  # the embedder must turn this off and chunk itself
    return tok


class FakeSession:
    """Stands in for the ONNX graph: a 256-d unit vector from the token ids."""

    def __init__(self):
        self.calls = []

    def run(self, names, feeds):
        ids = feeds["input_ids"][0].tolist()
        self.calls.append(ids)
        v = np.zeros(256, dtype=np.float32)
        for t in ids:
            v[t % 256] += 1.0
        return [np.asarray([v / np.linalg.norm(v)])]


WORDS = [f"w{i}" for i in range(40)]


def make(alias="meivin", max_tokens=8):
    spec = embedders.get(alias)
    spec.max_tokens = max_tokens
    sess = FakeSession()
    return embedders.MeivinEmbedder(spec, toy_tokenizer(WORDS), sess), sess


def test_prefix_and_short_text():
    e, sess = make()
    v = e.embed(["w1 w2"])[0]
    assert sess.calls == [[2, 5, 7, 8, 3]]                  # [CLS] [PASSAGE] w1 w2 [SEP]
    assert len(v) == 256 and abs(np.linalg.norm(v) - 1) < 1e-6
    q, qs = make("meivin-query")
    q.embed(["w1"])
    assert qs.calls[0][1] == 4                              # [QUERY]


def test_long_text_is_chunked_and_mean_pooled():
    e, sess = make(max_tokens=8)                            # overhead 3 -> 5 words per window
    text = " ".join(WORDS[:12])
    assert e.windows(text) == [" ".join(WORDS[0:5]), " ".join(WORDS[5:10]), " ".join(WORDS[10:12])]
    v = np.asarray(e.embed([text])[0])
    assert len(sess.calls) == 3 and all(len(c) <= 8 for c in sess.calls)
    parts = [np.asarray(FakeSession().run(None, {"input_ids": np.asarray([c])})[0][0]) for c in sess.calls]
    want = np.mean(parts, axis=0)
    assert np.allclose(v, want / np.linalg.norm(want), atol=1e-6)
    assert e.stats["chunked_texts"] == 1 and e.stats["chunks"] == 3


def test_first_chunk_only():
    e, sess = make("meivin-first", max_tokens=8)
    e.embed([" ".join(WORDS[:12])])
    assert len(sess.calls) == 1 and sess.calls[0][2:-1] == [6 + i for i in range(5)]


def test_model_ids_encode_what_changes_the_vectors():
    s = embedders.specs()
    ids = {a: x.model for a, x in s.items()}
    assert len(set(ids.values())) == len(ids)
    assert ids["meivin-int8"].startswith("meivin-embed-0.1-int8") and ids["meivin-query"].endswith("-query")
    assert s["meivin"].revision and "Non-Commercial" in s["meivin"].license
    assert embedders.get(ids["meivin"]).alias == "meivin"


# ---------------------------------------------------------------- database

URL = os.environ.get("TEST_DATABASE_URL")


@pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")
def test_two_models_one_table_eval_and_run_log(tmp_path, monkeypatch):
    import psycopg
    from test_load_db import META, tiny_rows

    from chavruta import runs
    from chavruta.eval import retrieval
    from chavruta.load_kg import write
    from chavruta.migrate import migrate

    with psycopg.connect(URL, autocommit=True) as c:
        c.execute("drop schema if exists kg cascade")
        c.execute("drop table if exists public.chavruta_migrations")
        migrate(c)
    rows = tiny_rows()
    rows.works.append({"title": "Tur", "he_title": "טור", "categories": ["Halakhah"], "is_seed": False, "complex": True,
                       "base_titles": [], "era": None, "comp_date": None, "attrs": {}})
    for i in (1, 2):
        ref = f"Tur, Orach Chayim 235:{i}"
        rows.segments.append({"ref": ref, "work": "Tur", "section": "Tur, Orach Chayim 235", "ord": i, "en": "t",
                              "en_literal": None, "he": "ט", "he_plain": "ט", "en_version": "V", "en_license": "CC0",
                              "he_version": None, "he_license": None})
        rows.nodes.append({"id": f"ref:{ref}", "type": "segment", "label": ref, "work": "Tur", "degree": 0, "attrs": {}})
    for r in rows.segments:
        r["he_plain"] = r["he_plain"] or "א"
    with psycopg.connect(URL) as c:
        write(c, rows, META)
        c.commit()

    meivin = embedders.get("meivin")

    def vec(dims, hot):
        v = [0.0] * dims
        v[hot] = 1.0
        return "[" + ",".join(map(str, v)) + "]"

    with psycopg.connect(URL) as c:
        embedders.register(c, meivin)
        for ref, hot in [("Berakhot 2a:1", 0), ("Tur, Orach Chayim 235:1", 1), ("Tur, Orach Chayim 235:2", 0)]:
            c.execute("insert into kg.embeddings (ref, model, field, content_hash, embedding) values (%s,%s,'he_plain','h',%s::vector)",
                      [ref, meivin.model, vec(256, hot)])
            c.execute("insert into kg.embeddings (ref, model, field, content_hash, embedding) values (%s,%s,'he_plain','h',%s::vector)",
                      [ref, "text-embedding-bge-m3", vec(1024, 1 - hot if ref != "Berakhot 2a:1" else 0)])
        c.commit()
        queries = [{"query_ref": "Berakhot 2a:1", "en": "", "relevant": [
            {"id": "Tur, Orach Chayim 235:2", "level": "segment", "work": "Tur"}]}]
        cfgs = [retrieval.parse_vector_config("he_plain:he_plain"), retrieval.parse_vector_config("he_plain:he_plain@meivin")]
        res = retrieval.run(c, "ein_mishpat", queries, ["vector"], cfgs, 60, 1.0, {}, 16)
        assert res["vector[he_plain>he_plain@meivin]"]["hit@1"] == 1.0
        assert res["vector[he_plain>he_plain]"]["hit@1"] == 0.0
        assert res["_coverage"]["vector[he_plain>he_plain@meivin]"] == {"query_vectors": 1, "candidate_vectors": 2}

        d = tmp_path / "runs"
        a = runs.save(c, "eval", {"ein_mishpat": res}, label="first", models=[cfgs[0].cmodel, meivin.model], runs_dir=d)
        b = runs.save(c, "eval", {"ein_mishpat": res}, label="second", models=[meivin.model], runs_dir=d)
    doc = json.loads(a.read_text())
    man = doc["manifest"]
    assert man["dataset"]["subset"] and man["packages"]["psycopg"]
    reg = {m["model"]: m for m in man["embedding_models"]}
    assert reg[meivin.model]["dims"] == 256 and reg[meivin.model]["revision"] == meivin.revision
    assert reg["text-embedding-bge-m3"]["registered"] is False          # never embedded through the registry
    idx = runs.index(d)
    assert [r["label"] for r in idx] == ["first", "second"]
    table = runs.compare([a.name, b.name], runs_dir=d)
    assert "vector[he_plain>he_plain@meivin] | 1 | 1.0 (+0.000)" in table
