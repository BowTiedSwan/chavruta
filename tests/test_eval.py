from chavruta.eval.retrieval import is_hit, metrics, parse_vector_config, rrf, vector_label


def test_vector_configs():
    c = parse_vector_config("en:en,he_plain")
    assert (c.qfield, c.cfields, c.qmodel == c.cmodel) == ("en", ("en", "he_plain"), True)
    assert vector_label(c) == "vector[en>en+he_plain]"                      # labels of earlier runs unchanged
    assert vector_label(parse_vector_config("he_plain")) == "vector[he_plain>he_plain]"
    m = parse_vector_config("he_plain:he_plain@meivin")
    assert m.cmodel == m.qmodel and m.cmodel.startswith("meivin-embed-0.1-fp32-t256-mean")
    q = parse_vector_config("he_plain@meivin-query:he_plain@meivin")
    assert q.qmodel.endswith("-query") and vector_label(q) == "vector[he_plain@meivin-query>he_plain@meivin]"
    import pytest
    with pytest.raises(SystemExit, match="different vector spaces"):
        parse_vector_config("en@bge:he_plain@meivin")


def test_weighted_rrf_prefers_the_heavier_list():
    a = [("x", "s1"), ("y", "s1")]
    b = [("y", "s1"), ("x", "s1")]
    assert rrf([a, b], 60)[0] == ("x", "s1")            # tie on score, ref order
    assert rrf([a, b], 60, [0.3, 1.0])[0] == ("y", "s1")


def test_eligibility_normalized_rrf_stops_diluting_single_language_works():
    # Bilingual candidate 'mt' is rank 25 in both lists; Hebrew-only 'tur' is rank 1 in Hebrew only;
    # bilingual 'sa' is rank 1 in Hebrew but absent from top-50 English despite having an English vector.
    en_list = [(f"pad{i}", "p") for i in range(1, 25)] + [("mt", "mt")]
    he_list = [("tur", "tur"), ("sa", "sa")] + [(f"hpad{i}", "p") for i in range(1, 23)] + [("mt", "mt")]
    plain = rrf([en_list, he_list], 60)
    assert plain[0] == ("mt", "mt")  # plain RRF lets rank 25+25 beat rank 1 Hebrew-only

    en_elig = {r for r, _ in en_list} | {"sa"}  # tur is NOT eligible in English; sa IS
    he_elig = {r for r, _ in he_list} | {r for r, _ in en_list}  # bilingual pads exist in Hebrew too
    norm = rrf([en_list, he_list], 60, eligible=[en_elig, he_elig])
    assert norm[0] == ("tur", "tur")  # rank 1 in its only eligible list wins
    # sa was eligible in both lists but missed English, so mt (rank 25 in both) outranks sa (rank 2 in Hebrew only)
    assert norm.index(("mt", "mt")) < norm.index(("sa", "sa"))


def test_hits_and_metrics():
    seg = {"id": "SA 1:1", "level": "segment", "work": "SA"}
    sec = {"id": "Tur 90", "level": "section", "work": "Tur"}
    assert is_hit("SA 1:1", "SA 1", seg) and not is_hit("SA 1:2", "SA 1", seg)
    assert is_hit("Tur 90:3", "Tur 90", sec)
    q = {"relevant": [seg, sec]}
    m = metrics([(q, [("Other 1:1", "Other 1"), ("Tur 90:3", "Tur 90")])])
    assert m["hit@1"] == 0 and m["hit@5"] == 1.0 and m["recall@5"] == 0.5 and m["mrr@10"] == 0.5
