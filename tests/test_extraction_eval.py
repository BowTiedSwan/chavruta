"""Unit tests for the extraction & gold-set eval scorer."""

from chavruta.eval.extraction import aggregate, score_one
from chavruta.runs import compare, save

SEGS = {
    "Berakhot 2a:1": {"he": "מאימתי קורין את שמע בערבין עד סוף האשמורה הראשונה דברי רבי אליעזר",
                      "en_literal": "From when does one recite Shema in the evening? Until the end of the first watch.",
                      "en": "From when does one recite Shema in the evening?"},
    "Berakhot 2a:2": {"he": "וחכמים אומרים עד חצות",
                      "en_literal": "The Rabbis say: until midnight.",
                      "en": "The Rabbis say: until midnight."},
}

GOLD = {
    "ref": "Berakhot 2a:1-2",
    "lens": "gemara",
    "segments": ["Berakhot 2a:1", "Berakhot 2a:2"],
    "expected_moves": [
        {"segment_ref": "Berakhot 2a:1", "kind": "mishnah", "speaker": "stam"},
        {"segment_ref": "Berakhot 2a:1", "kind": "mishnah", "speaker": "Rabbi Eliezer"},
        {"segment_ref": "Berakhot 2a:2", "kind": "mishnah", "speaker": "the Rabbis"},
    ],
    "expected_disputes": [
        {"holders": ["Rabbi Eliezer", "the Rabbis"], "status": "stands"},
    ],
    "expected_inferences": [
        {"segment_ref": "Berakhot 2a:2", "kind": "gezeirah_shavah"},
    ],
    "expected_concepts": ["ashmura rishona", "chatzot"],
}


def _trace(status="stands", shared_word="חצות", speaker2="the Sages"):
    return {
        "ref": "Berakhot 2a:1-2",
        "lens": "gemara",
        "segments": ["Berakhot 2a:1", "Berakhot 2a:2"],
        "model": "test-model",
        "pipeline_version": "0.5.0",
        "moves": [
            {"id": "M1", "segment_ref": "Berakhot 2a:1", "kind": "mishnah", "speaker": "stam", "speaker_era": "tanna",
             "quote_aramaic": "מאימתי קורין את שמע", "quote_en": "", "responds_to": [], "verified": True},
            {"id": "M2", "segment_ref": "Berakhot 2a:1", "kind": "mishnah", "speaker": "R. Eliezer", "speaker_era": "tanna",
             "quote_aramaic": "עד סוף האשמורה הראשונה", "quote_en": "", "responds_to": [], "verified": True},
            {"id": "M3", "segment_ref": "Berakhot 2a:2", "kind": "statement", "speaker": speaker2, "speaker_era": "tanna",
             "quote_aramaic": "וחכמים אומרים עד חצות", "quote_en": "", "responds_to": ["M2"], "verified": True},
        ],
        "disputes": [
            {"id": "D1", "status": status, "positions": [
                {"holder": "Rabbi Eliezer", "holder_era": "tanna", "move_ids": ["M2"]},
                {"holder": "the Sages", "holder_era": "tanna", "move_ids": ["M3"]},
            ]},
        ],
        "inferences": [
            {"move_id": "M3", "kind": "gezeirah_shavah", "premise_move_ids": ["M1"],
             "explanation": "e", "valid_by_its_own_rules": "yes", "shared_word": shared_word},
        ],
        "terms": [
            {"term": "chatzot", "kind": "concept", "aramaic": "חצות", "meaning_here": "midnight", "move_ids": ["M3"]},
            {"term": "ashmurah rishonah", "kind": "concept", "aramaic": "האשמורה הראשונה", "meaning_here": "first watch", "move_ids": ["M2"]},
        ],
        "stages": {"sugya-mapper": {"unresolved": []}},
        "stats": {"tokens_in": 1000, "tokens_out": 200, "calls": 4, "seconds": 5.0},
    }


def test_score_one_normalizes_speakers_concepts_and_checks_symbolic_middot():
    s = score_one(_trace(), GOLD, SEGS)
    assert s["grounding"]["quote_pass"] == 1.0
    assert s["grounding"]["segment_coverage"] == 1.0
    assert s["grounding"]["middot_pass"] == 1.0
    # Speaker aliases ("R. Eliezer" = "Rabbi Eliezer", "the Sages" = "the Rabbis") match cleanly
    assert s["speaker"]["f1"] == 1.0
    # M3 had kind 'statement' vs gold 'mishnah': 2 of 3 exact move kinds match
    assert s["move_kind"]["tp"] == 2 and s["move_kind"]["gold"] == 3
    assert s["dispute"]["f1"] == 1.0 and s["dispute"]["status_accuracy"] == 1.0
    assert s["inference"]["f1"] == 1.0 and s["formal_middot"]["recall"] == 1.0
    # Transliteration variant 'ashmurah rishonah' matches gold 'ashmura rishona'
    assert s["concepts"]["recall"] == 1.0


def test_score_one_flags_ungrounded_middot_and_wrong_dispute_status():
    s = score_one(_trace(status="reconciled_by_distinction", shared_word="שבת"), GOLD, SEGS)
    assert s["grounding"]["middot_pass"] == 0.0
    assert any("not found in the passage" in e for e in s["grounding"]["middot_errors"])
    assert s["dispute"]["f1"] == 1.0 and s["dispute"]["status_accuracy"] == 0.0


def test_zero_dispute_sugya_penalizes_hallucinated_dispute():
    gold_no_disp = {**GOLD, "expected_disputes": []}
    s_bad = score_one(_trace(), gold_no_disp, SEGS)
    assert s_bad["dispute"]["pred"] == 1 and s_bad["dispute"]["gold"] == 0 and s_bad["dispute"]["precision"] == 0.0
    t_clean = {**_trace(), "disputes": []}
    s_ok = score_one(t_clean, gold_no_disp, SEGS)
    assert s_ok["dispute"]["precision"] == 1.0 and s_ok["dispute"]["recall"] == 1.0


def test_runs_compare_formats_extraction_runs_with_deltas(tmp_path):
    agg1 = aggregate([score_one(_trace(status="reconciled_by_distinction", shared_word="שבת"), GOLD, SEGS)])
    agg2 = aggregate([score_one(_trace(status="stands", shared_word="חצות"), GOLD, SEGS)])
    p1 = save(None, "extraction", {"aggregate": agg1, "per_sugya": []}, label="old", runs_dir=tmp_path)
    p2 = save(None, "extraction", {"aggregate": agg2, "per_sugya": []}, label="new", runs_dir=tmp_path)
    txt = compare([str(p1), str(p2)], runs_dir=tmp_path)
    assert "extraction" in txt and "1.0 (+1.000)" in txt
