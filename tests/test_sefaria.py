from chavruta.sefaria.refs import daf, in_range, parse_address, parse_daf, range_end, split_ref
from chavruta.sefaria.schema import TextNode, iter_segments, text_nodes
from chavruta.sefaria.text import hebrew_plain, literal, strip_html
from chavruta.subset import needed_sections, resolve_title


def test_daf_roundtrip():
    assert [daf(i) for i in range(4)] == ["1a", "1b", "2a", "2b"]
    assert all(parse_daf(daf(i)) == i for i in range(300))


def test_split_ref_forms():
    assert split_ref("Berakhot 2a:3") == split_ref("Berakhot 2a:3")
    r = split_ref("Tur, Orach Chayim 90")
    assert (r.book, r.start, r.end) == ("Tur, Orach Chayim", "90", None)
    r = split_ref("Berakhot 37b:13-38a:1")
    assert (r.book, r.start, r.end, r.end_first_component) == ("Berakhot", "37b:13", "38a:1", "38a")
    r = split_ref("Berakhot 2a:1-3")
    assert (r.end, r.end_first_component) == ("3", None)
    r = split_ref("Introductions to the Babylonian Talmud, Berakhot, Summary of Perek II")
    assert r.start is None
    r = split_ref("I Samuel 1:13")
    assert (r.book, r.start) == ("I Samuel", "1:13")


def test_addresses_and_ranges():
    assert parse_address(["Talmud", "Integer"], "2a:3") == (2, 2)
    assert range_end((2, 0), (2,)) == (2, 2)
    assert in_range((2, 4), (2,), (3,))
    assert not in_range((4, 0), (2,), (3,))


def test_needed_sections_and_titles():
    assert needed_sections("Pesachim 119a:4") == {"Pesachim", "Pesachim 119a"}
    assert needed_sections("Berakhot 37b:13-38a:1") >= {"Berakhot 37b", "Berakhot 38a"}
    titles = {"Tur", "Mishneh Torah, Reading the Shema", "Sefer Mitzvot Gadol"}
    assert resolve_title("Tur, Orach Chayim", titles) == "Tur"
    assert resolve_title("Mishneh Torah, Reading the Shema", titles) == "Mishneh Torah, Reading the Shema"
    assert resolve_title("Sefer Mitzvot Gadol, Positive Commandments", titles) == "Sefer Mitzvot Gadol"
    assert resolve_title("Nothing Here", titles) is None


DAVIDSON = (
    'The Mishna opens: <br><br><strong>MISHNA:</strong> <b>From when,</b> that is, from what time, '
    'does <b>one recite <i>Shema</i> in the evening?</b><sup class="footnote-marker">1</sup>'
    '<i class="footnote">A note <b>bold inside</b></i>'
)


def test_strip_html_and_literal():
    assert strip_html(DAVIDSON) == (
        "The Mishna opens: MISHNA: From when, that is, from what time, does one recite Shema in the evening?")
    assert literal(DAVIDSON) == "From when, one recite Shema in the evening?"
    assert literal("no bold here") == ""
    assert strip_html("a &amp; b") == "a & b"


def test_hebrew_plain():
    assert hebrew_plain("בְּרֵאשִׁ֖ית בָּרָ֣א") == "בראשית ברא"
    assert hebrew_plain("וַיֹּ֥אמֶר אֱלֹהִ֖ים {פ} יְהִ֣י־א֑וֹר") == "ויאמר אלהים יהי אור"
    assert hebrew_plain("ר״ל") == 'ר"ל'


SIMPLE = {"title": "Berakhot", "schema": {"nodeType": "JaggedArrayNode", "depth": 2,
                                         "addressTypes": ["Talmud", "Integer"], "title": "Berakhot"}}
COMPLEX = {"title": "Sefer Mitzvot Gadol", "schema": {"nodeType": "SchemaNode", "title": "Sefer Mitzvot Gadol", "nodes": [
    {"nodeType": "SchemaNode", "title": "Positive Commandments", "nodes": [
        {"nodeType": "JaggedArrayNode", "depth": 1, "addressTypes": ["Integer"], "title": "Introduction"},
        {"nodeType": "JaggedArrayNode", "depth": 2, "addressTypes": ["Integer", "Integer"], "title": "", "default": True},
    ]}]}}


def test_simple_schema_walk():
    (node,) = text_nodes(SIMPLE)
    text = [[], [], ["first line", "", "third"], ["b side"]]
    segs = [(node.ref(i), node.section(i)) for i, _ in iter_segments(node, text)]
    assert segs == [("Berakhot 2a:1", "Berakhot 2a"), ("Berakhot 2a:3", "Berakhot 2a"), ("Berakhot 2b:1", "Berakhot 2b")]
    assert node.prefixes((2, 2)) == ["Berakhot 2a", "Berakhot 2a:3"]


def test_complex_schema_walk():
    intro, default = text_nodes(COMPLEX)
    assert intro.key == "Sefer Mitzvot Gadol, Positive Commandments, Introduction"
    assert default.key == "Sefer Mitzvot Gadol, Positive Commandments"
    text = {"Positive Commandments": {"Introduction": ["p1", "p2"], "": [["m1 p1"], [], ["m3 p1", "m3 p2"]]}}
    assert [intro.ref(i) for i, _ in iter_segments(intro, text)] == [
        "Sefer Mitzvot Gadol, Positive Commandments, Introduction 1",
        "Sefer Mitzvot Gadol, Positive Commandments, Introduction 2"]
    assert intro.section((0,)) == intro.key
    assert [default.ref(i) for i, _ in iter_segments(default, text)] == [
        "Sefer Mitzvot Gadol, Positive Commandments 1:1",
        "Sefer Mitzvot Gadol, Positive Commandments 3:1",
        "Sefer Mitzvot Gadol, Positive Commandments 3:2"]


def test_index_offsets():
    node = TextNode(key="X", work="X", path=(), address_types=("Integer", "Integer"), depth=2, order=0,
                    offsets={"2": [0, 10]})
    assert node.ref((1, 0)) == "X 2:11"
