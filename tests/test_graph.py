from chavruta.server.graph import GraphOptions, build_graph


def e(s, p, o, origin="sefaria"):
    return {"subject_id": s, "predicate": p, "object_id": o, "origin": origin}


EDGES = [
    e("A", "ein_mishpat", "B"),
    e("A", "link", "C"),
    e("A", "commentary", "D"),
    e("B", "ein_mishpat", "H"),      # H is a hub
    e("H", "link", "X"),             # behind the hub: must not be reached
    e("C", "link", "E"),
    e("D", "mesorat_hashas", "F"),
]
DEG = {"A": 3, "B": 2, "C": 2, "D": 2, "H": 100, "X": 1, "E": 1, "F": 1}
TYPES = {n: "segment" for n in DEG}


def test_hubs_are_returned_but_not_expanded():
    g = build_graph(EDGES, DEG, TYPES, GraphOptions(root="A", depth=3, max_nodes=50))
    assert "H" in g["nodes"] and "X" not in g["nodes"]
    assert g["hubs"] == ["H"]
    assert g["distance"]["E"] == 2 and not g["truncated"]


def test_expand_hubs_overrides():
    g = build_graph(EDGES, DEG, TYPES, GraphOptions(root="A", depth=3, max_nodes=50, expand_hubs=["H"]))
    assert "X" in g["nodes"] and g["hubs"] == []


def test_truncation_is_best_first_and_deterministic():
    opts = GraphOptions(root="A", depth=2, max_nodes=4)
    g1 = build_graph(EDGES, DEG, TYPES, opts)
    g2 = build_graph(list(reversed(EDGES)), DEG, TYPES, opts)
    assert g1["nodes"] == g2["nodes"]
    assert g1["truncated"] and g1["reachable"] == 7
    # ein_mishpat neighbours first (B, then H via B); between the two priority-1 edges at the
    # same distance the edge key decides: "A|commentary|D" < "A|link|C"
    assert set(g1["nodes"]) == {"A", "B", "H", "D"}


def test_work_nodes_are_hubs_and_structure_ranks_last():
    edges = [e("A", "part_of", "W", "structure"), e("A", "link", "C")]
    g = build_graph(edges, {"A": 2, "W": 3, "C": 1}, {"A": "segment", "W": "work", "C": "segment"},
                    GraphOptions(root="A", depth=2, max_nodes=2))
    assert g["nodes"] == ["A", "C"]


def test_chavruta_argument_edges_outrank_untyped_links_under_truncation():
    edges = [
        e("A", "link", "L1", "sefaria"),
        e("A", "commentary", "C1", "sefaria"),
        e("A", "challenges", "ARG1", "chavruta"),
        e("A", "reconciled_by_distinction", "ARG2", "chavruta"),
    ]
    deg = {"A": 4, "L1": 1, "C1": 1, "ARG1": 1, "ARG2": 1}
    types = {n: "segment" for n in deg}
    g = build_graph(edges, deg, types, GraphOptions(root="A", depth=1, max_nodes=3))
    assert set(g["nodes"]) == {"A", "ARG1", "ARG2"}
