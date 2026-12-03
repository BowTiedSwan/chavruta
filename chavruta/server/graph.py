"""Neighbourhood of a passage in the knowledge graph. Pure logic, no I/O.

Port of nnn-mcp lib/mcp/graph.ts buildGraph:
- breadth-first to `depth`; hubs are returned but not expanded unless they are the root
  or named in expand_hubs (a verse like Exodus 20:2 has 840 links in one export file);
- when more nodes are reachable than max_nodes, nodes are admitted best-first by
  (edge priority, distance, edge key), so truncation keeps the strongest links and is
  deterministic.

Edge priority here: the scholarly cross-references Sefaria curates (ein mishpat, mesorat
hashas, Mishnah-in-Talmud, Yerushalmi parallels, quotations) first, then commentary and
untyped citations, then everything else, then structure (part_of etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field

PRIORITY = {
    "ein_mishpat": 0, "mesorat_hashas": 0, "mishnah_in_talmud": 0, "related_passage": 0, "quotation": 0,
    # chavruta argument-graph edges stay ahead of untyped links and commentary under truncation
    "holds": 0, "challenges": 0, "answers": 0, "supports": 0, "refutes": 0, "resolves": 0,
    "derived_via": 0, "defines": 0, "disputes_genuinely": 0, "reconciled_by_distinction": 0,
    "in_sugya": 0, "covers": 0, "uses_term": 0, "broader": 0,
    "same_as": 0, "maps_to_topic": 0,
    "commentary": 1, "link": 1, "related": 1, "about": 1, "is_a": 1, "displays_under": 1,
}
HUB_TYPES = {"work"}
DEFAULT_HUB_THRESHOLD = 25


def edge_priority(e: dict) -> int:
    if e.get("origin") == "structure":
        return 3
    return PRIORITY.get(e["predicate"], 2)


def edge_key(e: dict) -> str:
    return f"{e['subject_id']}|{e['predicate']}|{e['object_id']}"


@dataclass
class GraphOptions:
    root: str
    depth: int = 2
    max_nodes: int = 60
    hub_threshold: int = DEFAULT_HUB_THRESHOLD
    expand_hubs: list[str] = field(default_factory=list)


def is_hub(node: str, opts: GraphOptions, degree: dict[str, int], types: dict[str, str]) -> bool:
    if node == opts.root or node in opts.expand_hubs:
        return False
    return types.get(node) in HUB_TYPES or degree.get(node, 0) > opts.hub_threshold


def build_graph(edges: list[dict], degree: dict[str, int], types: dict[str, str], opts: GraphOptions) -> dict:
    """`degree` is each node's full degree under the same filters (not just the edges given),
    so a node at the edge of the fetched subgraph is still recognised as a hub."""
    uniq: dict[str, dict] = {}
    for e in edges:
        uniq.setdefault(edge_key(e), e)
    edges = list(uniq.values())
    incident: dict[str, list[dict]] = {}
    for e in edges:
        for n in (e["subject_id"], e["object_id"]):
            incident.setdefault(n, []).append(e)
    for lst in incident.values():
        lst.sort(key=edge_key)

    def other(e: dict, n: str) -> str:
        return e["object_id"] if e["subject_id"] == n else e["subject_id"]

    def hub(n: str) -> bool:
        return is_hub(n, opts, degree, types)

    # 1. distances over the expandable graph (hubs are leaves)
    dist = {opts.root: 0}
    frontier = [opts.root]
    for d in range(opts.depth):
        nxt: list[str] = []
        for n in frontier:
            if hub(n):
                continue
            for e in incident.get(n, []):
                m = other(e, n)
                if m not in dist:
                    dist[m] = d + 1
                    nxt.append(m)
        frontier = sorted(nxt)
        if not frontier:
            break

    # 2. best-first admission when too many nodes are reachable
    truncated = len(dist) > opts.max_nodes
    if not truncated:
        kept = set(dist)
    else:
        kept = {opts.root}
        cand: list[tuple[tuple[int, int, str], str]] = []

        def push_from(n: str) -> None:
            if hub(n):
                return
            for e in incident.get(n, []):
                m = other(e, n)
                if m in dist and m not in kept:
                    cand.append(((edge_priority(e), dist[m], edge_key(e)), m))

        push_from(opts.root)
        while len(kept) < opts.max_nodes and cand:
            cand.sort(key=lambda c: c[0])
            _, to = cand.pop(0)
            if to in kept:
                continue
            kept.add(to)
            push_from(to)

    out_edges = sorted((e for e in edges if e["subject_id"] in kept and e["object_id"] in kept),
                       key=lambda e: (edge_priority(e), edge_key(e)))
    hubs = sorted(n for n in kept if hub(n))
    return {
        "nodes": sorted(kept, key=lambda n: (dist.get(n, 99), n)),
        "distance": {n: dist[n] for n in kept},
        "edges": out_edges,
        "hubs": hubs,
        "truncated": truncated,
        "reachable": len(dist),
    }
