"""Walking a Sefaria index schema together with a version's text.

Simple texts have one JaggedArrayNode at the root and `text` is a nested list.
Complex texts (Tur, Sefer Mitzvot Gadol, …) have a SchemaNode tree and `text` is a dict
keyed by each child's English title; the default child has the title "".

Every jagged node becomes a TextNode whose `key` is the book part of its refs:
    Berakhot                                    -> "Berakhot 2a:3"
    Tur / Orach Chayim                          -> "Tur, Orach Chayim 90:1"
    Sefer Mitzvot Gadol / Positive Commandments / (default)
                                                -> "Sefer Mitzvot Gadol, Positive Commandments 19:1"
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from chavruta.sefaria.refs import format_component


@dataclass(frozen=True)
class TextNode:
    key: str                     # book part used in refs
    work: str                    # index title
    path: tuple[str, ...]        # English node titles from the root ("" for default nodes)
    address_types: tuple[str, ...]
    depth: int
    order: int                   # position of this node within the work
    offsets: dict | None = None  # index_offsets_by_depth, when numbering continues across sections

    def component(self, level: int, idx: tuple[int, ...]) -> str:
        """Formatted address component at 0-based `level` for index path `idx`."""
        i = idx[level]
        if self.offsets and level >= 1:
            table = self.offsets.get(str(level + 1))
            try:
                for j in idx[:level]:
                    table = table[j]
                i += int(table)
            except (TypeError, IndexError, KeyError, ValueError):
                pass
        return format_component(self.address_types[level], i)

    def address(self, idx: tuple[int, ...]) -> str:
        return ":".join(self.component(level, idx) for level in range(len(idx)))

    def ref(self, idx: tuple[int, ...]) -> str:
        return f"{self.key} {self.address(idx)}" if idx else self.key

    def section(self, idx: tuple[int, ...]) -> str:
        """Top-level unit: daf/chapter/siman; the whole node for depth-1 nodes."""
        return self.key if self.depth == 1 else f"{self.key} {self.component(0, idx)}"

    def prefixes(self, idx: tuple[int, ...]) -> list[str]:
        """Every ref this segment is inside: 'Berakhot 2a', 'Berakhot 2a:3'."""
        out = []
        parts: list[str] = []
        for level in range(len(idx)):
            parts.append(self.component(level, idx))
            out.append(f"{self.key} {':'.join(parts)}")
        return out


def text_nodes(schema: dict) -> list[TextNode]:
    title = schema["title"]
    root = schema["schema"]
    nodes: list[TextNode] = []

    def visit(node: dict, path: tuple[str, ...]) -> None:
        kind = node.get("nodeType")
        if kind == "JaggedArrayNode":
            named = [p for p in path if p]
            key = ", ".join([title, *named]) if named else title
            nodes.append(TextNode(
                key=key,
                work=title,
                path=path,
                address_types=tuple(node.get("addressTypes") or ["Integer"] * int(node.get("depth", 1))),
                depth=int(node.get("depth", 1)),
                order=len(nodes),
                offsets=node.get("index_offsets_by_depth"),
            ))
        elif kind == "SchemaNode" or node.get("nodes"):
            for child in node.get("nodes") or []:
                visit(child, path + (child.get("title", ""),))
        # DictionaryNode and other node types are not segment text; skipped

    visit(root, ())
    return nodes


def node_text(node: TextNode, text_root) -> object:
    t = text_root
    for p in node.path:
        if not isinstance(t, dict):
            return None
        t = t.get(p)
    return t


def iter_segments(node: TextNode, text_root) -> Iterator[tuple[tuple[int, ...], str]]:
    """(index path, raw html) for every non-empty leaf at the node's full depth."""
    data = node_text(node, text_root)

    def walk(x, idx: tuple[int, ...]):
        if len(idx) == node.depth:
            if isinstance(x, str) and x.strip():
                yield idx, x
            return
        if isinstance(x, list):
            for i, y in enumerate(x):
                yield from walk(y, idx + (i,))
        # a string above full depth is malformed data; skipped

    if data is None:
        return
    yield from walk(data, ())
