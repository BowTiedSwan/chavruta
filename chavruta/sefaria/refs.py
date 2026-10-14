"""Sefaria refs: formatting addresses from array indices and parsing refs from the links CSVs.

A ref is "<book part> <address>[-<end>]":
    Berakhot 2a:3                     Talmud address (daf + amud), then line
    Rashi on Berakhot 2a:1:2          commentary: daf, line, comment
    Tur, Orach Chayim 90              complex text: index "Tur", node "Orach Chayim", siman only
    Berakhot 37b:13-38a:1             range across sections
    Berakhot 2a:1-3                   range; the end replaces only the trailing components
    Introductions to the Babylonian Talmud, Berakhot, Summary of Perek II   no address

Indices are 0-based internally; Talmud index i is daf i//2+1, amud a (even) or b (odd).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TALMUD_TYPES = {"Talmud"}

_COMPONENT = r"\d+[ab]?"
_ADDR = rf"{_COMPONENT}(?::{_COMPONENT})*"
_REF_RE = re.compile(rf"^(?P<book>.+?) (?P<start>{_ADDR})(?:-(?P<end>{_ADDR}))?$")


def daf(i: int) -> str:
    return f"{i // 2 + 1}{'ab'[i % 2]}"


def parse_daf(s: str) -> int:
    m = re.fullmatch(r"(\d+)([ab])", s)
    if not m:
        raise ValueError(f"not a daf: {s!r}")
    return (int(m.group(1)) - 1) * 2 + (0 if m.group(2) == "a" else 1)


def format_component(address_type: str, i: int) -> str:
    return daf(i) if address_type in TALMUD_TYPES else str(i + 1)


def parse_component(address_type: str, s: str) -> int:
    if address_type in TALMUD_TYPES:
        return parse_daf(s)
    if not s.isdigit():
        raise ValueError(f"not an integer address: {s!r}")
    return int(s) - 1


def format_address(address_types: list[str], idx: tuple[int, ...]) -> str:
    return ":".join(format_component(t, i) for t, i in zip(address_types, idx))


def parse_address(address_types: list[str], s: str) -> tuple[int, ...]:
    parts = s.split(":")
    if len(parts) > len(address_types):
        raise ValueError(f"address {s!r} deeper than {address_types}")
    return tuple(parse_component(t, p) for t, p in zip(address_types, parts))


@dataclass(frozen=True)
class RawRef:
    """A ref split textually, before the book part is resolved against a schema."""

    book: str
    start: str | None
    end: str | None

    @property
    def first_component(self) -> str | None:
        return self.start.split(":")[0] if self.start else None

    @property
    def end_first_component(self) -> str | None:
        """Top-level component of the range end, if the end reaches the top level."""
        if not self.end or not self.start:
            return None
        if len(self.end.split(":")) == len(self.start.split(":")):
            return self.end.split(":")[0]
        return None


def split_ref(ref: str) -> RawRef:
    ref = ref.strip()
    m = _REF_RE.match(ref)
    if not m:
        return RawRef(ref, None, None)
    return RawRef(m.group("book"), m.group("start"), m.group("end"))


def range_end(start: tuple[int, ...], end_partial: tuple[int, ...]) -> tuple[int, ...]:
    """'2a:1-3' → the end '3' replaces the last component of the start."""
    k = len(end_partial)
    return start[: len(start) - k] + end_partial


def in_range(idx: tuple[int, ...], start: tuple[int, ...], end: tuple[int, ...]) -> bool:
    """Prefix-aware containment: a segment (2,4) is inside start (2,) .. end (3,)."""
    n = len(start)
    m = len(end)
    return idx[:n] >= start and idx[:m] <= end
