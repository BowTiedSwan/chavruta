"""Text cleaning for Sefaria segments.

- HTML is stripped; footnotes (<sup class="footnote-marker">, <i class="footnote">) are dropped.
- In the William Davidson English, <b> marks the literal translation and plain text is
  Steinsaltz's explanatory gloss. literal() keeps only the bold spans, so quotes can be
  checked against what the Gemara says rather than the gloss.
- Hebrew is kept with vowels in `he`; `he_plain` drops vowels, cantillation and
  parasha markers so keyword and trigram search match unvocalized queries.
"""

from __future__ import annotations

import html
import re
from html.parser import HTMLParser

_WS = re.compile(r"\s+")
_SKIP_CLASSES = {"footnote", "footnote-marker"}
_VOID = {"br", "img", "hr", "wbr"}


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.full: list[str] = []
        self.bold: list[str] = []
        self.stack: list[tuple[str, bool, bool]] = []  # (tag, skipping, bold)

    def _skipping(self) -> bool:
        return any(s for _, s, _ in self.stack)

    def _in_bold(self) -> bool:
        return any(b for _, _, b in self.stack)

    def handle_starttag(self, tag, attrs):
        if tag in _VOID:
            self.full.append(" ")
            if self._in_bold():
                self.bold.append(" ")
            return
        classes = set((dict(attrs).get("class") or "").split())
        skip = bool(classes & _SKIP_CLASSES) or tag == "sup"
        self.stack.append((tag, skip, tag == "b"))

    def handle_startendtag(self, tag, attrs):
        if tag in _VOID:
            self.full.append(" ")

    def handle_endtag(self, tag):
        # pop to the matching tag; tolerate unbalanced markup
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                was_bold = self.stack[i][2]
                del self.stack[i:]
                if was_bold:
                    self.bold.append(" ")
                return

    def handle_data(self, data):
        if self._skipping():
            return
        self.full.append(data)
        if self._in_bold():
            self.bold.append(data)


def _squash(parts: list[str]) -> str:
    return _WS.sub(" ", "".join(parts)).strip()


def strip_html(s: str) -> str:
    """Plain text without markup or footnotes."""
    if "<" not in s:
        return _WS.sub(" ", html.unescape(s)).strip()
    p = _Extractor()
    p.feed(s)
    p.close()
    return _squash(p.full)


def literal(s: str) -> str:
    """Only the <b> spans (Davidson convention: the literal translation)."""
    if "<b>" not in s:
        return ""
    p = _Extractor()
    p.feed(s)
    p.close()
    return _squash(p.bold)


# Hebrew: points/cantillation are U+0591–U+05C7 except maqaf (05BE), paseq (05C0),
# sof pasuq (05C3), nun hafukha (05C6), which are punctuation.
_HE_MARKS = re.compile("[֑-ׇֽֿׁׂׅׄ]")
_HE_PUNCT_TO_SPACE = re.compile("[־׀׃׆]")
_PARASHA = re.compile(r"[{(]\s*[פס]\s*[})]")


def hebrew_plain(s: str) -> str:
    s = _PARASHA.sub(" ", s)
    s = _HE_MARKS.sub("", s)
    s = _HE_PUNCT_TO_SPACE.sub(" ", s)
    s = s.replace("״", '"').replace("׳", "'")  # gershayim, geresh
    return _WS.sub(" ", s).strip()


def has_hebrew(s: str) -> bool:
    return any("א" <= ch <= "ת" for ch in s)
