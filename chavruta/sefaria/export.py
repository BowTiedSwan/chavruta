"""HTTP access to the public Sefaria export, with an on-disk cache.

    books.json   https://raw.githubusercontent.com/Sefaria/Sefaria-Export/master/books.json
                 index of every (title, language, versionTitle) with download URLs
    schemas      gs://sefaria-export/schemas/{title with spaces as _}.json
    texts        gs://sefaria-export/json/{categories}/{title}/{language}/{versionTitle}.json
    links        gs://sefaria-export/links/links0.csv … links12.csv  (~520 MB, ~4M rows)

The export is regenerated monthly; record_export() captures object generations so a
load can say exactly which export it was built from.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import httpx

BOOKS_URL = "https://raw.githubusercontent.com/Sefaria/Sefaria-Export/master/books.json"
BUCKET = "https://storage.googleapis.com/sefaria-export"
BUCKET_API = "https://storage.googleapis.com/storage/v1/b/sefaria-export/o"
LINK_FILES = [f"links/links{i}.csv" for i in range(13)]


@dataclass(frozen=True)
class Link:
    ref_a: str
    ref_b: str
    type: str
    book_a: str
    book_b: str
    cat_a: str
    cat_b: str


class Export:
    def __init__(self, cache: Path, refresh: bool = False, workers: int = 8):
        self.cache = cache
        self.refresh = refresh
        self.workers = workers
        self.http = httpx.Client(timeout=120, follow_redirects=True)
        self._books: list[dict] | None = None
        self.books_sha256: str | None = None

    # ------------------------------------------------------------ raw fetch + cache

    def _cache_path(self, url: str) -> Path:
        h = hashlib.sha1(url.encode()).hexdigest()[:16]
        tail = url.rsplit("/", 1)[-1][:80].replace("%20", "_")
        return self.cache / "http" / f"{h}-{tail}"

    def get_bytes(self, url: str, cache: bool = True) -> bytes:
        path = self._cache_path(url)
        if cache and path.exists() and not self.refresh:
            return path.read_bytes()
        err = ""
        for attempt in range(5):
            try:
                r = self.http.get(url)
            except httpx.HTTPError as e:
                err = f"{type(e).__name__}: {e}"
            else:
                if r.status_code == 200:
                    if cache:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        tmp = path.with_suffix(".part")
                        tmp.write_bytes(r.content)
                        tmp.replace(path)
                    return r.content
                if r.status_code == 404:
                    raise FileNotFoundError(url)
                err = f"HTTP {r.status_code}"
            time.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"giving up on {url}: {err}")

    def get_json(self, url: str):
        return json.loads(self.get_bytes(url))

    def prefetch(self, urls: list[str]) -> None:
        """Warm the cache in parallel; failures surface later on the real fetch."""
        todo = [u for u in urls if self.refresh or not self._cache_path(u).exists()]
        if not todo:
            return

        def one(u: str) -> None:
            try:
                self.get_bytes(u)
            except Exception:  # noqa: BLE001 - reported when the caller fetches it
                pass

        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(one, todo))

    # ------------------------------------------------------------ index, schemas, texts

    def books(self) -> list[dict]:
        if self._books is None:
            raw = self.get_bytes(BOOKS_URL)
            self.books_sha256 = hashlib.sha256(raw).hexdigest()
            self._books = json.loads(raw)["books"]
        return self._books

    def titles(self) -> set[str]:
        return {b["title"] for b in self.books()}

    def schema_url(self, title: str) -> str:
        return f"{BUCKET}/schemas/{quote(title.replace(' ', '_'))}.json"

    def schema(self, title: str) -> dict:
        return self.get_json(self.schema_url(title))

    def version_entries(self, title: str, language: str) -> list[dict]:
        """books.json rows for a title and folder language ('English' | 'Hebrew')."""
        return [b for b in self.books() if b["title"] == title and b["language"] == language]

    def version(self, entry: dict) -> dict:
        return self.get_json(entry["json_url"])

    # ------------------------------------------------------------ links

    def iter_links(self, cache: bool = True) -> Iterator[Link]:
        for name in LINK_FILES:
            raw = self.get_bytes(f"{BUCKET}/{name}", cache=cache)
            rd = csv.reader(io.StringIO(raw.decode("utf-8")))
            next(rd, None)  # Citation 1, Citation 2, Conection Type, Text 1, Text 2, Category 1, Category 2
            for row in rd:
                if len(row) < 7:
                    continue
                yield Link(row[0], row[1], row[2].strip(), row[3], row[4], row[5], row[6])

    # ------------------------------------------------------------ provenance

    def record_export(self) -> dict:
        objs = {}
        for name in LINK_FILES:
            meta = self.http.get(f"{BUCKET_API}/{quote(name, safe='')}",
                                 params={"fields": "generation,updated,size"}).json()
            objs[name] = {k: meta.get(k) for k in ("generation", "updated", "size")}
        self.books()
        updated = sorted(o["updated"] for o in objs.values() if o.get("updated"))
        return {
            "books_json_sha256": self.books_sha256,
            "links_updated": updated[-1] if updated else None,
            "objects": objs,
        }
