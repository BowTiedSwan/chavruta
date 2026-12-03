"""Chavruta MCP server: Streamable HTTP at /mcp, REST shim, health. Read-only.

    python -m chavruta.server            # 127.0.0.1:8090 (morpheus-comms uses 8080)

Transport and auth follow morpheus-comms mcp/server.py: stateless Streamable HTTP with JSON
responses, bearer auth on everything but /health (CHAVRUTA_MCP_TOKEN; open when unset, for
local use only), REST shim at POST /api/tools/{name}. Responses carry `_meta` with the
dataset version and the attribution line, as nnn-mcp does.

    claude mcp add --transport http chavruta http://127.0.0.1:8090/mcp \\
        --header "Authorization: Bearer $CHAVRUTA_MCP_TOKEN"
"""

from __future__ import annotations

import functools
import hmac
import inspect
import json
import time
from contextlib import contextmanager
from typing import Any

import anyio
import psycopg
import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from psycopg.rows import dict_row
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from chavruta import config
from chavruta.server import queries as q

ENV = config.env()
AUTH_TOKEN = ENV.get("CHAVRUTA_MCP_TOKEN", "")
HOST = ENV.get("CHAVRUTA_MCP_HOST", "127.0.0.1")
PORT = int(ENV.get("CHAVRUTA_MCP_PORT", "8090"))
CORS_ORIGINS = [o.strip() for o in ENV.get("CHAVRUTA_MCP_CORS_ORIGINS", "").split(",") if o.strip()]
STATEMENT_TIMEOUT_MS = 25_000

INSTRUCTIONS = """Chavruta: Talmud Bavli Berakhot with Mishnah, Rashi and Tosafot, plus the passages Sefaria links
them to (Mishneh Torah, Shulchan Arukh, Tur, SMaG, Talmudic and Yerushalmi parallels, verses).
Start with `search` (natural language, English or Hebrew) or `get_passage` for a known ref such as
"Berakhot 2a". Refs are Sefaria refs. `trace_halakha` follows a Gemara passage to the codes via
Sefaria's links; `similar_passages` finds related passages by meaning, linked or not;
`links` lists every cross-reference; `passage_graph` returns the neighbourhood as nodes and edges.
`sugya_map` returns the chavruta analysis of a passage (moves, disputes, inferences), where one
has been run; `node_claims` lists what an authority, term or dispute takes part in across sugyot.
Quote only text returned by the tools and cite the ref. `en_literal` is the literal translation
(William Davidson bold); the rest of `en` is Steinsaltz's explanatory gloss, so do not present
gloss as the Gemara's words. This corpus does not issue halakhic rulings and neither should you."""

mcp = FastMCP(
    "chavruta",
    instructions=INSTRUCTIONS,
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)
TOOLS: dict[str, Any] = {}
_meta_cache: dict = {"at": 0.0, "value": {}}


@contextmanager
def db():
    conn = psycopg.connect(config.database_url(), row_factory=dict_row, autocommit=True,
                           options=f"-c statement_timeout={STATEMENT_TIMEOUT_MS}")
    try:
        yield conn
    finally:
        conn.close()


def meta(conn) -> dict:
    if time.time() - _meta_cache["at"] > 60:
        _meta_cache["value"] = {"dataset": q.dataset_version(conn), "attribution": q.ATTRIBUTION}
        _meta_cache["at"] = time.time()
    return _meta_cache["value"]


def _jsonable(x):
    return json.loads(json.dumps(x, default=str))


def tool(fn):
    """Register for MCP (async wrapper, worker thread) and for the REST shim. The function
    receives an open connection as `conn`; the payload gets `_meta`."""
    sig = inspect.signature(fn)
    params = [p for p in sig.parameters.values() if p.name != "conn"]

    @functools.wraps(fn)
    def call(**kwargs):
        with db() as conn:
            out = fn(conn, **kwargs)
            body = out if isinstance(out, dict) else {"results": out}
            return _jsonable({**body, "_meta": meta(conn)})

    call.__signature__ = sig.replace(parameters=params)

    @functools.wraps(call)
    async def wrapper(**kwargs):
        return await anyio.to_thread.run_sync(functools.partial(call, **kwargs))

    wrapper.__signature__ = call.__signature__
    mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True,
                                         openWorldHint=False))(wrapper)
    TOOLS[fn.__name__] = call
    return fn


# ------------------------------------------------------------------ tools

@tool
def search(conn, query: str, mode: str = "vector", category: list[str] | None = None,
           work: list[str] | None = None, limit: int = 10) -> dict:
    """Search the corpus by meaning (mode=vector, default), by keywords (mode=keyword; Hebrew
    queries use trigram matching), or both (mode=hybrid: keyword weighted 0.3, because at full
    weight it lowered ranking quality in the eval). Filter by top category ("Talmud", "Halakhah",
    "Tanakh", "Midrash", "Mishnah", "Tosefta") or exact work titles ("Berakhot", "Tur",
    "Mishneh Torah, Blessings"). Falls back to keyword when embeddings are unavailable.
    Returns segments with ref, work, section, en/he snippets, per-text license, Sefaria url, score."""
    return q.search(conn, query, mode, category, work, limit)


@tool
def similar_passages(conn, ref: str, category: list[str] | None = None, work: list[str] | None = None,
                     limit: int = 10) -> dict:
    """Passages that read like `ref` (a segment, or up to 5 segments of a range/section), found by
    meaning rather than by Sefaria's links: one ranking per language of the source (English vs
    English, Aramaic/Hebrew vs Hebrew), merged. Use it to find codifications or parallels that
    are not linked, e.g. category=["Halakhah"]. Each result shows its rank in each language."""
    return q.similar_passages(conn, ref, category, work, limit)


@tool
def get_passage(conn, ref: str, max_segments: int = 60) -> dict:
    """Full text of a passage: a segment ('Berakhot 2a:3'), an amud or chapter ('Berakhot 2a',
    'Tur, Orach Chayim 90'), a commentary unit ('Rashi on Berakhot 2a:1') or a range
    ('Berakhot 2a:3-7'). Each segment has en, en_literal (literal translation only), he,
    versions and licenses."""
    res = q.resolve(conn, ref, max(1, min(max_segments, 200)))
    if "error" in res:
        return res
    return {**{k: v for k, v in res.items() if k != "segments"},
            "segments": [q.segment_card(s, full=True) for s in res["segments"]]}


@tool
def links(conn, ref: str, predicates: list[str] | None = None, limit: int = 100) -> dict:
    """Cross-references of a segment or section, grouped by type: commentary, ein_mishpat
    (codification), mesorat_hashas (Talmudic parallels), related_passage (Yerushalmi),
    mishnah_in_talmud, quotation, link (untyped, mostly verse citations). Each has the other
    ref, its work, direction and a snippet."""
    return q.links(conn, ref, predicates, limit)


@tool
def trace_halakha(conn, ref: str) -> dict:
    """Where a Gemara or Mishnah passage is codified (Mishneh Torah, Shulchan Arukh, Tur, SMaG),
    following Sefaria's ein mishpat links. Grouped by code, with the text of each target. Tur and
    SMaG are linked at siman/mitzvah level, so their target is a section. Not a ruling."""
    return q.trace_halakha(conn, ref)


@tool
def search_nodes(conn, query: str, type: str | None = None, limit: int = 10) -> dict:
    """Resolve a name to a graph node: works (Hebrew titles and spelling variants such as
    'Brachot' or 'ברכות' work), authorities ('rambam', 'Rabbi Eliezer'), curated Sefaria topics
    ('prayer', 'shema'), and from chavruta analyses: terms ('kal vachomer', 'קל וחומר'), disputes
    and sugyot.
    type: work | authority | term | topic | dispute | sugya"""
    return {"results": q.search_nodes(conn, query, type, max(1, min(limit, 50)))}


@tool
def passage_graph(conn, ref: str, depth: int = 2, max_nodes: int = 60, predicates: list[str] | None = None,
                  hub_threshold: int = 25, expand_hubs: list[str] | None = None,
                  include_structure: bool = False) -> dict:
    """Multi-hop neighbourhood of a passage as nodes and typed edges (depth 1-3). Hubs (more than
    hub_threshold links, e.g. much-cited verses, or work nodes) are returned but not expanded unless
    named in expand_hubs; they carry collapsed counts by link type. When more than max_nodes are
    reachable, ein mishpat / parallels / quotations are kept first, then commentary and citations."""
    return q.passage_graph(conn, ref, depth, max_nodes, predicates, hub_threshold, expand_hubs, include_structure)


@tool
def sugya_map(conn, ref: str, include_unverified: bool = False, lens: str | None = None) -> dict:
    """The chavruta analysis of a passage, where one has been run: its argumentative moves
    (mishnah, baraita, statement, question, challenge, answer, support, refutation, resolution,
    teiku…) with speaker, exact Aramaic quote and what each move responds to; threads; disputes
    with each position and how the passage concludes; how each step derives its point (kal
    vachomer, ukimta, proof from a source…); terms; ein mishpat codification per move; reading
    notes. Quotes were checked by code against the text; moves that failed are left out unless
    include_unverified. Pass `lens` (e.g. 'gemara', 'rashi', 'tosafot') to filter to one reading.
    Machine output unless reviewed=true."""
    return q.sugya_map(conn, ref, include_unverified, lens)


@tool
def compare_lenses(conn, ref: str) -> dict:
    """Compare different readings (lenses: gemara, rashi, tosafot, rambam…) stored for `ref`:
    summaries, disputes, inferences, and shared concepts whose definitions differ across readings."""
    return q.compare_lenses(conn, ref)


@tool
def node_claims(conn, node_id: str, predicate: str | None = None, limit: int = 50) -> dict:
    """Claims and ontology links around one node across sugyot. For an authority ('authority:rava'):
    who they challenge, answer, support or refute, disputes held, and linked Sefaria person topic.
    For a term ('term:kal-vachomer'): usage, derivations, broader/narrower hierarchy, per-authority
    definitions, and mapped Sefaria topics. For a Sefaria topic ('topic:prayer'): is_a/displays_under
    hierarchy, linked terms/authorities, and curated 'about' segments with source attribution.
    predicate: holds | challenges | answers | supports | refutes | resolves | derived_via | uses_term | defines.
    Find ids with search_nodes (type authority, term, topic, dispute or sugya)."""
    return q.node_claims(conn, node_id, predicate, limit)


@tool
def dataset_status(conn) -> dict:
    """Which Sefaria export and subset is loaded, row counts, embedding coverage by model and field,
    and segments per category."""
    return q.dataset_status(conn)


# ------------------------------------------------------------------ HTTP plumbing

class BearerAuth(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if request.url.path in ("/health", "/") or not AUTH_TOKEN:
            return await call_next(request)
        got = request.headers.get("authorization", "")
        if not hmac.compare_digest(got.encode(), f"Bearer {AUTH_TOKEN}".encode()):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


async def health(_request: Request) -> Response:
    try:
        with db() as conn:
            conn.execute("select 1")
        return JSONResponse({"ok": True})
    except Exception:  # noqa: BLE001
        return JSONResponse({"ok": False}, status_code=503)


async def rest_list(_request: Request) -> Response:
    out = []
    for name, fn in TOOLS.items():
        ps = inspect.signature(fn).parameters.values()
        out.append({"name": name, "description": inspect.getdoc(fn),
                    "params": {p.name: (None if p.default is inspect.Parameter.empty else p.default) for p in ps},
                    "required": [p.name for p in ps if p.default is inspect.Parameter.empty]})
    return JSONResponse(out)


async def rest_call(request: Request) -> Response:
    name = request.path_params["name"]
    fn = TOOLS.get(name)
    if fn is None:
        return JSONResponse({"error": f"unknown tool {name}", "tools": sorted(TOOLS)}, status_code=404)
    raw = await request.body()
    try:
        args = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError as e:
        return JSONResponse({"error": f"bad json: {e}"}, status_code=400)
    if not isinstance(args, dict):
        return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
    try:
        inspect.signature(fn).bind(**args)
    except TypeError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    try:
        return JSONResponse(await anyio.to_thread.run_sync(functools.partial(fn, **args)))
    except psycopg.errors.QueryCanceled:
        return JSONResponse({"error": f"query exceeded {STATEMENT_TIMEOUT_MS // 1000}s"}, status_code=504)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"error": f"{type(e).__name__}: {e}"}, status_code=500)


def build_app():
    app = mcp.streamable_http_app()
    app.add_middleware(BearerAuth)
    if CORS_ORIGINS:
        app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_methods=["GET", "POST", "OPTIONS"],
                           allow_headers=["authorization", "content-type", "accept", "mcp-protocol-version"])
    app.router.routes.insert(0, Route("/health", health, methods=["GET"]))
    app.router.routes.insert(1, Route("/api/tools", rest_list, methods=["GET"]))
    app.router.routes.insert(2, Route("/api/tools/{name}", rest_call, methods=["POST"]))
    return app


def main() -> None:
    if not AUTH_TOKEN and HOST not in ("127.0.0.1", "localhost"):
        raise SystemExit("set CHAVRUTA_MCP_TOKEN before binding to a non-loopback host")
    print(f"chavruta MCP on http://{HOST}:{PORT}/mcp  (REST: /api/tools, health: /health"
          f"{'' if AUTH_TOKEN else ', no auth: loopback only'})")
    uvicorn.run(build_app(), host=HOST, port=PORT)
