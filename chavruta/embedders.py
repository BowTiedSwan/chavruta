"""Embedding models the corpus can be embedded with, side by side. Each one has an alias for the
command line and a model id stored in kg.embeddings.model; the id encodes everything that changes
the vectors (weights, quantization, input limit, chunking, prefix role), and the full spec is
recorded in kg.embedding_models.

  bge            BAAI bge-m3 through an OpenAI-compatible endpoint (mordiem by default), 1024-d.
                 Multilingual; used for English and, so far, for Hebrew/Aramaic.
  meivin         Meivin-Embed-0.1 (ArieLLL123/Meivin-Embed-0.1), local ONNX, FP32, 256-d.
                 Trained for Hebrew and Jewish Aramaic retrieval (Bavli, Yerushalmi, Biblical);
                 not for English. Texts longer than 256 tokens are cut into 256-token chunks and
                 the chunk vectors averaged ("mean").
  meivin-first   the same, but only the first 256 tokens ("first": plain truncation)
  meivin-int8    the INT8 ONNX export (dynamic quantization), chunked like meivin
  meivin-query   the [QUERY] prefix instead of [PASSAGE], for query-side ablations

Meivin weights are gated on Hugging Face (request access, then `hf auth login`) and under the
Meivin Non-Commercial License 1.0: no use in profit-seeking systems without the author's written
permission. Downloads are pinned to MEIVIN_REVISION. MEIVIN_DIR can point at a local copy instead.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from urllib.parse import urlparse

from chavruta import config

MEIVIN_REPO = "ArieLLL123/Meivin-Embed-0.1"
MEIVIN_REVISION = "2ed0284c54fe1f7f28479003361de04b182e14c6"  # repo head on 2026-10-14
MEIVIN_LICENSE = "Meivin Non-Commercial License 1.0 (no use in profit-seeking systems without written permission)"


@dataclass
class Spec:
    alias: str
    model: str                      # id stored in kg.embeddings.model
    backend: str                    # http | meivin-onnx
    dims: int
    provider: str | None = None
    revision: str | None = None
    file: str | None = None
    max_tokens: int | None = None
    max_chars: int | None = None
    chunking: str = "truncate"      # truncate | first | mean
    max_chunks: int = 16
    role: str = "passage"           # passage | query
    license: str | None = None
    extra: dict = field(default_factory=dict)

    def max_input(self) -> str:
        return f"{self.max_tokens} tokens" if self.max_tokens else f"{self.max_chars} chars"


def specs() -> dict[str, Spec]:
    e = config.env()
    base = e.get("EMBED_BASE_URL", "https://api.mordiem.com/api/v1").rstrip("/")
    rev = e.get("MEIVIN_REVISION", MEIVIN_REVISION)
    tokens = int(e.get("MEIVIN_MAX_TOKENS", "256"))

    def meivin(alias: str, quant: str, chunking: str, role: str) -> Spec:
        model = f"meivin-embed-0.1-{quant}-t{tokens}-{chunking}" + ("-query" if role == "query" else "")
        return Spec(alias, model, "meivin-onnx", 256, provider=MEIVIN_REPO, revision=rev,
                    file=f"seforim-embed-round2-{quant}.onnx", max_tokens=tokens, chunking=chunking,
                    role=role, license=MEIVIN_LICENSE)

    return {
        "bge": Spec("bge", e.get("EMBED_MODEL", "text-embedding-bge-m3"), "http", int(e.get("EMBED_DIMS", "1024")),
                    provider=urlparse(base).netloc or base, max_chars=6000, chunking="truncate",
                    license="MIT (BAAI/bge-m3)", extra={"base_url": base}),
        "meivin": meivin("meivin", "fp32", "mean", "passage"),
        "meivin-first": meivin("meivin-first", "fp32", "first", "passage"),
        "meivin-int8": meivin("meivin-int8", "int8", "mean", "passage"),
        "meivin-query": meivin("meivin-query", "fp32", "mean", "query"),
    }


def get(name: str) -> Spec:
    """An alias ('meivin') or a stored model id ('text-embedding-bge-m3')."""
    s = specs()
    if name in s:
        return s[name]
    for spec in s.values():
        if spec.model == name:
            return spec
    raise SystemExit(f"unknown embedder {name!r}; known: {', '.join(s)}")


def register(conn, spec: Spec) -> None:
    from psycopg.types.json import Jsonb
    cfg = {k: v for k, v in asdict(spec).items() if k not in ("alias", "model", "backend", "provider", "revision",
                                                              "dims", "chunking", "role", "license")}
    conn.execute("""insert into kg.embedding_models (model, alias, backend, provider, revision, dims, max_input,
                                                     chunking, role, license, config)
                    values (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    on conflict (model) do update set alias = excluded.alias, backend = excluded.backend,
                      provider = excluded.provider, revision = excluded.revision, dims = excluded.dims,
                      max_input = excluded.max_input, chunking = excluded.chunking, role = excluded.role,
                      license = excluded.license, config = excluded.config""",
                 [spec.model, spec.alias, spec.backend, spec.provider, spec.revision, spec.dims, spec.max_input(),
                  spec.chunking, spec.role, spec.license, Jsonb(cfg)])


# ---------------------------------------------------------------- backends

class HttpEmbedder:
    """OpenAI-compatible /embeddings (chavruta.embed.embed with retries and credit detection)."""

    def __init__(self, spec: Spec, client=None):
        import httpx

        from chavruta.embed import settings
        self.spec = spec
        self.cfg = {**settings(), "model": spec.model, "dims": spec.dims}
        self.client = client or httpx.Client(timeout=120)

    def embed(self, texts: list[str]) -> list[list[float]]:
        from chavruta.embed import embed
        return embed([t[: self.spec.max_chars] for t in texts], self.cfg, self.client)


class MeivinEmbedder:
    """Meivin ONNX export: one sequence per call, [PASSAGE]/[QUERY] prefix as a learned special
    token, pooling, projection and L2 normalization inside the graph. Long texts are split on token
    boundaries into windows that fit the limit with the prefix; 'mean' averages the window vectors
    and renormalizes, 'first' keeps the first window."""

    PREFIX = {"passage": "[PASSAGE]", "query": "[QUERY]"}

    def __init__(self, spec: Spec, tokenizer=None, session=None):
        import numpy as np
        self.np = np
        self.spec = spec
        if tokenizer is None or session is None:
            tokenizer, session = self._load(spec)
        self.tok = tokenizer
        self.session = session
        self.prefix = self.PREFIX[spec.role]
        self.tok.no_truncation()
        self.overhead = len(self.tok.encode(self.prefix, add_special_tokens=True).ids)
        self.budget = max(1, spec.max_tokens - self.overhead)
        self.stats = {"texts": 0, "chunks": 0, "chunked_texts": 0, "capped_texts": 0}

    @staticmethod
    def _load(spec: Spec):
        import os

        import onnxruntime as ort
        from tokenizers import Tokenizer
        local = config.env().get("MEIVIN_DIR")
        if local:
            tok_path, model_path = os.path.join(local, "tokenizer.json"), os.path.join(local, spec.file)
        else:
            from huggingface_hub import hf_hub_download
            try:
                tok_path = hf_hub_download(spec.provider, "tokenizer.json", revision=spec.revision, token=True)
                model_path = hf_hub_download(spec.provider, spec.file, revision=spec.revision, token=True)
            except Exception as e:  # gated repo: access not granted, or not logged in
                raise SystemExit(f"cannot download {spec.provider}@{spec.revision[:7]} ({type(e).__name__}: {e}). "
                                 "Request access on the model page, then run `hf auth login`, or set MEIVIN_DIR.")
        return Tokenizer.from_file(tok_path), ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    def windows(self, text: str) -> list[str]:
        enc = self.tok.encode(text, add_special_tokens=False)
        n = len(enc.ids)
        if n <= self.budget:
            return [text]
        spans = []
        for i in range(0, n, self.budget):
            a, b = enc.offsets[i][0], enc.offsets[min(i + self.budget, n) - 1][1]
            spans.append(text[a:b])
        return spans

    def _one(self, text: str):
        np = self.np
        enc = self.tok.encode(f"{self.prefix} {text}", add_special_tokens=True)
        ids, mask = enc.ids[: self.spec.max_tokens], enc.attention_mask[: self.spec.max_tokens]
        out = self.session.run(["embedding"], {"input_ids": np.asarray([ids], dtype=np.int64),
                                               "attention_mask": np.asarray([mask], dtype=np.int64)})
        return np.asarray(out[0][0], dtype=np.float32)

    def embed(self, texts: list[str]) -> list[list[float]]:
        np = self.np
        out = []
        for text in texts:
            spans = self.windows(text)
            self.stats["texts"] += 1
            if len(spans) > 1:
                self.stats["chunked_texts"] += 1
            if self.spec.chunking in ("first", "truncate"):
                spans = spans[:1]
            elif len(spans) > self.spec.max_chunks:
                self.stats["capped_texts"] += 1
                spans = spans[: self.spec.max_chunks]
            vecs = np.stack([self._one(s) for s in spans])
            self.stats["chunks"] += len(spans)
            v = vecs.mean(axis=0)
            v = v / (np.linalg.norm(v) or 1.0)
            if len(v) != self.spec.dims:
                raise RuntimeError(f"{self.spec.model}: got {len(v)} dims, want {self.spec.dims}")
            out.append([float(x) for x in v])
        return out


def make(spec: Spec):
    if spec.backend == "http":
        return HttpEmbedder(spec)
    if spec.backend == "meivin-onnx":
        return MeivinEmbedder(spec)
    raise SystemExit(f"unknown backend {spec.backend!r}")


def describe(conn, models: list[str]) -> list[dict]:
    """Registry rows for the run manifest (falls back to the in-code spec for unregistered ids)."""
    from psycopg.rows import tuple_row
    rows = {r[0]: r for r in conn.cursor(row_factory=tuple_row).execute(
        """select model, alias, backend, provider, revision, dims, max_input, chunking, role, license, config
           from kg.embedding_models where model = any(%s)""", [models]).fetchall()} if models else {}
    out = []
    for m in models:
        if m in rows:
            r = rows[m]
            out.append(dict(zip(("model", "alias", "backend", "provider", "revision", "dims", "max_input", "chunking",
                                 "role", "license", "config"), r)))
        else:
            try:
                s = get(m)
                out.append({**{k: v for k, v in asdict(s).items() if k != "extra"}, "registered": False})
            except SystemExit:
                out.append({"model": m, "registered": False})
    return json.loads(json.dumps(out, default=str))
