"""A stand-in OpenAI-compatible /embeddings server for tests: feature-hashed bag of words,
1024-d, L2-normalised. Lexical, not semantic, but deterministic and good enough to check
that embedding, storage and vector search are wired correctly.

    python tests/fake_embeddings.py 8765      # serve on 127.0.0.1:8765
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

DIM = 1024
_WORD = re.compile(r"\w+", re.UNICODE)


def vector(text: str) -> list[float]:
    v = [0.0] * DIM
    for w in _WORD.findall(text.lower()):
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0 if (h >> 12) & 1 else -1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class Handler(BaseHTTPRequestHandler):
    calls = 0

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.calls += 1
        data = [{"index": i, "embedding": vector(t)} for i, t in enumerate(body["input"])]
        raw = json.dumps({"data": data, "model": body.get("model")}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


def serve(port: int = 0) -> tuple[HTTPServer, int]:
    srv = HTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


if __name__ == "__main__":
    srv = HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), Handler)
    srv.serve_forever()
