"""Run log: every embed, eval and agent run writes runs/<time>-<kind>-<label>.json with what
produced it, and a line in runs/index.jsonl.

    python -m chavruta.runs list [--kind eval]            # recent runs, newest last
    python -m chavruta.runs show <run>                    # one run's manifest and results
    python -m chavruta.runs compare <run> <run> [...]     # eval metrics side by side, with deltas

<run> is a file path, a file name, or an index from `list` (-1 = latest). Old result files from
eval/results/ (before run logging) can be compared too; they lack a manifest.

The manifest records: git commit and whether the tree had uncommitted changes, Python and
package versions, the loaded dataset version (Sefaria export, subset, license policy), every
embedding model involved with its full spec from kg.embedding_models, the LLM settings (no keys)
when relevant, md5 and size of the eval files, and the command-line parameters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from chavruta import config

RUNS = config.REPO / "runs"


def runs_dir() -> Path:
    """CHAVRUTA_RUNS_DIR overrides runs/ (tests use it)."""
    d = config.env().get("CHAVRUTA_RUNS_DIR")
    return Path(d) if d else RUNS
PACKAGES = ("psycopg", "httpx", "pydantic", "numpy", "onnxruntime", "tokenizers", "huggingface_hub", "mcp")
SECRET_WORDS = ("key", "token", "password", "secret")


def git() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=config.REPO, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = run("rev-parse", "HEAD")
    return {"commit": commit or None, "dirty": bool(run("status", "--porcelain")) if commit else None}


def packages() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def file_info(paths: list[Path]) -> dict:
    out = {}
    for p in paths:
        if p.exists():
            data = p.read_bytes()
            out[p.name] = {"md5": hashlib.md5(data).hexdigest(), "lines": data.count(b"\n")}
    return out


def clean(params: dict) -> dict:
    return {k: (v if not any(w in k.lower() for w in SECRET_WORDS) else "<redacted>")
            for k, v in json.loads(json.dumps(params, default=str)).items()}


def manifest(conn, kind: str, models: list[str] | None = None, params: dict | None = None,
             files: list[Path] | None = None, llm=None) -> dict:
    from chavruta.embedders import describe
    m = {"kind": kind, "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git": git(),
         "python": platform.python_version(), "platform": platform.platform(), "packages": packages()}
    if conn is not None:
        from psycopg.rows import dict_row
        with conn.cursor(row_factory=dict_row) as cur:
            row = cur.execute("""select id, loaded_at, subset, license_policy, loader_version,
                                        export->>'links_updated' as export_updated, row_counts
                                 from kg.dataset_versions order by id desc limit 1""").fetchone()
        m["dataset"] = json.loads(json.dumps(row, default=str)) if row else None
        m["embedding_models"] = describe(conn, models or [])
    if llm is not None:
        s = llm.s
        m["llm"] = {"base_url": s.base, "model": s.model, "tool_choice": s.tool_choice, "temperature": s.temperature,
                    "max_tokens": s.max_tokens, "max_tokens_field": s.max_tokens_field}
    if files:
        m["files"] = file_info(files)
    if params:
        m["params"] = clean(params)
    return m


def save(conn, kind: str, results: dict, label: str | None = None, models: list[str] | None = None,
         params: dict | None = None, files: list[Path] | None = None, llm=None, summary: dict | None = None,
         runs_dir: Path | None = None) -> Path:
    d = runs_dir or globals()["runs_dir"]()
    d.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name = f"{stamp}-{kind}" + (f"-{_slug(label)}" if label else "")
    path = d / f"{name}.json"
    n = 1
    while path.exists():
        n += 1
        path = d / f"{name}-{n}.json"
    doc = {"manifest": manifest(conn, kind, models, params, files, llm), "label": label, "results": results}
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, default=str) + "\n")
    line = {"file": path.name, "kind": kind, "label": label, "at": doc["manifest"]["at"],
            "commit": (doc["manifest"]["git"].get("commit") or "")[:9], "models": models or [],
            "summary": summary if summary is not None else _summary(kind, results)}
    with (d / "index.jsonl").open("a") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
    return path


def _slug(s: str) -> str:
    import re
    return re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()[:60]


def _summary(kind: str, results: dict) -> dict:
    if kind == "eval":
        return {f"{st}/{m}": {k: r.get(k) for k in ("hit@10", "mrr@10", "recall@10")}
                for st, res in results.items() if isinstance(res, dict)
                for m, r in res.items() if not m.startswith("_") and isinstance(r, dict)}
    return {k: v for k, v in results.items() if isinstance(v, (int, float, str))}


# ---------------------------------------------------------------- reading

def index(runs_dir: Path | None = None) -> list[dict]:
    p = (runs_dir or globals()["runs_dir"]()) / "index.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def resolve(ref: str, runs_dir: Path | None = None) -> Path:
    d = runs_dir or globals()["runs_dir"]()
    if ref.lstrip("-").isdigit():
        rows = index(d)
        return d / rows[int(ref)]["file"]
    p = Path(ref)
    for cand in (p, d / ref, d / f"{ref}.json", config.REPO / ref):
        if cand.exists():
            return cand
    hits = sorted(d.glob(f"*{ref}*.json"))
    if len(hits) == 1:
        return hits[0]
    raise SystemExit(f"no single run matches {ref!r}" + (f": {[h.name for h in hits]}" if hits else ""))


def load(ref: str, runs_dir: Path | None = None) -> tuple[str, dict]:
    p = resolve(ref, runs_dir)
    doc = json.loads(p.read_text())
    if "manifest" not in doc:  # eval/results file from before run logging
        doc = {"manifest": {"kind": "eval", "legacy": True, "params": {k: v for k, v in doc.items() if k != "results"}},
               "label": p.stem, "results": doc.get("results", {})}
    return p.name, doc


COLS = ("hit@1", "hit@10", "recall@10", "recall@20", "mrr@10")


def _compare_extraction(docs: list[tuple[str, dict]]) -> str:
    out = []
    for i, (name, d) in enumerate(docs):
        man = d["manifest"]
        agg = d["results"].get("aggregate", {})
        out.append(f"[{i}] {name}  commit {(man.get('git') or {}).get('commit', '')[:9] or '-'}"
                   f"{' (uncommitted changes)' if (man.get('git') or {}).get('dirty') else ''}  "
                   f"models: {', '.join(agg.get('models') or ['-'])}  "
                   f"pipeline: {', '.join(agg.get('pipeline_versions') or ['-'])}")

    def flat(agg: dict) -> dict[str, float | None]:
        return {
            "quote": agg.get("quote_pass"),
            "middot": agg.get("middot_pass"),
            "move_f1": (agg.get("move_kind") or {}).get("f1"),
            "spk_f1": (agg.get("speaker") or {}).get("f1"),
            "disp_f1": (agg.get("dispute") or {}).get("f1"),
            "disp_st": (agg.get("dispute") or {}).get("status_accuracy"),
            "inf_f1": (agg.get("inference") or {}).get("f1"),
            "formal_r": (agg.get("formal_middot") or {}).get("recall"),
            "conc_r": (agg.get("concepts") or {}).get("recall"),
        }

    cols = ("quote", "middot", "move_f1", "spk_f1", "disp_f1", "disp_st", "inf_f1", "formal_r", "conc_r")
    out.append("\nextraction")
    out.append("| run | label | sugyot | " + " | ".join(cols) + " |")
    out.append("|---" * (len(cols) + 3) + "|")
    base = flat(docs[0][1]["results"].get("aggregate", {}))
    for i, (_, d) in enumerate(docs):
        agg = d["results"].get("aggregate", {})
        row = flat(agg)
        cells = []
        for c in cols:
            v, ref = row.get(c), base.get(c)
            cells.append("-" if v is None else f"{v}" + (f" ({v - ref:+.3f})" if ref is not None and i else ""))
        out.append(f"| [{i}] | {d.get('label') or '-'} | {agg.get('sugyot')} | " + " | ".join(cells) + " |")
    out.append("\nDeltas are against run [0].")
    return "\n".join(out)


def compare(refs: list[str], runs_dir: Path | None = None, cols=COLS) -> str:
    docs = [load(r, runs_dir) for r in refs]
    if all((d["manifest"].get("kind") == "extraction") for _, d in docs):
        return _compare_extraction(docs)
    out = []
    for i, (name, d) in enumerate(docs):
        man = d["manifest"]
        models = ", ".join(f"{e.get('model')} ({e.get('dims')}-d)" for e in man.get("embedding_models", [])) or "-"
        out.append(f"[{i}] {name}  commit {(man.get('git') or {}).get('commit', '')[:9] or '-'}"
                   f"{' (uncommitted changes)' if (man.get('git') or {}).get('dirty') else ''}  models: {models}")
    sets = sorted({s for _, d in docs for s in d["results"] if isinstance(d["results"][s], dict)})
    for st in sets:
        out.append(f"\n{st}")
        out.append("| run | method | queries | " + " | ".join(cols) + " |")
        out.append("|---" * (len(cols) + 3) + "|")
        base: dict[str, dict] = {}
        for i, (_, d) in enumerate(docs):
            for m, r in (d["results"].get(st) or {}).items():
                if m.startswith("_") or not isinstance(r, dict):
                    continue
                cells = []
                for c in cols:
                    v = r.get(c)
                    ref = base.get(m, {}).get(c)
                    cells.append("-" if v is None else f"{v}" + (f" ({v - ref:+.3f})" if ref is not None and i else ""))
                out.append(f"| [{i}] | {m} | {r.get('queries')} | " + " | ".join(cells) + " |")
                if i == 0:
                    base[m] = r
        firsts = {}
        for i, (_, d) in enumerate(docs):
            for m, r in (d["results"].get(st) or {}).items():
                if not m.startswith("_") and isinstance(r, dict) and r.get("recall@10_by_work"):
                    firsts.setdefault(m, []).append((i, r["recall@10_by_work"]))
        for m, rows in firsts.items():
            for i, by in rows:
                out.append(f"  [{i}] {m} recall@10 by work: {by}")
    out.append("\nDeltas are against run [0] for the same method label.")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--kind")
    ls.add_argument("-n", type=int, default=20)
    sh = sub.add_parser("show")
    sh.add_argument("run")
    cp = sub.add_parser("compare")
    cp.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        rows = [r for r in index() if not a.kind or r["kind"] == a.kind]
        all_rows = index()
        for r in rows[-a.n:]:
            i = all_rows.index(r)
            print(f"{i:>4}  {r['at']}  {r['kind']:6} {r.get('label') or '':28} {r.get('commit') or '':9} {', '.join(r.get('models') or [])}")
        return 0
    if a.cmd == "show":
        name, doc = load(a.run)
        print(name)
        print(json.dumps(doc, ensure_ascii=False, indent=2)[:20000])
        return 0
    print(compare(a.runs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
