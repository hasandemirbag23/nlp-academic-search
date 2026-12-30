#!/usr/bin/env python3
"""Canlı API benchmark — P@K / MRR / must-term coverage.

Kullanım:
  python run_benchmark_api.py
  python run_benchmark_api.py --top-k 10 --out benchmark_v2_results.json
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path


def fold(s: str) -> str:
    s = (s or "").lower()
    for a, b in (("â", "a"), ("î", "i"), ("û", "u"), ("ê", "e"), ("ô", "o")):
        s = s.replace(a, b)
    return s


def hit(text: str, term: str) -> bool:
    t = fold(text)
    w = fold(term)
    if not w:
        return False
    if w in t:
        return True
    # basit ek toleransı
    for suf in ("in", "ın", "un", "ün", "i", "ı", "u", "ü", "ler", "lar"):
        if len(w) >= 4 and (w + suf) in t:
            return True
    return False


def is_relevant(doc: dict, must: list[str], nice: list[str] | None = None) -> bool:
    blob = f"{doc.get('title', '')} {doc.get('summary_preview', '')} {doc.get('discipline', '')}"
    if not all(hit(blob, m) for m in must):
        return False
    if nice:
        # nice opsiyonel — en az 0; must yeterli
        pass
    return True


def search(api: str, query: str, top_k: int) -> dict:
    req = urllib.request.Request(
        f"{api.rstrip('/')}/search",
        data=json.dumps({"query": query, "top_k": top_k, "use_hybrid": True}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read())


def metrics(results: list, must: list[str], nice: list[str], k: int) -> dict:
    top = results[:k]
    if not top:
        return {"p_at_k": 0.0, "mrr": 0.0, "n": 0, "hits": 0}
    flags = [is_relevant(d, must, nice) for d in top]
    hits = sum(flags)
    mrr = 0.0
    for i, ok in enumerate(flags, 1):
        if ok:
            mrr = 1.0 / i
            break
    return {"p_at_k": hits / k, "mrr": mrr, "n": len(top), "hits": hits}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8001")
    ap.add_argument("--queries", default="benchmark_v2_queries.json")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    qpath = root / args.queries
    queries = json.loads(qpath.read_text(encoding="utf-8"))

    # health
    with urllib.request.urlopen(f"{args.api}/", timeout=10) as r:
        health = json.loads(r.read())
    print(
        f"API indexed={health.get('indexed_articles')} "
        f"top_k={args.top_k} queries={len(queries)}"
    )

    rows = []
    t0 = time.time()
    for q in queries:
        data = search(args.api, q["query"], args.top_k)
        results = data.get("results") or []
        m = metrics(results, q["must"], q.get("nice") or [], args.top_k)
        row = {
            "id": q["id"],
            "query": q["query"],
            "must": q["must"],
            **m,
            "elapsed_ms": (data.get("stats") or {}).get("elapsed_ms"),
            "top1": (results[0].get("title") if results else "")[:80],
        }
        rows.append(row)
        print(
            f"[{q['id']:02d}] P@{args.top_k}={m['p_at_k']:.2f} "
            f"MRR={m['mrr']:.2f} hits={m['hits']}/{m['n']} | {q['query'][:40]}"
        )

    n = len(rows) or 1
    mean_p = sum(r["p_at_k"] for r in rows) / n
    mean_mrr = sum(r["mrr"] for r in rows) / n
    summary = {
        "ts": datetime.now().isoformat(timespec="seconds"),
        "indexed_articles": health.get("indexed_articles"),
        "top_k": args.top_k,
        "mean_p_at_k": round(mean_p, 4),
        "mean_mrr": round(mean_mrr, 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "rows": rows,
    }
    out = Path(args.out) if args.out else root / f"benchmark_v2_{health.get('indexed_articles')}.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\nÖZET mean P@{args.top_k}={mean_p:.3f} mean MRR={mean_mrr:.3f} "
        f"→ {out}"
    )


if __name__ == "__main__":
    main()
