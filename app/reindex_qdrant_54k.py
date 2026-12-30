#!/usr/bin/env python3
"""54k SQLite → Qdrant server (127.0.0.1:6333) — resume-capable reindex."""
from __future__ import annotations

import gc
import json
import os
import sqlite3
import time
import traceback
from datetime import datetime
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

APP = Path.home() / "Library/Application Support/nlp_academic_search"
DB = APP / "processed_academic_data.sqlite3"
LOG = APP / "logs/qdrant_reindex_54k.log"
STATE = APP / "logs/qdrant_reindex_54k.state.json"
COLLECTION = "academic_articles"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BATCH = 48


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(st: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st), encoding="utf-8")
    tmp.replace(STATE)


def main() -> None:
    import torch
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    log("=== 54k QDRANT REINDEX ===")

    con = sqlite3.connect(str(DB), timeout=120)
    con.row_factory = sqlite3.Row
    total = con.execute(
        """SELECT COUNT(*) FROM processed_articles
           WHERE lemmatized_text IS NOT NULL AND TRIM(lemmatized_text) != ''
             AND lemmatized_text != '-'"""
    ).fetchone()[0]

    st = json.loads(STATE.read_text()) if STATE.exists() else {"last_id": 0, "done": 0}
    last_id = int(st.get("last_id", 0))
    done = int(st.get("done", 0))
    log(f"hedef={total} resume last_id={last_id} done={done}")

    if done >= total and last_id > 0:
        # doğrula qdrant
        client = QdrantClient(host="127.0.0.1", port=6333, timeout=60)
        info = client.get_collection(COLLECTION)
        pts = int(info.points_count or 0)
        log(f"zaten tamam görünüyor state={done} qdrant_points={pts}")
        if pts >= total * 0.98:
            log("TAMAM (skip)")
            return

    model = SentenceTransformer(MODEL_NAME)
    client = QdrantClient(host="127.0.0.1", port=6333, timeout=120)
    cur = con.execute(
        """SELECT id, yayin_id, baslik, ozet, yazarlar, yayin_yili, dergi_adi,
                  konular, detected_lang, lemmatized_text
           FROM processed_articles
           WHERE lemmatized_text IS NOT NULL AND TRIM(lemmatized_text) != ''
             AND lemmatized_text != '-' AND id > ?
           ORDER BY id""",
        (last_id,),
    )

    t0 = time.time()
    run0 = done
    while True:
        rows = cur.fetchmany(BATCH)
        if not rows:
            break
        docs = []
        for r in rows:
            baslik = (r["baslik"] or "").strip()
            lem = (r["lemmatized_text"] or "").strip()
            docs.append(f"{baslik}. {lem[:1500]}" if lem else baslik)
        emb = model.encode(
            docs, show_progress_bar=False, normalize_embeddings=True, batch_size=BATCH
        )
        points = []
        for j, r in enumerate(rows):
            pid = int(r["id"])
            try:
                year = int(float(r["yayin_yili"] or 0))
            except Exception:
                year = 0
            points.append(
                PointStruct(
                    id=pid,
                    vector=emb[j].tolist(),
                    payload={
                        "doc_id": str(pid),
                        "yayin_id": str(r["yayin_id"] or ""),
                        "baslik": str(r["baslik"] or "")[:300],
                        "ozet": str(r["ozet"] or "")[:200],
                        "yazarlar": str(r["yazarlar"] or "")[:200],
                        "yayin_yili": year,
                        "dergi_adi": str(r["dergi_adi"] or "")[:120],
                        "discipline": str(r["konular"] or "")[:120],
                        "detected_lang": str(r["detected_lang"] or "tr"),
                    },
                )
            )
        client.upsert(collection_name=COLLECTION, points=points)
        done += len(rows)
        last_id = int(rows[-1]["id"])
        save({"last_id": last_id, "done": done, "total": total})
        newly = done - run0
        if newly % 480 < BATCH or done >= total:
            elapsed = time.time() - t0
            rate = newly / max(elapsed, 1)
            eta = (total - done) / max(rate, 0.01)
            log(
                f"done={done}/{total} ({100 * done / total:.1f}%) "
                f"rate={rate:.1f}/s eta={eta / 60:.1f}m"
            )
        del emb, points, docs
        gc.collect()

    log(f"TAMAM done={done} elapsed={(time.time() - t0) / 60:.1f}m")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("CRASH:\n" + traceback.format_exc())
        raise
