#!/usr/bin/env python3
"""54k → 60k: 179k yedekten id 54005..60004 kopyala + Qdrant upsert."""
from __future__ import annotations

import gc
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

APP = Path.home() / "Library/Application Support/nlp_academic_search"
DB = APP / "processed_academic_data.sqlite3"
BAK = APP / "processed_academic_data.sqlite3.179k.bak"
LOG = APP / "logs/expand_60k.log"
STATE = APP / "logs/expand_60k_qdrant.state.json"
COLLECTION = "academic_articles"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
ID_FROM, ID_TO = 54005, 60004  # inclusive → +6000
BATCH = 48


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def copy_rows() -> int:
    if not BAK.exists():
        raise FileNotFoundError(BAK)
    src = sqlite3.connect(f"file:{BAK}?mode=ro", uri=True)
    dst = sqlite3.connect(str(DB), timeout=120)
    cols = [r[1] for r in dst.execute("pragma table_info(processed_articles)")]
    col_list = ", ".join(cols)
    placeholders = ", ".join(["?"] * len(cols))
    existing = dst.execute(
        "select count(*) from processed_articles where id between ? and ?",
        (ID_FROM, ID_TO),
    ).fetchone()[0]
    if existing >= (ID_TO - ID_FROM + 1):
        log(f"sqlite zaten dolu existing={existing}")
        dst.close()
        src.close()
        return existing

    rows = src.execute(
        f"select {col_list} from processed_articles where id between ? and ?",
        (ID_FROM, ID_TO),
    ).fetchall()
    log(f"kopyalanacak={len(rows)} cols={len(cols)}")
    dst.executemany(
        f"insert or replace into processed_articles ({col_list}) values ({placeholders})",
        rows,
    )
    dst.commit()
    n = dst.execute("select count(*) from processed_articles").fetchone()[0]
    log(f"sqlite_total={n}")
    dst.close()
    src.close()
    return len(rows)


def index_qdrant() -> None:
    import torch
    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    con = sqlite3.connect(str(DB), timeout=120)
    con.row_factory = sqlite3.Row
    st = json.loads(STATE.read_text()) if STATE.exists() else {"last_id": ID_FROM - 1}
    last_id = max(int(st.get("last_id", ID_FROM - 1)), ID_FROM - 1)
    total = ID_TO - ID_FROM + 1
    done_base = max(0, last_id - (ID_FROM - 1))
    log(f"qdrant index resume last_id={last_id} done≈{done_base}/{total}")

    model = SentenceTransformer(MODEL_NAME)
    client = QdrantClient(host="127.0.0.1", port=6333, timeout=120)
    cur = con.execute(
        """SELECT id, yayin_id, baslik, ozet, yazarlar, yayin_yili, dergi_adi,
                  konular, detected_lang, lemmatized_text
           FROM processed_articles
           WHERE id > ? AND id <= ?
             AND lemmatized_text IS NOT NULL AND TRIM(lemmatized_text) != ''
             AND lemmatized_text != '-'
           ORDER BY id""",
        (last_id, ID_TO),
    )
    t0 = time.time()
    done = done_base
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
        STATE.write_text(json.dumps({"last_id": last_id, "done": done, "total": total}))
        if done % 480 < BATCH or last_id >= ID_TO:
            elapsed = time.time() - t0
            rate = (done - done_base) / max(elapsed, 1)
            log(f"qdrant done={done}/{total} last_id={last_id} rate={rate:.1f}/s")
        del emb, points, docs
        gc.collect()
    log("qdrant TAMAM")


def main() -> None:
    log("=== EXPAND 60k ===")
    copy_rows()
    index_qdrant()
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    n = con.execute("select count(*) from processed_articles").fetchone()[0]
    log(f"final sqlite={n}")


if __name__ == "__main__":
    main()
