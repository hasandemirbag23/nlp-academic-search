#!/usr/bin/env python3
"""
50K collect → NLP merge + özetten ön işleme + (opsiyonel) Qdrant.

- Eski processed satırları korunur (lemma varsa tekrar işlenmez)
- Yeni collect kayıtları eklenir
- pdf_dosya_yolu boş bırakılır (online TRDizin linki kullanılır)
- Ara DB /tmp'de; bitince Desktop'a kopyalanır
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

# --- yollar ---
DESKTOP = Path("/Users/hasan/Desktop/nlp_academic_search")
WORK = Path("/tmp/trdizin_nlp")
COLLECT_SRC = DESKTOP / "akademik_collect.sqlite3"
NLP_SRC = DESKTOP / "processed_academic_data.sqlite3"
WORK_DB = WORK / "processed_work.sqlite3"
LOG = WORK / "nlp_merge.log"
BATCH = 24  # Stanza bellek/süre dengesi


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def copy_with_retry(src: Path, dst: Path, tries: int = 8) -> None:
    last = None
    for i in range(tries):
        try:
            shutil.copy2(src, dst)
            return
        except OSError as e:
            last = e
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"copy fail {src}→{dst}: {last}")


def connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), timeout=120)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.row_factory = sqlite3.Row
    return con


def ensure_schema(con: sqlite3.Connection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS processed_articles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            yayin_id TEXT UNIQUE,
            doi TEXT,
            baslik TEXT,
            ozet TEXT,
            yazarlar TEXT,
            yayin_yili TEXT,
            dergi_adi TEXT,
            pdf_dosya_yolu TEXT,
            anahtar_kelimeler TEXT,
            konular TEXT,
            detected_lang TEXT,
            cleaned_raw_text TEXT,
            lemmatized_text TEXT,
            readability_score REAL,
            ttr REAL,
            avg_words_per_sentence REAL,
            avg_word_length REAL
        )
        """
    )
    # eski DB'de eksik kolon varsa ekle
    cols = {r[1] for r in con.execute("PRAGMA table_info(processed_articles)")}
    for col, typ in [
        ("detected_lang", "TEXT"),
        ("cleaned_raw_text", "TEXT"),
        ("lemmatized_text", "TEXT"),
        ("readability_score", "REAL"),
        ("ttr", "REAL"),
        ("avg_words_per_sentence", "REAL"),
        ("avg_word_length", "REAL"),
        ("pdf_dosya_yolu", "TEXT"),
        ("anahtar_kelimeler", "TEXT"),
        ("konular", "TEXT"),
    ]:
        if col not in cols:
            con.execute(f"ALTER TABLE processed_articles ADD COLUMN {col} {typ}")
    con.execute(
        "CREATE INDEX IF NOT EXISTS idx_pa_yayin ON processed_articles(yayin_id)"
    )
    con.commit()


def assign_missing_ids(con: sqlite3.Connection) -> int:
    """Eski pandas şemasında id PK değil → NULL id'leri doldur."""
    null_n = con.execute(
        "SELECT COUNT(*) FROM processed_articles WHERE id IS NULL"
    ).fetchone()[0]
    if not null_n:
        return 0
    # rowid benzersiz; mevcut max(id) ile çakışmasın
    con.execute(
        """
        UPDATE processed_articles
        SET id = rowid
        WHERE id IS NULL
        """
    )
    # çakışma varsa (nadir) kaydır
    dups = con.execute(
        """
        SELECT id, COUNT(*) c FROM processed_articles
        WHERE id IS NOT NULL GROUP BY id HAVING c > 1
        """
    ).fetchall()
    if dups:
        mx = con.execute("SELECT MAX(id) FROM processed_articles").fetchone()[0] or 0
        for did, _ in dups:
            rows = con.execute(
                "SELECT rowid FROM processed_articles WHERE id=? ORDER BY rowid",
                (did,),
            ).fetchall()
            for extra in rows[1:]:
                mx += 1
                con.execute(
                    "UPDATE processed_articles SET id=? WHERE rowid=?",
                    (mx, extra[0]),
                )
    con.commit()
    return null_n


def merge_collect(con: sqlite3.Connection, collect_path: Path) -> int:
    src = connect(collect_path)
    existing = {
        str(r[0])
        for r in con.execute(
            "SELECT yayin_id FROM processed_articles WHERE yayin_id IS NOT NULL"
        )
    }
    rows = src.execute(
        """
        SELECT yayin_id, doi, baslik, ozet, yazarlar, yayin_yili, dergi_adi,
               anahtar_kelimeler, konular
        FROM makaleler
        """
    ).fetchall()
    src.close()

    mx = con.execute(
        "SELECT COALESCE(MAX(id), 0) FROM processed_articles WHERE id IS NOT NULL"
    ).fetchone()[0]
    next_id = int(mx) + 1

    added = 0
    for r in rows:
        yid = str(r["yayin_id"] or "").strip()
        if not yid or yid in existing:
            continue
        con.execute(
            """
            INSERT INTO processed_articles (
                id, yayin_id, doi, baslik, ozet, yazarlar, yayin_yili, dergi_adi,
                pdf_dosya_yolu, anahtar_kelimeler, konular
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                next_id,
                yid,
                r["doi"],
                r["baslik"],
                r["ozet"],
                r["yazarlar"],
                r["yayin_yili"],
                r["dergi_adi"],
                None,
                r["anahtar_kelimeler"],
                r["konular"],
            ),
        )
        next_id += 1
        existing.add(yid)
        added += 1
        if added % 2000 == 0:
            con.commit()
            log(f"  merge ilerleme: +{added}")
    con.commit()
    return added


def pending_ids(con: sqlite3.Connection) -> list[int]:
    cur = con.execute(
        """
        SELECT id FROM processed_articles
        WHERE id IS NOT NULL
          AND ozet IS NOT NULL AND TRIM(ozet) != ''
          AND (lemmatized_text IS NULL OR TRIM(lemmatized_text) = '')
        ORDER BY id
        """
    )
    out = []
    for r in cur.fetchall():
        try:
            out.append(int(r[0]))
        except (TypeError, ValueError):
            continue
    return out


def run_nlp(con: sqlite3.Connection, limit: int = 0) -> None:
    # imports (venv paketleri)
    import ftfy
    import stanza
    from langdetect import DetectorFactory, detect
    from collections import Counter
    import re
    import unicodedata

    DetectorFactory.seed = 0

    # preprocessing'teki mantığın sade kopyası
    TR_BASE = {
        "acaba", "ama", "aslında", "az", "bazı", "belki", "biri", "birkaç", "birşey",
        "biz", "bu", "çok", "çünkü", "da", "daha", "de", "diye", "eğer", "en", "gibi",
        "hem", "her", "hiç", "için", "ile", "ise", "ki", "mı", "mu", "mü", "ne",
        "neden", "o", "ve", "veya", "ya", "yani", "yine", "olan", "olarak", "kadar",
    }
    EN_BASE = {
        "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
        "of", "as", "by", "with", "from", "is", "are", "was", "were", "be", "been",
        "this", "that", "it", "its", "we", "you", "they", "he", "she", "not", "no",
    }

    def safe_lower(text: str, lang: str) -> str:
        if not text:
            return ""
        if lang == "tr":
            text = (
                text.replace("İ", "i")
                .replace("I", "ı")
                .replace("Ğ", "ğ")
                .replace("Ü", "ü")
                .replace("Ş", "ş")
                .replace("Ö", "ö")
                .replace("Ç", "ç")
            )
            return text.lower()
        return text.lower()

    def clean_text(text: str, lang: str) -> str:
        if not text:
            return ""
        text = ftfy.fix_text(str(text))
        text = unicodedata.normalize("NFC", text)
        text = safe_lower(text, lang)
        text = re.sub(r"[^\w\s]", " ", text)
        return " ".join(text.split())

    def detect_lang(text: str) -> str:
        if not text or len(text.strip()) < 10:
            return "tr"
        try:
            return "tr" if detect(text) == "tr" else "en"
        except Exception:
            return "tr"

    def syllables_tr(w: str) -> int:
        return max(1, sum(1 for c in w if c in "aeıioöuüAEIİOÖUÜ"))

    def syllables_en(w: str) -> int:
        w = w.lower()
        if len(w) <= 3:
            return 1
        w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
        w = re.sub(r"^y", "", w)
        return max(1, len(re.findall(r"[aeiouy]{1,2}", w)))

    def metrics(text: str, lang: str) -> tuple:
        if not text or not str(text).strip():
            return 0.0, 0.0, 0.0, 0.0
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        ns = max(1, len(sentences))
        words = re.findall(r"\b\w+\b", text)
        nw = len(words)
        if nw == 0:
            return 0.0, 0.0, 0.0, 0.0
        aws = nw / ns
        awl = sum(len(w) for w in words) / nw
        ttr = len({w.lower() for w in words}) / nw
        if lang == "tr":
            asw = sum(syllables_tr(w) for w in words) / nw
            score = 198.825 - 40.175 * asw - 2.610 * aws
        else:
            asw = sum(syllables_en(w) for w in words) / nw
            score = 206.835 - 1.015 * aws - 84.6 * asw
        return round(score, 2), round(ttr, 4), round(aws, 2), round(awl, 2)

    ids = pending_ids(con)
    if limit > 0:
        ids = ids[:limit]
    total = len(ids)
    log(f"NLP bekleyen: {total} (batch={BATCH})")
    if total == 0:
        return

    log("Stanza modelleri yükleniyor...")
    try:
        stanza.download("tr", processors="tokenize,mwt,pos,lemma", verbose=False)
        stanza.download("en", processors="tokenize,pos,lemma", verbose=False)
    except Exception as e:
        log(f"Stanza download uyarı: {e}")

    nlp_tr = stanza.Pipeline(
        "tr", processors="tokenize,mwt,pos,lemma", use_gpu=False, verbose=False
    )
    nlp_en = stanza.Pipeline(
        "en", processors="tokenize,pos,lemma", use_gpu=False, verbose=False
    )

    # stopword genişletme: örneklem
    sample = con.execute(
        "SELECT ozet FROM processed_articles WHERE ozet IS NOT NULL LIMIT 3000"
    ).fetchall()
    tr_cnt, en_cnt = Counter(), Counter()
    for (oz,) in sample:
        lang = detect_lang(oz or "")
        words = clean_text(oz or "", lang).split()
        (tr_cnt if lang == "tr" else en_cnt).update(words)
    tr_extra = [w for w, _ in tr_cnt.most_common(80) if w not in TR_BASE and len(w) > 2][:25]
    en_extra = [w for w, _ in en_cnt.most_common(80) if w not in EN_BASE and len(w) > 2][:25]
    tr_stop = TR_BASE | set(tr_extra)
    en_stop = EN_BASE | set(en_extra)

    def lemma_batch(texts: list[str], lang: str) -> tuple[list[str], list[str]]:
        cleaned = [clean_text(t, lang) for t in texts]
        nlp = nlp_tr if lang == "tr" else nlp_en
        stops = tr_stop if lang == "tr" else en_stop
        docs = [stanza.Document([], text=t) for t in cleaned]
        out = nlp(docs)
        lems = []
        for doc in out:
            lemmas = []
            for sent in doc.sentences:
                for word in sent.words:
                    raw = word.lemma or word.text or ""
                    lc = safe_lower(raw.strip(), lang)
                    if lc and lc not in stops and len(lc) > 1:
                        lemmas.append(lc)
            lems.append(" ".join(lemmas))
        return cleaned, lems

    t0 = time.time()
    done = 0
    for i in range(0, total, BATCH):
        chunk_ids = ids[i : i + BATCH]
        placeholders = ",".join("?" * len(chunk_ids))
        rows = con.execute(
            f"SELECT id, ozet FROM processed_articles WHERE id IN ({placeholders})",
            chunk_ids,
        ).fetchall()
        # dil grupla
        by_lang = {"tr": [], "en": []}
        for r in rows:
            lang = detect_lang(r["ozet"] or "")
            by_lang[lang].append(r)

        for lang, group in by_lang.items():
            if not group:
                continue
            texts = [g["ozet"] or "" for g in group]
            cleaned, lems = lemma_batch(texts, lang)
            for g, ctxt, ltxt in zip(group, cleaned, lems):
                rs, ttr, aws, awl = metrics(g["ozet"] or "", lang)
                con.execute(
                    """
                    UPDATE processed_articles SET
                      detected_lang=?,
                      cleaned_raw_text=?,
                      lemmatized_text=?,
                      readability_score=?,
                      ttr=?,
                      avg_words_per_sentence=?,
                      avg_word_length=?
                    WHERE id=?
                    """,
                    (lang, ctxt, ltxt, rs, ttr, aws, awl, g["id"]),
                )
        con.commit()
        done += len(chunk_ids)
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else 0
        if done % (BATCH * 5) == 0 or done == total or done <= BATCH:
            log(
                f"NLP {done}/{total} ({100*done/total:.1f}%) "
                f"rate={rate:.2f}/s ETA={eta/3600:.1f}h"
            )
        # ara kayıt Desktop'a (seyrek)
        if done % 2000 == 0:
            try:
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                copy_with_retry(WORK_DB, DESKTOP / "processed_academic_data.sqlite3")
                log("Ara kopya Desktop'a yazıldı")
            except Exception as e:
                log(f"Ara kopya uyarı: {e}")


def run_qdrant(con: sqlite3.Connection) -> None:
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        VectorParams,
        PointStruct,
        PayloadSchemaType,
    )

    qpath = str(DESKTOP / "qdrant_db")
    lock = Path(qpath) / ".lock"
    if lock.exists():
        try:
            lock.unlink()
        except OSError:
            pass

    rows = con.execute(
        """
        SELECT id, yayin_id, baslik, ozet, yazarlar, yayin_yili, dergi_adi,
               konular, detected_lang, lemmatized_text
        FROM processed_articles
        WHERE lemmatized_text IS NOT NULL AND TRIM(lemmatized_text) != ''
        """
    ).fetchall()
    log(f"Qdrant indeks: {len(rows)} makale")
    if not rows:
        return

    model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    client = QdrantClient(path=qpath)
    name = "academic_articles"
    existing = [c.name for c in client.get_collections().collections]
    if name in existing:
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=384, distance=Distance.COSINE),
    )
    for field, schema in [
        ("detected_lang", PayloadSchemaType.KEYWORD),
        ("yayin_yili", PayloadSchemaType.INTEGER),
        ("discipline", PayloadSchemaType.KEYWORD),
    ]:
        client.create_payload_index(
            collection_name=name, field_name=field, field_schema=schema
        )

    B = 128
    for i in range(0, len(rows), B):
        batch = rows[i : i + B]
        docs = []
        for r in batch:
            baslik = (r["baslik"] or "").strip()
            lem = (r["lemmatized_text"] or "").strip()
            docs.append(f"{baslik}. {lem}" if lem else baslik or "")
        emb = model.encode(docs, show_progress_bar=False, normalize_embeddings=True)
        points = []
        for j, r in enumerate(batch):
            try:
                pid = int(r["id"])
            except Exception:
                pid = i + j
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
                        "baslik": str(r["baslik"] or ""),
                        "ozet": str(r["ozet"] or "")[:500],
                        "yazarlar": str(r["yazarlar"] or ""),
                        "yayin_yili": year,
                        "dergi_adi": str(r["dergi_adi"] or ""),
                        "discipline": str(r["konular"] or ""),
                        "detected_lang": str(r["detected_lang"] or "tr"),
                        "document_text": docs[j][:1000],
                    },
                )
            )
        client.upsert(collection_name=name, points=points)
        log(f"Qdrant {min(i+B, len(rows))}/{len(rows)}")
    log(f"Qdrant bitti: {client.get_collection(name).points_count}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="NLP test limiti (0=hepsi)")
    ap.add_argument("--skip-qdrant", action="store_true")
    ap.add_argument("--qdrant-only", action="store_true")
    args = ap.parse_args()

    WORK.mkdir(parents=True, exist_ok=True)
    log("=== NLP MERGE BAŞLADI ===")

    if not args.qdrant_only:
        log("DB'ler /tmp'ye kopyalanıyor...")
        if WORK_DB.exists():
            # devam: varsa üzerine yazma, mevcut work ile sürdür
            log(f"Mevcut work DB kullanılacak: {WORK_DB}")
        else:
            copy_with_retry(NLP_SRC, WORK_DB)
        collect_tmp = WORK / "akademik_collect.sqlite3"
        if not collect_tmp.exists():
            copy_with_retry(COLLECT_SRC, collect_tmp)
        else:
            log("Collect tmp mevcut — kopya atlandı")

        con = connect(WORK_DB)
        ensure_schema(con)
        fixed = assign_missing_ids(con)
        if fixed:
            log(f"NULL id düzeltildi: {fixed}")
        before = con.execute("SELECT COUNT(*) FROM processed_articles").fetchone()[0]
        log(f"NLP DB satır (merge öncesi): {before}")
        added = merge_collect(con, collect_tmp)
        after = con.execute("SELECT COUNT(*) FROM processed_articles").fetchone()[0]
        log(f"Merge: +{added} → toplam {after}")
        pending = len(pending_ids(con))
        log(f"Lemma bekleyen: {pending}")
        run_nlp(con, limit=args.limit)
        pending2 = len(pending_ids(con))
        log(f"Lemma kalan: {pending2}")
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        con.close()
        copy_with_retry(WORK_DB, NLP_SRC)
        log(f"Desktop DB güncellendi: {NLP_SRC}")

    if not args.skip_qdrant:
        con = connect(WORK_DB if WORK_DB.exists() else NLP_SRC)
        try:
            run_qdrant(con)
        except Exception as e:
            log(f"Qdrant hata (NLP DB hazır): {e}")
        con.close()

    log("=== NLP MERGE BİTTİ ===")


if __name__ == "__main__":
    main()
