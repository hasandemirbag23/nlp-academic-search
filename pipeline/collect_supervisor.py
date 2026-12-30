#!/usr/bin/env python3
"""
50K TRDizin collector süpervizörü — kaldığı yerden devam, durursa sürdür.
"""

from __future__ import annotations

import logging
import sqlite3
import sys
import time
from logging.handlers import RotatingFileHandler

import trdizin_collector as col

GOAL = 50_000
BATCH = 500  # daha sık commit/log; uzun takılmayı azaltır


# Collector import'u logging'i ezmesin diye yeniden kur
root = logging.getLogger()
for h in list(root.handlers):
    root.removeHandler(h)

log = logging.getLogger("super")
log.setLevel(logging.INFO)
log.handlers.clear()
fmt = logging.Formatter("%(asctime)s [SUPER] %(message)s")
fh = RotatingFileHandler("/tmp/collect_supervisor.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
fh.setFormatter(fmt)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(fmt)
log.addHandler(fh)
log.addHandler(sh)
log.propagate = False


def counts(conn: sqlite3.Connection) -> dict:
    cur = conn.cursor()
    return {
        "articles": cur.execute("SELECT COUNT(*) FROM makaleler").fetchone()[0],
        "pending": cur.execute(
            "SELECT COUNT(*) FROM kuyruk WHERE durum='PENDING'"
        ).fetchone()[0],
        "success": cur.execute(
            "SELECT COUNT(*) FROM kuyruk WHERE durum='SUCCESS'"
        ).fetchone()[0],
        "failed": cur.execute(
            "SELECT COUNT(*) FROM kuyruk WHERE durum='FAILED'"
        ).fetchone()[0],
        "fields": cur.execute("SELECT COUNT(DISTINCT sorgu) FROM kuyruk").fetchone()[0],
        "doi": cur.execute(
            "SELECT COUNT(*) FROM makaleler WHERE doi IS NOT NULL AND TRIM(doi)!=''"
        ).fetchone()[0],
        "dergi": cur.execute(
            "SELECT COUNT(*) FROM makaleler WHERE dergi_adi IS NOT NULL AND TRIM(dergi_adi)!=''"
        ).fetchone()[0],
        "ozet": cur.execute(
            "SELECT COUNT(*) FROM makaleler WHERE ozet IS NOT NULL AND TRIM(ozet)!=''"
        ).fetchone()[0],
    }


def quality_ok(conn: sqlite3.Connection, c: dict) -> bool:
    if c["articles"] == 0:
        return True
    if c["ozet"] < c["articles"] * 0.9:
        log.error("Kalite FAIL: özet %s/%s", c["ozet"], c["articles"])
        return False
    fake = conn.execute(
        "SELECT COUNT(*) FROM makaleler WHERE lower(coalesce(doi,'')) "
        "IN ('belirtilmemiş','belirtilmedi','none','null','-')"
    ).fetchone()[0]
    if fake:
        log.error("Kalite FAIL: sahte DOI %s", fake)
        return False
    return True


def reset_failed(conn: sqlite3.Connection, limit: int = 300) -> int:
    cur = conn.cursor()
    cur.execute(
        """
        UPDATE kuyruk SET durum='PENDING', deneme=0
        WHERE id IN (
            SELECT id FROM kuyruk WHERE durum='FAILED' ORDER BY id LIMIT ?
        )
        """,
        (limit,),
    )
    conn.commit()
    return cur.rowcount


def run() -> None:
    log.info("Süpervizör başladı — hedef %s", GOAL)
    conn = col.db_connect()
    wave = 0

    while True:
        try:
            c = counts(conn)
            log.info(
                "Durum: makale=%s/%s pending=%s success=%s failed=%s alan=%s doi=%s dergi=%s",
                c["articles"], GOAL, c["pending"], c["success"], c["failed"],
                c["fields"], c["doi"], c["dergi"],
            )
            sys.stdout.flush()

            if c["articles"] >= GOAL:
                log.info("HEDEF ULAŞILDI: %s", c["articles"])
                col.print_quality_sample(conn, n=8)
                break

            if not quality_ok(conn, c):
                log.error("Kalite uyarısı — durmuyorum, devam")

            if c["pending"] > 0:
                to_process = min(BATCH, c["pending"])
                log.info("RESUME: %s PENDING...", to_process)
                stats = col.process_queue(conn, limit=to_process)
                log.info("RESUME bitti: %s", stats)
                continue

            if c["failed"] > 0:
                n = reset_failed(conn)
                if n:
                    log.info("FAILED→PENDING: %s", n)
                    continue

            need = min(BATCH, GOAL - c["articles"])
            if need <= 0:
                break

            wave += 1
            log.info("WAVE %s: kuyruğa ~%s", wave, need)
            try:
                added = col.enqueue_from_queries(conn, target_new=need)
            except RuntimeError as exc:
                log.error("Çeşitlilik: %s — 60s bekle", exc)
                time.sleep(60)
                continue

            if added == 0:
                log.warning("Eklenen 0 — 120s bekle")
                time.sleep(120)
                continue

            log.info("WAVE %s: çekim başlıyor (%s)", wave, min(BATCH, added + 100))
            stats = col.process_queue(conn, limit=min(BATCH, added + 100))
            log.info("WAVE %s bitti: %s", wave, stats)
            time.sleep(3)

        except Exception:
            log.exception("Tur hatası — 30s sonra devam")
            time.sleep(30)
            try:
                conn.close()
            except Exception:
                pass
            conn = col.db_connect()

    conn.close()
    log.info("Süpervizör bitti.")


if __name__ == "__main__":
    try:
        run()
        # Hedefe ulaştıysa 0; değilse 1 (launchd yeniden başlatsın)
        import sqlite3
        n = sqlite3.connect(col.DB_PATH, timeout=30).execute(
            "SELECT COUNT(*) FROM makaleler"
        ).fetchone()[0]
        raise SystemExit(0 if n >= GOAL else 1)
    except SystemExit:
        raise
    except Exception:
        log.exception("Fatal — exit 1 (restart)")
        raise SystemExit(1)
