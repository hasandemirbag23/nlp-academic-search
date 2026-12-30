#!/usr/bin/env python3
"""
TRDizin hafif collector (PDF / Selenium yok).

1) Search API ile yayin_id kuyruğu doldurur (çok alanlı sorgular).
2) publicationById ile gerçek metadata çeker.
3) DOI / dergi sadece API'de varsa yazılır; uydurma alan yok.

Kullanım:
  .venv/bin/python trdizin_collector.py --trial 100
  .venv/bin/python trdizin_collector.py --target 5000
  .venv/bin/python trdizin_collector.py --enrich-existing
"""

from __future__ import annotations

import argparse
import logging
import random
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

import requests

DB_PATH = "/tmp/trdizin100k/akademik_collect.sqlite3"
# Yumuşak paralellik — TRDizin'i zorlamadan
WORKERS = 4
FETCH_SLEEP = (0.35, 0.85)
SEARCH_URL = "https://search.trdizin.gov.tr/api/defaultSearch/publication/"
BY_ID_URL = "https://search.trdizin.gov.tr/api/publicationById/{yayin_id}"

# Çeşitli disiplinler — tek türe yığılmayı önlemek için
QUERIES = [
    "yapay zeka",
    "makine öğrenmesi",
    "doğal dil işleme",
    "derin öğrenme",
    "bilgisayar bilimi",
    "yazılım mühendisliği",
    "siber güvenlik",
    "veri madenciliği",
    "büyük veri",
    "bulut bilişim",
    "görüntü işleme",
    "robotik",
    "hukuk",
    "anayasa hukuku",
    "ceza hukuku",
    "eğitim",
    "uzaktan eğitim",
    "eğitim teknolojisi",
    "sağlık",
    "tıbbi bilişim",
    "halk sağlığı",
    "ekonomi",
    "finans",
    "işletme",
    "yönetim",
    "psikoloji",
    "sosyoloji",
    "iletişim",
    "gazetecilik",
    "çevre",
    "sürdürülebilirlik",
    "enerji",
    "yenilenebilir enerji",
    "tarım",
    "mühendislik",
    "elektronik",
    "makine mühendisliği",
    "inşaat mühendisliği",
    "matematik",
    "istatistik",
    "fizik",
    "kimya",
    "biyoloji",
    "genetik",
    "tarih",
    "felsefe",
    "edebiyat",
    "dilbilim",
    "uluslararası ilişkiler",
    "kamu yönetimi",
    # ek çeşitlilik — yüzey sayfalar tükendi
    "yapay zekâ",
    "sinir ağları",
    "transformer",
    "bert",
    "llm",
    "chatbot",
    "öneri sistemleri",
    "zaman serisi",
    "anomali tespiti",
    "bilgisayarlı görü",
    "ses işleme",
    "konuşma tanıma",
    "metaverse",
    "blockchain",
    "blok zincir",
    "nesnelerin interneti",
    "iot",
    "akıllı şehir",
    "siber saldırı",
    "kriptografi",
    "veri gizliliği",
    "açıklanabilir yapay zeka",
    "pekiştirmeli öğrenme",
    "kümeleme",
    "sınıflandırma",
    "regresyon",
    "optimizasyon",
    "sonlu elemanlar",
    "akışkanlar mekaniği",
    "malzeme bilimi",
    "nanoteknoloji",
    "yenilenebilir",
    "iklim değişikliği",
    "karbon emisyonu",
    "su kaynakları",
    "deprem",
    "yapısal analiz",
    "beton",
    "çelik yapı",
    "elektrik makinaları",
    "güç elektroniği",
    "kontrol sistemleri",
    "otomasyon",
    "üretim",
    "lojistik",
    "tedarik zinciri",
    "pazarlama",
    "tüketici davranışı",
    "örgüt kültürü",
    "liderlik",
    "insan kaynakları",
    "muhasebe",
    "vergi",
    "bankacılık",
    "sigorta",
    "turizm",
    "gastronomi",
    "spor bilimleri",
    "hemşirelik",
    "eczacılık",
    "diş hekimliği",
    "kardiyoloji",
    "onkoloji",
    "nöroloji",
    "psikiyatri",
    "halk sağlığı hemşireliği",
    "epidemiyoloji",
    "aşı",
    "covid",
    "pandemi",
    "eğitim yönetimi",
    "öğretmen eğitimi",
    "özel eğitim",
    "erken çocukluk",
    "yabancı dil eğitimi",
    "edebiyat eleştirisi",
    "osmanlı tarihi",
    "cumhuriyet tarihi",
    "siyaset bilimi",
    "uluslararası hukuk",
    "iş hukuku",
    "medeni hukuk",
    "kriminoloji",
    "sosyal hizmet",
    "aile",
    "göç",
    "kent planlama",
    "mimarlık",
    "iç mimarlık",
    "endüstriyel tasarım",
    "grafik tasarım",
    "iletişim çalışmaları",
    "yeni medya",
    "dijitalleşme",
]

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://search.trdizin.gov.tr/",
}
_tls = threading.local()


def _session() -> requests.Session:
    s = getattr(_tls, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update(_HEADERS)
        _tls.session = s
    return s


SESSION = requests.Session()
SESSION.headers.update(_HEADERS)


def _reset_session() -> None:
    global SESSION
    try:
        SESSION.close()
    except Exception:
        pass
    SESSION = requests.Session()
    SESSION.headers.update(_HEADERS)
    old = getattr(_tls, "session", None)
    if old is not None:
        try:
            old.close()
        except Exception:
            pass
        _tls.session = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
    force=True,
)
log = logging.getLogger("collector")


def db_connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=60)
    conn.execute("PRAGMA busy_timeout=60000")
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.Error:
        pass
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS makaleler (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            yayin_id TEXT NOT NULL UNIQUE,
            doi TEXT,
            baslik TEXT,
            ozet TEXT,
            yazarlar TEXT,
            yayin_yili TEXT,
            dergi_adi TEXT,
            anahtar_kelimeler TEXT,
            konular TEXT,
            dil TEXT,
            access_type TEXT,
            kaynak TEXT DEFAULT 'trdizin_api'
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS kuyruk (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            yayin_id TEXT NOT NULL UNIQUE,
            sorgu TEXT,
            durum TEXT DEFAULT 'PENDING',
            deneme INTEGER DEFAULT 0
        )
        """
    )
    # Yarım kalan RUNNING → PENDING (crash/restart)
    conn.execute(
        "UPDATE kuyruk SET durum='PENDING' WHERE durum='RUNNING'"
    )
    conn.commit()
    return conn


def _sleep(a: float = 0.8, b: float = 1.8) -> None:
    time.sleep(random.uniform(a, b))


def _get(url: str, params: Optional[dict] = None, retries: int = 4) -> Optional[Any]:
    sess = _session()
    for attempt in range(1, retries + 1):
        try:
            resp = sess.get(url, params=params, timeout=20)
            if resp.status_code in (429, 403):
                bekleme = min(90, 15 * attempt) + random.uniform(0, 10)
                log.warning("Rate limit %s — %.0fs bekleniyor", resp.status_code, bekleme)
                time.sleep(bekleme)
                continue
            if resp.status_code != 200:
                log.warning("HTTP %s: %s", resp.status_code, url)
                return None
            return resp.json()
        except requests.RequestException as exc:
            msg = str(exc).lower()
            log.warning("İstek hatası (%s/%s): %s", attempt, retries, exc)
            if any(x in msg for x in ("ssl", "deadlock", "connection", "timed out", "reset")):
                _reset_session()
                sess = _session()
                time.sleep(5 * attempt)
            else:
                time.sleep(3 * attempt)
    return None


def _join_names(items: Any, keys: tuple[str, ...]) -> str:
    if not items:
        return ""
    if isinstance(items, str):
        return items.strip()
    out = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                for k in keys:
                    val = item.get(k)
                    if val:
                        out.append(str(val).strip())
                        break
            elif item:
                out.append(str(item).strip())
    return ", ".join(x for x in out if x)


def parse_publication(yayin_id: str, source: dict) -> Optional[dict]:
    """API _source → DB satırı. Eksik alanlar boş kalır; uydurma yok."""
    abstracts = source.get("abstracts") or []
    # orderTitle sıralama alanıdır ve ilk boşluğu içermez; gerçek başlık abstracts içindedir
    basliklar = sorted(
        (a for a in abstracts if isinstance(a, dict) and a.get("title")),
        key=lambda a: a.get("language") != "TUR",
    )
    title = str(basliklar[0]["title"] if basliklar else source.get("orderTitle") or "").strip()
    ozet = ""
    if isinstance(abstracts, list):
        for abs_item in abstracts:
            if isinstance(abs_item, dict) and abs_item.get("abstract"):
                ozet = str(abs_item["abstract"]).strip()
                break

    # Özeti veya başlığı olmayan kaydı alma — kalitesiz veri istemiyoruz
    if not title and not ozet:
        return None

    journal = source.get("journal")
    dergi = ""
    if isinstance(journal, dict):
        dergi = (journal.get("name") or journal.get("title") or "").strip()
    elif isinstance(journal, str):
        dergi = journal.strip()

    doi = (source.get("doi") or "").strip()
    # Sahte / placeholder DOI kabul etme
    if doi.lower() in {"belirtilmemiş", "belirtilmedi", "none", "null", "-"}:
        doi = ""

    year = source.get("publicationYear")
    yayin_yili = str(year).strip() if year not in (None, "") else ""

    yazarlar = _join_names(source.get("authors"), ("inPublicationName", "fullName", "name"))
    konular = _join_names(source.get("subjects"), ("name", "fullName"))

    return {
        "yayin_id": str(yayin_id),
        "doi": doi,
        "baslik": title,
        "ozet": ozet,
        "yazarlar": yazarlar,
        "yayin_yili": yayin_yili,
        "dergi_adi": dergi,
        "anahtar_kelimeler": "",  # bu endpoint'te keyword yok; uydurma yazılmaz
        "konular": konular,
        "dil": (source.get("language") or "").strip(),
        "access_type": (source.get("accessType") or "").strip(),
    }


def enqueue_from_queries(conn: sqlite3.Connection, target_new: int) -> int:
    """
    Kuyruğa yeni yayin_id ekle — ZORUNLU çeşitlilik.

    Derin sayfalardan başlar (yüzey sayfalar zaten dolu).
    Round-robin + rastgele sayfa ofseti.
    """
    cur = conn.cursor()
    pending = cur.execute("SELECT COUNT(*) FROM kuyruk WHERE durum='PENDING'").fetchone()[0]
    if pending >= target_new:
        log.info("Kuyruk yeterli (%s PENDING).", pending)
        return 0

    need = target_new - pending
    added = 0
    queries = QUERIES[:]
    random.shuffle(queries)

    # Daha agresif: tur başına daha çok id, daha derin sayfa
    per_round = max(8, min(25, need // max(5, len(queries) // 4) or 8))
    # Yüzey (1–5) tükenmiş → 6–80 arası rastgele başlangıç
    pages = {q: random.randint(6, 40) for q in queries}
    empty_streak = {q: 0 for q in queries}
    active = set(queries)
    per_query_counts: dict[str, int] = {q: 0 for q in queries}
    max_rounds = 120
    max_page = 120

    for round_i in range(1, max_rounds + 1):
        if added >= need or not active:
            break
        progress_this_round = 0
        for sorgu in list(queries):
            if added >= need:
                break
            if sorgu not in active:
                continue
            if pages[sorgu] > max_page:
                active.discard(sorgu)
                continue

            data = _get(
                SEARCH_URL,
                params={
                    "q": sorgu,
                    "order": "publicationYear-DESC",
                    "page": pages[sorgu],
                    "limit": 100,
                },
            )
            _sleep(0.25, 0.6)
            if not data:
                empty_streak[sorgu] += 1
                if empty_streak[sorgu] >= 4:
                    active.discard(sorgu)
                else:
                    pages[sorgu] += 1
                continue

            hits = data.get("hits", {}).get("hits", [])
            if not hits:
                empty_streak[sorgu] += 1
                if empty_streak[sorgu] >= 3:
                    active.discard(sorgu)
                else:
                    pages[sorgu] += random.randint(2, 5)
                continue

            got = 0
            for hit in hits:
                if added >= need or got >= per_round:
                    break
                yayin_id = str(hit.get("_id") or "").strip()
                if not yayin_id:
                    continue
                if cur.execute(
                    "SELECT 1 FROM makaleler WHERE yayin_id=?", (yayin_id,)
                ).fetchone():
                    continue
                if cur.execute(
                    "SELECT 1 FROM kuyruk WHERE yayin_id=?", (yayin_id,)
                ).fetchone():
                    continue
                try:
                    cur.execute(
                        "INSERT INTO kuyruk (yayin_id, sorgu, durum) VALUES (?, ?, 'PENDING')",
                        (yayin_id, sorgu),
                    )
                    added += 1
                    got += 1
                    per_query_counts[sorgu] += 1
                    progress_this_round += 1
                    empty_streak[sorgu] = 0
                except sqlite3.IntegrityError:
                    pass

            conn.commit()
            # İlerleme yoksa sayfa atla (daha derin)
            pages[sorgu] += 1 if got > 0 else random.randint(3, 8)

        used = sum(1 for c in per_query_counts.values() if c > 0)
        log.info(
            "Round %s: +%s | kuyruk %s/%s | aktif alan %s | sayfa~%s",
            round_i, progress_this_round, added, need, used,
            max(pages.values()) if pages else 0,
        )
        # Tek boş turda çıkma — birkaç tur daha dene
        if progress_this_round == 0 and round_i >= 8:
            break

    used_final = sum(1 for c in per_query_counts.values() if c > 0)
    top = sorted(
        ((q, c) for q, c in per_query_counts.items() if c > 0),
        key=lambda x: -x[1],
    )[:12]
    log.info("Kuyruk çeşitlilik: %s alandan %s id", used_final, added)
    for q, c in top:
        log.info("  %3d × %s", c, q)

    # Hedefe yaklaşırken çeşitlilik eşiğini yumuşat
    if added > 0:
        min_fields = min(5, max(2, need // 40))
        if used_final < min_fields:
            raise RuntimeError(
                f"Çeşitlilik yetersiz: {used_final} alan / {added} kayıt."
            )
        max_share = max(per_query_counts.values()) / added
        if max_share > 0.55 and added >= 40:
            raise RuntimeError(
                f"Bir alan kuyruğun %{max_share:.0f}'ini aldı — reddedildi."
            )

    return added




def fetch_and_store(conn: sqlite3.Connection, yayin_id: str) -> str:
    """PENDING kaydı işle. SUCCESS / FAILED / SKIP."""
    data = _get(BY_ID_URL.format(yayin_id=yayin_id))
    _sleep(*FETCH_SLEEP)
    if not data:
        return "FAILED"

    hits = data.get("hits", {}).get("hits", [])
    if not hits:
        return "FAILED"

    source = hits[0].get("_source") or {}
    row = parse_publication(yayin_id, source)
    if not row:
        return "SKIP"

    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO makaleler (
            yayin_id, doi, baslik, ozet, yazarlar, yayin_yili, dergi_adi,
            anahtar_kelimeler, konular, dil, access_type
        ) VALUES (
            :yayin_id, :doi, :baslik, :ozet, :yazarlar, :yayin_yili, :dergi_adi,
            :anahtar_kelimeler, :konular, :dil, :access_type
        )
        ON CONFLICT(yayin_id) DO UPDATE SET
            doi=excluded.doi,
            baslik=excluded.baslik,
            ozet=excluded.ozet,
            yazarlar=excluded.yazarlar,
            yayin_yili=excluded.yayin_yili,
            dergi_adi=excluded.dergi_adi,
            anahtar_kelimeler=excluded.anahtar_kelimeler,
            konular=excluded.konular,
            dil=excluded.dil,
            access_type=excluded.access_type
        """,
        row,
    )
    conn.commit()
    return "SUCCESS"


def _process_one(kid: int, yayin_id: str) -> tuple[int, str, str]:
    """Tek kayıt — kendi DB bağlantısı (thread-safe)."""
    conn = db_connect()
    try:
        status = fetch_and_store(conn, yayin_id)
        cur = conn.cursor()
        if status == "FAILED":
            deneme = cur.execute(
                "SELECT deneme FROM kuyruk WHERE id=?", (kid,)
            ).fetchone()[0]
            deneme += 1
            final = "FAILED" if deneme >= 3 else "PENDING"
            cur.execute(
                "UPDATE kuyruk SET deneme=?, durum=? WHERE id=?",
                (deneme, final, kid),
            )
            conn.commit()
            return kid, yayin_id, "FAILED" if final == "FAILED" else "RETRY"
        cur.execute("UPDATE kuyruk SET durum=? WHERE id=?", (status, kid))
        conn.commit()
        return kid, yayin_id, status
    except Exception:
        log.exception("Kayıt hatası yayin_id=%s — devam", yayin_id)
        try:
            conn.execute(
                "UPDATE kuyruk SET durum='PENDING' WHERE id=? AND durum='RUNNING'",
                (kid,),
            )
            conn.commit()
        except Exception:
            pass
        return kid, yayin_id, "FAILED"
    finally:
        conn.close()


def process_queue(conn: sqlite3.Connection, limit: int) -> dict:
    """PENDING kuyruğu — yumuşak paralellik (WORKERS)."""
    cur = conn.cursor()
    # Claim: PENDING → RUNNING (çift işlem yok)
    ids = [
        r[0]
        for r in cur.execute(
            "SELECT id FROM kuyruk WHERE durum='PENDING' ORDER BY id LIMIT ?",
            (limit,),
        ).fetchall()
    ]
    if not ids:
        return {"SUCCESS": 0, "FAILED": 0, "SKIP": 0}

    placeholders = ",".join("?" * len(ids))
    cur.execute(
        f"UPDATE kuyruk SET durum='RUNNING' WHERE id IN ({placeholders})",
        ids,
    )
    conn.commit()
    rows = cur.execute(
        f"SELECT id, yayin_id FROM kuyruk WHERE id IN ({placeholders})",
        ids,
    ).fetchall()

    workers = max(1, min(WORKERS, len(rows)))
    log.info("Paralel çekim: %s kayıt / %s worker", len(rows), workers)
    stats = {"SUCCESS": 0, "FAILED": 0, "SKIP": 0, "RETRY": 0}
    done = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_process_one, kid, yayin_id) for kid, yayin_id in rows]
        for fut in as_completed(futs):
            _kid, _yid, status = fut.result()
            stats[status] = stats.get(status, 0) + 1
            done += 1
            if done % 20 == 0 or done <= 4:
                total = conn.execute("SELECT COUNT(*) FROM makaleler").fetchone()[0]
                log.info("İlerleme %s | DB makale: %s", stats, total)

    return stats


def enrich_from_existing_nlp(conn: sqlite3.Connection, nlp_db: str, limit: int = 0) -> dict:
    """
    processed_academic_data.sqlite3 içindeki yayin_id'ler için
    TRDizin'den gerçek dergi/DOI çekip collect DB'ye yazar.
    Kafadan doldurma yok.
    """
    nlp = sqlite3.connect(nlp_db)
    q = "SELECT DISTINCT yayin_id FROM processed_articles WHERE yayin_id IS NOT NULL AND TRIM(yayin_id) != ''"
    ids = [r[0] for r in nlp.execute(q)]
    nlp.close()
    if limit > 0:
        ids = ids[:limit]

    stats = {"SUCCESS": 0, "FAILED": 0, "SKIP": 0}
    log.info("Enrich: %s yayin_id işlenecek", len(ids))
    for i, yayin_id in enumerate(ids, 1):
        status = fetch_and_store(conn, str(yayin_id))
        stats[status] = stats.get(status, 0) + 1
        if i % 25 == 0:
            log.info("Enrich %s/%s %s", i, len(ids), stats)
    return stats


def print_quality_sample(conn: sqlite3.Connection, n: int = 5) -> None:
    cur = conn.cursor()
    total = cur.execute("SELECT COUNT(*) FROM makaleler").fetchone()[0]
    with_doi = cur.execute(
        "SELECT COUNT(*) FROM makaleler WHERE doi IS NOT NULL AND TRIM(doi) != ''"
    ).fetchone()[0]
    with_journal = cur.execute(
        "SELECT COUNT(*) FROM makaleler WHERE dergi_adi IS NOT NULL AND TRIM(dergi_adi) != ''"
    ).fetchone()[0]
    with_ozet = cur.execute(
        "SELECT COUNT(*) FROM makaleler WHERE ozet IS NOT NULL AND TRIM(ozet) != ''"
    ).fetchone()[0]
    log.info(
        "DB özet: toplam=%s | özet=%s | doi=%s | dergi=%s",
        total, with_ozet, with_doi, with_journal,
    )
    rows = cur.execute(
        "SELECT yayin_id, baslik, doi, dergi_adi, substr(ozet,1,80) FROM makaleler ORDER BY id DESC LIMIT ?",
        (n,),
    ).fetchall()
    for r in rows:
        log.info("Örnek: id=%s | doi=%s | dergi=%s | başlık=%s", r[0], r[2] or "-", r[3] or "-", (r[1] or "")[:60])


def main() -> None:
    parser = argparse.ArgumentParser(description="TRDizin hafif metadata collector")
    parser.add_argument("--trial", type=int, default=0, help="Deneme: N makale çek")
    parser.add_argument("--target", type=int, default=0, help="Kuyruktan işlenecek adet")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Collect DB'yi sıfırla (tek alanlı eski kuyruk temizliği)",
    )
    parser.add_argument(
        "--enrich-existing",
        action="store_true",
        help="Mevcut NLP DB yayin_id'leri için gerçek DOI/dergi çek",
    )
    parser.add_argument("--enrich-limit", type=int, default=100, help="Enrich deneme limiti")
    parser.add_argument(
        "--nlp-db",
        default="processed_academic_data.sqlite3",
        help="Mevcut işlenmiş DB yolu",
    )
    args = parser.parse_args()

    if args.fresh:
        import os
        for path in (DB_PATH,):
            if os.path.exists(path):
                os.remove(path)
                log.info("Silindi: %s", path)

    conn = db_connect()

    if args.enrich_existing:
        stats = enrich_from_existing_nlp(conn, args.nlp_db, limit=args.enrich_limit)
        log.info("Enrich bitti: %s", stats)
        print_quality_sample(conn)
        conn.close()
        return

    n = args.trial or args.target
    if n <= 0:
        parser.error("--trial N veya --target N verin (ör. --trial 100)")

    # Eski PENDING tek alana yığılmış olabilir — taze kuyruk için temizle
    if args.fresh or args.trial:
        conn.execute("DELETE FROM kuyruk WHERE durum='PENDING'")
        conn.commit()
        log.info("PENDING kuyruk temizlendi (çeşitli yeniden doldurma).")

    enqueue_from_queries(conn, target_new=n)
    stats = process_queue(conn, limit=n)
    log.info("Çekim bitti: %s", stats)
    print_quality_sample(conn)

    # Çekim sonrası kuyruk çeşitlilik raporu
    rows = conn.execute(
        "SELECT sorgu, COUNT(*) FROM kuyruk GROUP BY sorgu ORDER BY 2 DESC"
    ).fetchall()
    log.info("Kuyruk alan dağılımı (%s alan):", len(rows))
    for sorgu, cnt in rows[:20]:
        log.info("  %3d × %s", cnt, sorgu)

    conn.close()


if __name__ == "__main__":
    main()
