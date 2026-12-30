#!/usr/bin/env python3
"""İlk iki kelimesi yapışık başlıkları ayırır ("ErgenlerinInstagram" -> "Ergenlerin Instagram").

Sebep: TR Dizin'in orderTitle alanı sıralama içindir ve ilk boşluğu içermez.
Ayırma, özetlerde ve başlıkların geri kalanında geçen kelimelerin sıklığına göre yapılır;
emin olunamayan başlığa dokunulmaz.

  python baslik_duzelt.py VERITABANI            # yalnızca sayar
  python baslik_duzelt.py VERITABANI --uygula   # veritabanına yazar
"""
import argparse
import math
import re
import sqlite3
from collections import Counter

# Bundan önceki kayıtlar başka kaynaktan geldi, başlıkları sağlam
ILK_BOZUK_ID = 7147

KELIME = re.compile(r"[^\W_]+")


def kucult(s):
    return s.replace("İ", "i").replace("I", "ı").lower()


def anahtar(s):
    # İngilizce/Türkçe I farkı eşleşmeyi bozmasın
    return kucult(s).replace("ı", "i").replace("â", "a").replace("î", "i").replace("û", "u")


def sozluk_kur(satirlar):
    c = Counter()
    for baslik, ozet in satirlar:
        c.update(anahtar(k) for k in KELIME.findall(ozet or ""))
        c.update(anahtar(k) for k in KELIME.findall((baslik or "").partition(" ")[2]))
    return c


def ayir(baslik, c):
    ilk, bosluk, kalan = (baslik or "").partition(" ")
    if len(ilk) < 4:
        return baslik
    en_iyi, puan = None, 0.0
    # Tire, kesme işareti gibi ayraçların arasındaki her parça ayrı değerlendirilir
    for m in KELIME.finditer(ilk):
        parca = m.group()
        tam = c[anahtar(parca)]
        for i in range(1, len(parca)):
            a, b = parca[:i], parca[i:]
            if a[-1].isdigit() and b[0].isdigit():
                continue
            # "AResearch", "ACOMPARATIVE": baştaki tek harflik İngilizce A
            if a == "A" and m.start() == 0 and b[0].isupper() and c[anahtar(b)] >= 20 and tam * 20 < c[anahtar(b)]:
                en_iyi, puan = 1, 1000
                continue
            fa, fb = c[anahtar(a)], c[anahtar(b)]
            sinir = (a[-1].islower() or a[-1].isdigit()) and b[0].isupper()
            if sinir:
                if tam >= 20 or len(b) < 2 or max(fa, fb) < 2:
                    continue
                p = 100 + math.log(fa + 1) + math.log(fb + 1)
            else:
                # Harf büyüklüğü ipucu vermiyor: iki parça da yaygın, bütünü nadir olmalı
                # ("of", "ve" gibi iki harfli parça çok yaygın olmalı)
                if min(len(a), len(b)) < 2:
                    continue
                if any(f < (3000 if len(k) == 2 else 20) for k, f in ((a, fa), (b, fb))) or tam * 20 > min(fa, fb):
                    continue
                p = math.log(fa) + math.log(fb)
            if p > puan:
                en_iyi, puan = m.start() + i, p
    if en_iyi is None:
        return baslik
    return f"{ilk[:en_iyi]} {ilk[en_iyi:]}{bosluk}{kalan}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("--uygula", action="store_true")
    ap.add_argument("--ilk-id", type=int, default=ILK_BOZUK_ID)
    args = ap.parse_args()
    conn = sqlite3.connect(args.db, timeout=30)
    satir = conn.execute("SELECT id, baslik, ozet FROM processed_articles").fetchall()
    ilk_bozuk = args.ilk_id
    c = sozluk_kur((b, o) for _, b, o in satir)
    degisen = [(y, i) for i, b, _ in satir if i >= ilk_bozuk and (y := ayir(b, c)) != b]
    print(f"Ayrılacak başlık: {len(degisen)} / {len(satir)}")
    if args.uygula:
        with conn:
            conn.executemany("UPDATE processed_articles SET baslik = ? WHERE id = ?", degisen)
        print("Veritabanına yazıldı.")
    conn.close()


if __name__ == "__main__":
    main()
