"""TRDizin detay / PDF indirme linkleri.

TRDizin getFile imzalı URL döndürür; bu URL'ler kısa sürede expire olur.
Bu yüzden UI'da doğrudan imzalı link kullanılmaz — yerel proxy
(http://127.0.0.1:8766/pdf/{yayin_id}) tıklanınca taze URL üretir.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Optional
from urllib.parse import quote

import requests

TRDIZIN_DETAIL = "https://search.trdizin.gov.tr/tr/yayin/detay/{yayin_id}"
TRDIZIN_BY_ID = "https://search.trdizin.gov.tr/api/publicationById/{yayin_id}"
TRDIZIN_GET_FILE = (
    "https://search.trdizin.gov.tr/api/getFile/{pdf_id}?showViewer=false"
)

# Yerel PDF yönlendirici (tıklanınca taze imza)
PDF_PROXY_BASE = "http://127.0.0.1:8766"

_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://search.trdizin.gov.tr/",
})


def detail_url(yayin_id: str) -> str:
    if not yayin_id:
        return ""
    return TRDIZIN_DETAIL.format(yayin_id=str(yayin_id).strip())


def _get_json(url: str, timeout: float = 12.0) -> Optional[object]:
    try:
        resp = _SESSION.get(url, timeout=timeout)
        if resp.status_code != 200:
            return None
        return resp.json()
    except Exception:
        return None


@lru_cache(maxsize=8192)
def lookup_pdf_id(yayin_id: str) -> str:
    """yayin_id → kalıcı pdf_id (OPEN erişim). Yoksa boş."""
    yid = str(yayin_id or "").strip()
    if not yid:
        return ""

    data = _get_json(TRDIZIN_BY_ID.format(yayin_id=yid))
    if not isinstance(data, dict):
        return ""

    hits = data.get("hits", {}).get("hits", [])
    if not hits:
        return ""

    source = hits[0].get("_source", {}) or {}
    pdf_id = source.get("pdf")
    access = (source.get("accessType") or "").upper()
    if not pdf_id or access == "CLOSED":
        return ""
    return str(pdf_id).strip()


def fetch_fresh_signed_url(pdf_id: str) -> str:
    """pdf_id için anlık imzalı indirme URL'si (cache'lenmez)."""
    pid = str(pdf_id or "").strip()
    if not pid:
        return ""
    file_data = _get_json(TRDIZIN_GET_FILE.format(pdf_id=pid))
    if isinstance(file_data, str) and file_data.startswith("http"):
        return file_data
    return ""


def resolve_pdf_url(yayin_id: str) -> str:
    """Taze imzalı PDF URL (proxy içi kullanım). UI'da kullanma."""
    pdf_id = lookup_pdf_id(yayin_id)
    if not pdf_id:
        return ""
    return fetch_fresh_signed_url(pdf_id)


def pdf_click_url(yayin_id: str, base: str | None = None) -> str:
    """UI için kalıcı link: tıklanınca proxy/API taze URL'ye 302 atar.

    base: istemcinin gördüğü API kökü (ör. http://192.168.1.112:8001).
    Verilmezse PUBLIC_API_BASE veya eski yerel proxy kullanılır.
    """
    import os

    yid = str(yayin_id or "").strip()
    if not yid:
        return ""
    root = (base or os.environ.get("PUBLIC_API_BASE") or PDF_PROXY_BASE).rstrip("/")
    return f"{root}/pdf/{quote(yid, safe='')}"


def doi_url(doi: str) -> str:
    doi = (doi or "").strip()
    if not doi or doi.lower() in {"belirtilmemiş", "belirtilmedi", "none", "null"}:
        return ""
    if doi.startswith("http"):
        return doi
    return f"https://doi.org/{doi}"
