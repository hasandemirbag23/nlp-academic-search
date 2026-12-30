import argparse
import os
import sqlite3
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import uvicorn
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from deep_translator import GoogleTranslator

import semantic_search
import trdizin_links

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
# Mac Metal crash / alakasız sonuç — CPU sabitle
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
warnings.filterwarnings("ignore")


def _resolve_db_path() -> str:
    env = os.environ.get("ACADEMIC_DB_PATH", "").strip()
    if env and Path(env).exists():
        return env
    for candidate in (
        str(Path.home() / "Library/Application Support/nlp_academic_search/processed_academic_data.sqlite3"),
        "/tmp/trdizin_nlp/processed_work.sqlite3",
        "processed_academic_data.sqlite3",
    ):
        if Path(candidate).exists():
            return candidate
    return "processed_academic_data.sqlite3"


def _resolve_qdrant_path() -> str:
    env = os.environ.get("QDRANT_PATH", "").strip()
    if env and Path(env).exists():
        return env
    for candidate in (
        "/tmp/trdizin_nlp/qdrant_db",
        "/tmp/trdizin_app/qdrant_db",
        "./qdrant_db",
    ):
        if Path(candidate).exists():
            return candidate
    return "./qdrant_db"


DB_PATH = _resolve_db_path()
# Server mode (LaunchAgent qdrant) — local file uyarısını aşar
os.environ.setdefault("QDRANT_HOST", "127.0.0.1")
os.environ.setdefault("QDRANT_PORT", "6333")
semantic_search.QDRANT_HOST = os.environ.get("QDRANT_HOST")
semantic_search.QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
os.environ.setdefault("QDRANT_PATH", _resolve_qdrant_path())
semantic_search.QDRANT_PATH = os.environ["QDRANT_PATH"]

SBERT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL = "BAAI/bge-reranker-base"  # large çok yavaş; kalite/hız dengesi
RERANKER_THRESHOLD = 0.15
_QUERY_STOP = {
    "bir", "bu", "şu", "o", "ve", "veya", "ile", "icin", "için", "olan", "olarak",
    "gibi", "kadar", "daha", "en", "de", "da", "ki", "mi", "mı", "mu", "mü",
    "ne", "nasıl", "neden", "uzerinde", "üzerinde", "uzerindeki", "üzerindeki",
    "uzeri", "üzeri", "etkisi", "etki", "etkileri", "hakkinda", "hakkında",
    "the", "a", "an", "of", "on", "in", "to", "for", "and", "or",
}


def _content_tokens(text: str) -> set:
    toks = set(_fold_tr(text or "").split())
    return {t for t in toks if len(t) > 2 and t not in _QUERY_STOP}


def _stem_tr(tok: str) -> str:
    """Hafif TR ek kırpma — zekanin/zekasi→zeka, dinin→din. Agresif değil."""
    t = tok
    for suf in ("larinin", "lerinin", "larin", "lerin", "nin", "nin", "nin",
                "in", "ın", "un", "ün", "si", "sı", "su", "sü",
                "leri", "lari", "ye", "ya", "de", "da", "den", "dan",
                "nin", "nın", "nun", "nün"):
        # duplicate nin ok; order uzun→kısa
        pass
    for suf in ("larinin", "lerinin", "larin", "lerin", "sinin", "sinin",
                "nin", "nın", "nun", "nün", "lari", "leri",
                "in", "ın", "un", "ün", "si", "sı", "su", "sü"):
        if len(t) - len(suf) >= 3 and t.endswith(suf):
            return t[: -len(suf)]
    return t


def _token_matched(tok: str, dtoks: set) -> bool:
    """Exact + iki yönlü stem + eşanlamlı + önek(≥4). din=dinin; din≠dinamik."""
    variants = {tok, _stem_tr(tok)}
    base = _stem_tr(tok)
    for syn in _BM25_SYNONYMS.get(tok, []) + _BM25_SYNONYMS.get(base, []):
        variants.add(_fold_tr(syn))
    stemmed_docs = {_stem_tr(d) for d in dtoks}
    for v in variants:
        if v in dtoks or v in stemmed_docs:
            return True
        if len(v) >= 4:
            for d in dtoks:
                if len(d) >= 4 and (d.startswith(v) or v.startswith(d)):
                    return True
    return False


def _coverage(query: str, doc: dict) -> float:
    qtoks = list(_content_tokens(query))
    if not qtoks:
        return 1.0
    blob = f"{doc.get('title','')} {doc.get('content','')} {doc.get('search_text','')}"
    dtoks = _content_tokens(blob)
    return sum(1 for tok in qtoks if _token_matched(tok, dtoks)) / len(qtoks)


def _lexical_keep(query: str, doc: dict, min_hit: int | None = None) -> bool:
    """Genel kapı (özel kelime yok): kısa sorguda tüm kavramlar,
    uzun sorguda çoğunluk. 3 terimde 2/3 yetmez — eksik kavram = elenir."""
    qtoks = list(_content_tokens(query))
    if not qtoks:
        return True
    cov = _coverage(query, doc)
    n = len(qtoks)
    if min_hit is not None:
        need = min_hit / max(n, 1)
    elif n <= 3:
        need = 1.0
    elif n == 4:
        need = 0.75
    else:
        need = 0.6
    return cov + 1e-9 >= need


ml_models = {}

# Günlük dildeki terim -> makalelerde geçen tıbbi karşılığı
_ES_ANLAMLI = {
    "kalp krizi": "miyokard enfarktüsü",
    "şeker hastalığı": "diyabet",
    "yüksek tansiyon": "hipertansiyon",
    "beyin kanaması": "intrakraniyal kanama",
    "kemik erimesi": "osteoporoz",
    "kansızlık": "anemi",
    "böbrek yetmezliği": "renal yetmezlik",
}


# İngilizce filtresinde kullanılan terimler: önce kalıplar, sonra kelime kökleri
_TR_EN_KALIP = {
    "kalp krizi": "myocardial infarction", "yapay zeka": "artificial intelligence",
    "makine öğrenmesi": "machine learning", "derin öğrenme": "deep learning",
    "sosyal medya": "social media", "iklim değişikliği": "climate change",
    "uzaktan eğitim": "distance education", "yenilenebilir enerji": "renewable energy",
    "siber güvenlik": "cyber security", "ruh sağlığı": "mental health",
    "doğal dil işleme": "natural language processing", "görüntü işleme": "image processing",
}
_TR_EN_KOK = {
    "bağımlılı": "addiction", "ergen": "adolescents", "çocuk": "children", "öğrenci": "students",
    "öğretmen": "teachers", "eğitim": "education", "sağlık": "health", "sağlığ": "health",
    "hasta": "patients", "diyabet": "diabetes", "beslenme": "nutrition", "kanser": "cancer",
    "obezite": "obesity", "hemşire": "nurses", "depresyon": "depression", "kaygı": "anxiety",
    "deprem": "earthquake", "güçlendir": "seismic retrofitting", "bina": "buildings", "betonarme": "reinforced concrete",
    "tarım": "agriculture", "kuraklı": "drought", "çevre": "environment", "enerji": "energy",
    "ekonomi": "economy", "turizm": "tourism", "hukuk": "law", "tarih": "history",
    "osmanlı": "ottoman", "vakıf": "waqf", "vakf": "waqf", "göç": "migration", "kadın": "women",
}


def _ingilizce_bicim(query: str) -> str | None:
    """Türkçe sorgunun İngilizce karşılığı; kelimelerin yarısından azı biliniyorsa None."""
    q, parcalar = _fold_tr(query), []
    bilinen = 0
    for tr, en in _TR_EN_KALIP.items():
        if tr in q:
            q = q.replace(tr, " ")
            parcalar.append(en)
            bilinen += len(tr.split())
    kalan = [t for t in q.split() if len(t) > 2 and t not in _QUERY_STOP]
    bilinmeyen = 0
    for t in kalan:
        en = next((e for k, e in _TR_EN_KOK.items() if t.startswith(k)), None)
        if en:
            parcalar.append(en)
            bilinen += 1
        else:
            bilinmeyen += 1
    return " ".join(parcalar) if parcalar and bilinen >= bilinmeyen else None


def _sorgu_bicimleri(query: str, dil: str | None = None) -> list:
    """Sorgu + varsa eş anlamlı biçimi. Makale bunlardan birine uyarsa ilgili sayılır."""
    q = _fold_tr(query)
    if dil == "en" and (en := _ingilizce_bicim(query)):
        return [query, en]
    bicimler = [query]
    for terim, karsilik in _ES_ANLAMLI.items():
        if _fold_tr(terim) in q:
            bicimler.append(q.replace(_fold_tr(terim), karsilik))
    return bicimler[:2]


def _en_iyi_kapsama(bicimler: list, doc: dict) -> float:
    return max(_coverage(b, doc) for b in bicimler)

# BM25 için sık TR↔EN / kısaltma eşlemeleri (lemma'da kaybolan terimler)
_BM25_SYNONYMS = {
    "yapay": ["yapay", "artificial"],
    "zeka": ["zeka", "zekâ", "intelligence", "yz", "ai"],
    "zekâ": ["zeka", "zekâ", "intelligence", "yz", "ai"],
    "öğrenme": ["öğrenme", "ogrenme", "learning"],
    "makine": ["makine", "machine"],
    "derin": ["derin", "deep"],
}


def _fold_tr(text: str) -> str:
    if not text:
        return ""
    return (
        text.lower()
        .replace("â", "a")
        .replace("î", "i")
        .replace("û", "u")
        .replace("ê", "e")
        .replace("ô", "o")
    )


def _bm25_doc_tokens(title: str, ozet: str, lemma: str) -> list:
    """Başlık + ham özet + lemma — YZ kısaltması / EN karşılık kaybını azaltır."""
    blob = _fold_tr(f"{title or ''} {ozet or ''} {lemma or ''}")
    return blob.split() if blob.strip() else []


def _bm25_query_tokens(query_str: str) -> list:
    """Sorguyu katla + eşanlamlı/kısaltma token'ları ekle."""
    raw = _fold_tr(query_str).split()
    out = list(raw)
    seen = set(raw)
    for tok in raw:
        for syn in _BM25_SYNONYMS.get(tok, []):
            s = _fold_tr(syn)
            if s and s not in seen:
                out.append(s)
                seen.add(s)
    return out or raw


def load_data_and_models():
    """SQLite + Qdrant + BM25 + SBERT + Reranker — tek seferde yükler."""
    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"Veritabanı bulunamadı: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, baslik, ozet, lemmatized_text, konular, detected_lang, "
        "readability_score, ttr, yazarlar, yayin_yili, dergi_adi, yayin_id, doi FROM processed_articles"
    )
    rows = cursor.fetchall()
    conn.close()

    articles = []
    corpus_tokens = []
    doc_id_map = {}

    for row in rows:
        raw_id, title, ozet, lemmatized_text, konular, lang, readability, ttr, yazarlar, yayin_yili, dergi_adi, yayin_id, doi = row
        try:
            doc_id_str = str(int(float(raw_id)))
        except (ValueError, TypeError):
            doc_id_str = str(raw_id)
        search_text = lemmatized_text or ozet or title or ""

        doc_info = {
            "id": doc_id_str,
            "title": title or "Başlık Belirtilmemiş",
            "content": ozet or search_text,
            "discipline": konular or "Belirtilmemiş",
            "search_text": search_text,
            "detected_lang": lang or "tr",
            "readability_score": float(readability) if readability is not None else 0.0,
            "ttr": float(ttr) if ttr is not None else 0.0,
            "yazarlar": yazarlar or "Bilinmiyor",
            "yayin_yili": yayin_yili or "Bilinmiyor",
            "dergi_adi": dergi_adi or "Bilinmiyor",
            "yayin_id": str(yayin_id) if yayin_id else "",
            "doi": doi or "",
        }
        articles.append(doc_info)
        doc_id_map[doc_id_str] = doc_info
        corpus_tokens.append(_bm25_doc_tokens(title, ozet, lemmatized_text))

    bm25 = BM25Okapi(corpus_tokens)

    qdrant_client = semantic_search.get_qdrant_client()
    model = SentenceTransformer(SBERT_MODEL_NAME, device="cpu")
    reranker = CrossEncoder(RERANKER_MODEL, device="cpu")

    return articles, doc_id_map, bm25, qdrant_client, model, reranker


@asynccontextmanager
async def lifespan(app: FastAPI):
    articles, doc_id_map, bm25, qdrant_client, model, reranker = load_data_and_models()
    ml_models["articles"] = articles
    ml_models["doc_id_map"] = doc_id_map
    ml_models["bm25"] = bm25
    ml_models["qdrant_client"] = qdrant_client
    ml_models["model"] = model
    ml_models["reranker"] = reranker
    yield
    ml_models.clear()


app = FastAPI(
    title="NLP Academic Search API",
    description="BM25, Semantik Vektör ve Re-ranker Destekli Hibrit Arama Servisi",
    version="2.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    # Geliştirme: web + Expo / LAN mobil istemci
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 30
    discipline_filter: Optional[str] = None
    lang_filter: Optional[str] = None
    min_year: Optional[int] = None
    max_year: Optional[int] = None
    search_type: Optional[str] = "hybrid"


class ArticleResult(BaseModel):
    id: str
    title: str
    yayin_id: str
    rrf_score: float
    rerank_score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    readability_score: float = 0.0
    ttr: float = 0.0
    discipline: str
    detected_lang: str
    summary_preview: str
    ozet_length: int = 0
    yayin_yili: str = ""
    dergi_adi: str = ""
    yazarlar: str = ""
    trdizin_url: str
    pdf_url: str = ""
    doi_url: str = ""


class ArticleDetail(BaseModel):
    id: str
    title: str
    ozet: str
    yazarlar: str
    yayin_yili: str
    dergi_adi: str
    discipline: str
    detected_lang: str
    yayin_id: str
    doi: str
    readability_score: float
    ttr: float
    trdizin_url: str
    pdf_url: str = ""
    doi_url: str = ""


class SearchStats(BaseModel):
    expanded_queries: List[str]
    bm25_candidates: int
    vector_candidates: int
    fused_candidates: int
    after_filters: int
    reranked: int
    elapsed_ms: int
    reranker_threshold: float


class SearchResponse(BaseModel):
    query: str
    search_type: str
    total_results: int
    results: List[ArticleResult]
    stats: SearchStats



def _expand_query(query: str) -> list:
    """Genel genişletme: Google yok. En fazla 1 EN karşılık (gürültü/hız)."""
    q = query.strip()
    if not q:
        return []
    queries = [q]
    folded = _fold_tr(q)
    # tek ek varyant — çoklu encode/BM25 patlamasını önler
    if "yapay" in folded and ("zeka" in folded or "zeka" in folded.replace("zekâ", "zeka")):
        en = "artificial intelligence"
        if "hukuk" in folded:
            en = "artificial intelligence law"
        queries.append(en)
    elif "makine" in folded and ("ogrenme" in folded or "ogren" in folded):
        queries.append("machine learning")
    elif "hukuk" in folded and len(queries) == 1:
        queries.append(folded.replace("hukuk", "law"))
    # uniq koru sıra
    out, seen = [], set()
    for x in queries:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def _bm25_search(query_str: str, bm25, articles, top_k=50, score_sink: dict = None):
    """BM25 top-K listesi. score_sink verilirse tüm korpus skorları da toplanır.

    Top-K dışında kalan (ama vektör tarafından getirilen) dokümanların da
    gerçek BM25 skoru gösterilebilsin diye tam skor dizisi biriktirilir.
    """
    tokens = _bm25_query_tokens(query_str)
    scores = bm25.get_scores(tokens)
    if score_sink is not None:
        for i, s in enumerate(scores):
            if s <= 0:
                continue
            doc_id = articles[i]["id"]
            if s > score_sink.get(doc_id, 0.0):
                score_sink[doc_id] = float(s)
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{"id": articles[i]["id"], "rank": r + 1, "score": float(scores[i])}
            for r, i in enumerate(top_idx)]


def _vector_search(query_str: str, qdrant_client, model, top_k=50, lang=None):
    """Normalize embedding + HTTP search — indeks ile aynı uzay, Metal/query_points sorununu atlar."""
    import json
    import urllib.request

    q_vec = model.encode(query_str, normalize_embeddings=True).tolist()
    istek = {"vector": q_vec, "limit": top_k, "with_payload": True}
    if lang:
        # Dil sonradan değil aramanın içinde süzülür; Türkçe sorgu İngilizce makaleyi anlamdan bulur
        istek["filter"] = {"must": [{"key": "detected_lang", "match": {"value": lang}}]}
        istek["params"] = {"exact": True}
    body = json.dumps(istek).encode()
    host = os.environ.get("QDRANT_HOST", "127.0.0.1")
    port = int(os.environ.get("QDRANT_PORT", "6333"))
    req = urllib.request.Request(
        f"http://{host}:{port}/collections/academic_articles/points/search",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.load(resp)
    results = []
    for rank, hit in enumerate(data.get("result") or [], 1):
        payload = hit.get("payload") or {}
        raw_doc_id = payload.get("doc_id", str(hit.get("id")))
        try:
            did = str(int(float(raw_doc_id)))
        except (ValueError, TypeError):
            did = str(raw_doc_id)
        results.append({"id": did, "rank": rank, "score": float(hit.get("score") or 0.0)})
    return results


def _vector_scores_for(query_str: str, doc_ids: list, model) -> dict:
    """Verilen dokümanların indeksli vektörlerine kosinüs skoru (BM25 modunda gösterim için)."""
    import json
    import urllib.request

    ids = [int(d) for d in doc_ids if str(d).isdigit()]
    if not ids:
        return {}
    q_vec = model.encode(query_str, normalize_embeddings=True).tolist()
    body = json.dumps({
        "vector": q_vec,
        "limit": len(ids),
        "filter": {"must": [{"has_id": ids}]},
        "with_payload": False,
    }).encode()
    host = os.environ.get("QDRANT_HOST", "127.0.0.1")
    port = int(os.environ.get("QDRANT_PORT", "6333"))
    req = urllib.request.Request(
        f"http://{host}:{port}/collections/academic_articles/points/search",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.load(resp)
    except Exception:
        return {}
    return {str(h.get("id")): float(h.get("score") or 0.0) for h in data.get("result") or []}


def _rerank_scores(query: str, docs: list, reranker_model) -> list:
    """Eşiksiz, sırayı değiştirmeyen reranker skoru (tekil modlarda bilgi amaçlı)."""
    if not docs:
        return []
    pairs = [
        [query, f"{(d.get('title') or '')[:200]}. {(d.get('content') or '')[:280]}".strip()]
        for d in docs
    ]
    raw = reranker_model.predict(pairs, batch_size=16)
    return [float(s) for s in 1 / (1 + np.exp(-np.asarray(raw, dtype=float)))]


def _passes_request_filters(doc: dict, request) -> bool:
    """Dil / yıl / alan filtreleri — tüm aday ekleme yollarında ortak."""
    if request.discipline_filter:
        doc_disc = (doc.get("discipline") or "").lower()
        if request.discipline_filter.lower() not in doc_disc:
            return False
    if request.lang_filter:
        lang = (doc.get("detected_lang") or "").strip().lower()
        if lang != request.lang_filter.strip().lower():
            return False
    if request.min_year or request.max_year:
        doc_year = doc.get("yayin_yili")
        if doc_year and str(doc_year).strip().isdigit():
            y = int(doc_year)
            if request.min_year and y < request.min_year:
                return False
            if request.max_year and y > request.max_year:
                return False
        elif request.min_year or request.max_year:
            return False
    return True


def _rrf(bm25_res, vec_res, k=60, vec_w=0.4, bm25_w=0.6):
    scores = {}
    for r in bm25_res:
        scores[r["id"]] = scores.get(r["id"], 0.0) + (bm25_w / (k + r["rank"]))
    for r in vec_res:
        scores[r["id"]] = scores.get(r["id"], 0.0) + (vec_w / (k + r["rank"]))
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _rerank(query: str, candidates: list, reranker_model, top_k=30):
    """Tek sorgu + kısa metin — CrossEncoder maliyeti O(n) tutulur."""
    if not candidates:
        return []
    # hız: en fazla 12 aday, metin kısalt
    cands = candidates[: max(24, top_k)]
    pairs = []
    for doc in cands:
        title = (doc.get("title") or "")[:200]
        body = (doc.get("content") or "")[:280]
        pairs.append([query, f"{title}. {body}".strip()])

    scores = reranker_model.predict(pairs, batch_size=16)
    norm_scores = 1 / (1 + np.exp(-np.asarray(scores, dtype=float)))

    results = []
    for doc, s in zip(cands, norm_scores):
        s = float(s)
        if s >= RERANKER_THRESHOLD:
            doc_copy = doc.copy()
            doc_copy["rerank_score"] = round(s, 4)
            results.append(doc_copy)

    results.sort(key=lambda x: x["rerank_score"], reverse=True)
    return results[:top_k]


@app.get("/")
def health_check():
    total = len(ml_models.get("articles", []))
    return {
        "status": "active",
        "service": "NLP Academic Search API v2",
        "indexed_articles": total,
        "db_path": DB_PATH,
        "qdrant_mode": "server" if os.environ.get("QDRANT_HOST") else "local",
        "qdrant_host": os.environ.get("QDRANT_HOST", ""),
        "qdrant_path": os.environ.get("QDRANT_PATH", ""),
    }


@app.get("/pdf/{yayin_id}")
def pdf_redirect(yayin_id: str):
    """Telefondan erişilebilir PDF yönlendirici (eski 8766 proxy yerine)."""
    try:
        url = trdizin_links.resolve_pdf_url(yayin_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"TRDizin hata: {exc}") from exc
    if url:
        return RedirectResponse(url, status_code=302)
    detail = trdizin_links.detail_url(yayin_id)
    if detail:
        return RedirectResponse(detail, status_code=302)
    raise HTTPException(status_code=404, detail="PDF yok")


def _public_base(http: Request) -> str:
    """İstemcinin bağlandığı API kökü (LAN IP dahil)."""
    env = (os.environ.get("PUBLIC_API_BASE") or "").strip().rstrip("/")
    if env:
        return env
    return str(http.base_url).rstrip("/")


@app.get("/article/{article_id}", response_model=ArticleDetail)
def get_article(article_id: str, http: Request):
    doc_id_map = ml_models.get("doc_id_map") or {}
    try:
        key = str(int(float(article_id)))
    except (ValueError, TypeError):
        key = str(article_id)
    doc = doc_id_map.get(key)
    if not doc:
        raise HTTPException(status_code=404, detail="Makale bulunamadı.")
    yayin_id = doc.get("yayin_id", "")
    base = _public_base(http)
    return ArticleDetail(
        id=str(doc["id"]),
        title=doc["title"],
        ozet=doc.get("content") or "",
        yazarlar=doc.get("yazarlar") or "",
        yayin_yili=str(doc.get("yayin_yili") or ""),
        dergi_adi=doc.get("dergi_adi") or "",
        discipline=doc.get("discipline") or "",
        detected_lang=doc.get("detected_lang") or "tr",
        yayin_id=yayin_id,
        doi=doc.get("doi") or "",
        readability_score=float(doc.get("readability_score") or 0.0),
        ttr=float(doc.get("ttr") or 0.0),
        trdizin_url=trdizin_links.detail_url(yayin_id),
        pdf_url=trdizin_links.pdf_click_url(yayin_id, base=base) if yayin_id else "",
        doi_url=trdizin_links.doi_url(doc.get("doi", "")),
    )


@app.post("/search", response_model=SearchResponse)
def search_articles(body: SearchRequest, http: Request):
    query = body.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Arama sorgusu boş olamaz.")

    articles = ml_models["articles"]
    doc_id_map = ml_models["doc_id_map"]
    bm25 = ml_models["bm25"]
    qdrant_client = ml_models["qdrant_client"]
    model = ml_models["model"]
    reranker = ml_models["reranker"]

    started = time.perf_counter()
    expanded_queries = _expand_query(query)
    bm25_all_scores: dict = {}

    want_k = max(1, min(int(body.top_k or 30), 50))
    # Dil filtresi varken havuzu büyüt — TR ağırlıklı korpusta EN yeterince gelsin
    pool_boost = 4 if body.lang_filter else 1
    dil = (body.lang_filter or "").strip().lower() or None
    if body.search_type == "semantic":
        all_bm25 = []
        all_vec = []
        for q in expanded_queries[:2]:
            all_vec.extend(
                _vector_search(q, qdrant_client, model, top_k=max(100, want_k * 4 * pool_boost), lang=dil)
            )
        hybrid_candidates = [(r["id"], 1.0 / r["rank"]) for r in all_vec][: max(120, want_k * 5 * pool_boost)]

    elif body.search_type == "bm25":
        all_bm25 = []
        all_vec = []
        bm25_queries = [query]
        if (body.lang_filter or "").lower() == "en":
            for eq in expanded_queries[1:]:
                if eq not in bm25_queries:
                    bm25_queries.append(eq)
        for bq in bm25_queries[:2]:
            all_bm25.extend(
                _bm25_search(
                    bq, bm25, articles, top_k=max(300, want_k * 10 * pool_boost), score_sink=bm25_all_scores
                )
            )
        hybrid_candidates = [(r["id"], float(r["score"])) for r in all_bm25]
        # skora göre uniq
        best = {}
        for did, sc in hybrid_candidates:
            if did not in best or sc > best[did]:
                best[did] = sc
        hybrid_candidates = sorted(best.items(), key=lambda x: x[1], reverse=True)[
            : max(120, want_k * 5 * pool_boost)
        ]

    else:
        all_bm25, all_vec = [], []
        bm25_pool = max(300, want_k * 10 * pool_boost)
        vec_pool = max(120, want_k * 4 * pool_boost)
        fuse_pool = max(120, want_k * 5 * pool_boost)
        bicimler = _sorgu_bicimleri(query, dil)
        # BM25: orijinal + eş anlamlı + (EN filtrede) İngilizce genişletme
        bm25_queries = list(bicimler)
        if (body.lang_filter or "").lower() == "en":
            for eq in expanded_queries[1:]:
                if eq not in bm25_queries:
                    bm25_queries.append(eq)
        all_bm25 = []
        for bq in bm25_queries[:3]:
            all_bm25.extend(
                _bm25_search(bq, bm25, articles, top_k=bm25_pool, score_sink=bm25_all_scores)
            )
        # Vektör: orijinal + en fazla 1 EN varyant + eş anlamlı
        for q in expanded_queries[:2] + bicimler[1:]:
            all_vec.extend(_vector_search(q, qdrant_client, model, top_k=vec_pool, lang=dil))
        hybrid_candidates = _rrf(all_bm25, all_vec, k=60)[:fuse_pool]

    # Her doküman için en iyi BM25 / vektör skoru ve sırası (UI'da skor kırılımı)
    bm25_best: dict = {}
    for r in all_bm25:
        prev = bm25_best.get(r["id"])
        if prev is None or r["score"] > prev["score"]:
            bm25_best[r["id"]] = r
    vec_best: dict = {}
    for r in all_vec:
        prev = vec_best.get(r["id"])
        if prev is None or r["score"] > prev["score"]:
            vec_best[r["id"]] = r

    candidates = []
    seen = set()
    for doc_id, rrf_score in hybrid_candidates:
        if doc_id in seen:
            continue
        doc = doc_id_map.get(str(doc_id))
        if not doc:
            continue
        if not _passes_request_filters(doc, body):
            continue

        doc_data = doc.copy()
        doc_data["rrf_score"] = rrf_score
        candidates.append(doc_data)
        seen.add(doc_id)

    pure_mode = body.search_type in ("semantic", "bm25")
    vec_extra: dict = {}

    if pure_mode:
        # Tekil modlar kendi skorlarıyla sıralanır; hibrit kapıları/reranker sırası uygulanmaz.
        if body.search_type == "semantic":
            candidates.sort(
                key=lambda d: vec_best.get(str(d["id"]), {}).get("score", 0.0), reverse=True
            )
        else:
            candidates.sort(
                key=lambda d: bm25_best.get(str(d["id"]), {}).get("score", 0.0), reverse=True
            )
        filtered_count = len(candidates)
        reranked = [c.copy() for c in candidates[:want_k]]
        for d, s in zip(reranked, _rerank_scores(query, reranked, reranker)):
            d["rerank_score"] = round(s, 4)
        if body.search_type == "semantic":
            _bm25_search(query, bm25, articles, top_k=1, score_sink=bm25_all_scores)
        else:
            vec_extra = _vector_scores_for(query, [str(d["id"]) for d in reranked], model)
    else:
        # Lexical kapı — özel kelime yok
        fuzyon = list(candidates)
        lex = [c for c in candidates if any(_lexical_keep(b, c) for b in bicimler)]
        if lex:
            candidates = lex
        # top_k doldurmak için BM25 kuyruğundan lexical geçen ekle (eleme değil, tamamlama)
        if len(candidates) < want_k and all_bm25:
            have = {str(c["id"]) for c in candidates}
            for r in all_bm25:
                if len(candidates) >= max(want_k * 2, 40):
                    break
                did = str(r["id"])
                if did in have:
                    continue
                doc = doc_id_map.get(did)
                if not doc or not _passes_request_filters(doc, body):
                    continue
                doc_data = doc.copy()
                doc_data["rrf_score"] = float(r.get("score") or 0) * 1e-4
                if any(_lexical_keep(b, doc_data) for b in bicimler):
                    candidates.append(doc_data)
                    have.add(did)
        # Uzun sorguda kelime kapısı çok az sonuç bırakabiliyor: en iyi vektör ve
        # BM25 adaylarıyla tamamla, hangisinin ilgili olduğuna reranker karar versin
        yedek_ids = set()
        if len(candidates) < want_k:
            have = {str(c["id"]) for c in candidates}
            for kaynak in (vec_best, bm25_best):
                sirali = sorted(
                    (c for c in fuzyon if str(c["id"]) in kaynak),
                    key=lambda c: kaynak[str(c["id"])]["rank"],
                )
                for c in sirali[:15]:
                    if str(c["id"]) not in have:
                        candidates.append(c)
                        have.add(str(c["id"]))
                        yedek_ids.add(str(c["id"]))
        # başlık sinyali: yeterince aday varsa başlık kapsamı ile öne al (eleme değil)
        qn = len(_content_tokens(query))
        if qn >= 2 and len(candidates) >= 6:
            titled = [c for c in candidates if _en_iyi_kapsama(bicimler, {"title": c.get("title", ""), "content": ""}) >= 0.5]
            if len(titled) >= 3:
                candidates = titled + [c for c in candidates if c not in titled]
        candidates.sort(
            key=lambda d: (_en_iyi_kapsama(bicimler, d), float(d.get("rrf_score") or 0)),
            reverse=True,
        )

        filtered_count = len(candidates)
        want = want_k
        # rerank havuzu: istenen kadar (+yedek); sonuç SAYISINI kesme — sıralama için skorla
        havuz = min(len(candidates), max(want, want * 2, 40 if yedek_ids else 0))
        en_iyi: dict = {}
        for b in bicimler:
            for d in _rerank(b, candidates, reranker, top_k=havuz):
                onceki = en_iyi.get(str(d["id"]))
                if onceki is None or d["rerank_score"] > onceki["rerank_score"]:
                    en_iyi[str(d["id"])] = d
        reranked = list(en_iyi.values())
        if not reranked and candidates:
            for doc in candidates[:want]:
                d = doc.copy()
                d["rerank_score"] = round(float(d.get("rrf_score", 0.0)), 4)
                reranked.append(d)

        # Sıralama: rerank × kapsama (eleme YOK — kullanıcı top_k kadar ister)
        for d in reranked:
            cov = _en_iyi_kapsama(bicimler, d)
            title_cov = _en_iyi_kapsama(bicimler, {"title": d.get("title", ""), "content": ""})
            blend = 0.40 * cov + 0.60 * title_cov
            if dil and str(d["id"]) in yedek_ids:
                # Başka dildeki makalede sorgunun kelimeleri geçmez; bu yüzden cezalandırma
                blend = max(blend, 0.5)
            raw = float(d.get("rerank_score") or 0)
            d["_coverage"] = cov
            d["_title_cov"] = title_cov
            d["rerank_score"] = round(raw * (0.20 + 0.80 * blend), 4)
        reranked.sort(key=lambda x: (x["rerank_score"], x.get("_coverage", 0)), reverse=True)
        if dil and yedek_ids and len(bicimler) == 1:
            # Reranker farklı dildeki çiftleri ayırt edemiyor (hepsine yakın puan);
            # kelimeyle eşleşmeyenler anlam benzerliğine göre sıralanır
            eslesen = [d for d in reranked if str(d["id"]) not in yedek_ids]
            yedek = [d for d in reranked if str(d["id"]) in yedek_ids]
            yedek.sort(key=lambda d: vec_best.get(str(d["id"]), {}).get("score", 0.0), reverse=True)
            reranked = eslesen + yedek
        reranked = reranked[:want]

    pdf_base = _public_base(http)
    results = []
    for doc in reranked:
        content = doc.get("content", "")
        yayin_id = doc.get("yayin_id", "")
        doc_id = str(doc["id"])
        bm = bm25_best.get(doc_id)
        vc = vec_best.get(doc_id)
        bm25_value = float(bm["score"]) if bm else bm25_all_scores.get(doc_id, 0.0)
        results.append(ArticleResult(
            id=doc_id,
            title=doc["title"],
            yayin_id=yayin_id,
            rrf_score=round(doc.get("rrf_score", 0.0), 5),
            rerank_score=doc.get("rerank_score", 0.0),
            bm25_score=round(bm25_value, 4),
            vector_score=round(float(vc["score"]), 4) if vc else round(vec_extra.get(doc_id, 0.0), 4),
            bm25_rank=int(bm["rank"]) if bm else None,
            vector_rank=int(vc["rank"]) if vc else None,
            readability_score=float(doc.get("readability_score") or 0.0),
            ttr=float(doc.get("ttr") or 0.0),
            discipline=doc["discipline"],
            detected_lang=doc.get("detected_lang", "tr"),
            summary_preview=content[:260] + "..." if len(content) > 260 else content,
            ozet_length=len(content),
            yayin_yili=str(doc.get("yayin_yili") or ""),
            dergi_adi=doc.get("dergi_adi") or "",
            yazarlar=doc.get("yazarlar") or "",
            trdizin_url=trdizin_links.detail_url(yayin_id),
            pdf_url=trdizin_links.pdf_click_url(yayin_id, base=pdf_base) if yayin_id else "",
            doi_url=trdizin_links.doi_url(doc.get("doi", "")),
        ))

    return SearchResponse(
        query=query,
        search_type=body.search_type or "hybrid",
        total_results=len(results),
        results=results,
        stats=SearchStats(
            expanded_queries=expanded_queries,
            bm25_candidates=len(bm25_best),
            vector_candidates=len(vec_best),
            fused_candidates=len(hybrid_candidates),
            after_filters=filtered_count,
            reranked=len(reranked),
            elapsed_ms=int((time.perf_counter() - started) * 1000),
            reranker_threshold=RERANKER_THRESHOLD,
        ),
    )



def print_header(title: str):
    print("\n" + "=" * 75)
    print(f"  {title}")
    print("=" * 75)


def run_full_pipeline():
    """Tüm aşamaları sırayla çalıştırır."""
    import embedding_pipeline
    import linguistic_analysis
    import preprocessing
    import vector_indexing

    start = time.time()
    print_header("UÇTAN UCA TAM NLP PIPELINE")

    print_header("AŞAMA 1: Ön İşleme (preprocessing.py)")
    preprocessing.main()

    print_header("AŞAMA 2a: Dilbilimsel Analizler (linguistic_analysis.py)")
    linguistic_analysis.main()

    print_header("AŞAMA 2b: Qdrant Vektör İndeksleme (vector_indexing.py)")
    vector_indexing.main()

    print_header("AŞAMA 3: Embedding Eğitimi ve Karşılaştırma (embedding_pipeline.py)")
    embedding_pipeline.main()

    elapsed = time.time() - start
    print_header(f"PIPELINE TAMAMLANDI — Toplam Süre: {elapsed:.2f}s")


def run_benchmark():
    """50 sorgu benchmark — benchmark.py modülüne delege eder."""
    import benchmark
    benchmark.run_benchmark(k=5)


def main_menu():
    import advanced_search_cli
    import embedding_pipeline
    import hybrid_search
    import linguistic_analysis
    import preprocessing
    import vector_indexing

    while True:
        print_header("NLP ACADEMIC SEARCH — ANA KONSOL")
        print("  [1]  FastAPI Arama Servisi (http://127.0.0.1:8001)")
        print("  [2]  Uçtan Uca Tam Pipeline (Aşama 1 → 2a → 2b → 3)")
        print("  [3]  Aşama 1: Ön İşleme (preprocessing.py)")
        print("  [4]  Aşama 2a: Dilbilimsel Analizler (linguistic_analysis.py)")
        print("  [5]  Aşama 2b: Qdrant İndeksleme (vector_indexing.py)")
        print("  [6]  Aşama 3: Embedding Eğitimi (embedding_pipeline.py)")
        print("  [7]  CLI: Gelişmiş Filtreli Arama (advanced_search_cli.py)")
        print("  [8]  CLI: Hibrit Arama (hybrid_search.py)")
        print("  [9]  CLI: Semantik Arama (semantic_search.py)")
        print("  [10] Benchmark: Precision@K Raporu")
        print("  [0]  Çıkış")
        print("-" * 75)

        choice = input("👉 Seçiminiz (0-10): ").strip()

        if choice == "1":
            uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
        elif choice == "2":
            run_full_pipeline()
        elif choice == "3":
            preprocessing.main()
        elif choice == "4":
            linguistic_analysis.main()
        elif choice == "5":
            vector_indexing.main()
        elif choice == "6":
            embedding_pipeline.main()
        elif choice == "7":
            advanced_search_cli.main()
        elif choice == "8":
            hybrid_search.main()
        elif choice == "9":
            semantic_search.main()
        elif choice == "10":
            run_benchmark()
        elif choice == "0":
            break
        else:
            print("⚠️  Geçersiz seçim.")

        input("\n... Devam etmek için Enter ...")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NLP Academic Search Launcher")
    parser.add_argument("--api", action="store_true", help="Doğrudan FastAPI başlat")
    args = parser.parse_args()

    if args.api:
        uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=False)
    else:
        main_menu()