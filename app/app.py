import os
from pathlib import Path
import sqlite3
import warnings

import numpy as np
import streamlit as st
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from deep_translator import GoogleTranslator

import trdizin_links

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

DB_PATH = os.environ.get(
    "ACADEMIC_DB_PATH",
    str(Path.home() / "Library/Application Support/nlp_academic_search/processed_academic_data.sqlite3"),
)
QDRANT_HOST = os.environ.get("QDRANT_HOST", "127.0.0.1")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", "6333"))
QDRANT_PATH = os.environ.get("QDRANT_PATH", "./qdrant_db")
COLLECTION_NAME = "academic_articles"
SBERT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RERANKER_MODEL = "BAAI/bge-reranker-large"
RERANKER_THRESHOLD = 0.35

st.set_page_config(
    page_title="NLP Academic Search Engine",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_all_resources():
    if not os.path.exists(DB_PATH):
        st.error(f"Veritabanı bulunamadı: {DB_PATH}")
        st.stop()

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, baslik, ozet, lemmatized_text, yazarlar, yayin_yili, dergi_adi,
               detected_lang, readability_score, ttr, konular, yayin_id, doi
        FROM processed_articles
    """)
    rows = cursor.fetchall()
    conn.close()

    articles = []
    corpus_tokens = []
    doc_id_map = {}

    for row in rows:
        (raw_id, title, ozet, lemmatized_text, yazarlar, yayin_yili,
         dergi_adi, lang, readability, ttr, konular, yayin_id, doi) = row

        try:
            doc_id_str = str(int(float(raw_id)))
        except (ValueError, TypeError):
            doc_id_str = str(raw_id)

        search_text = lemmatized_text or ozet or title or ""

        doc_info = {
            "id": doc_id_str,
            "title": title or "Başlık Belirtilmemiş",
            "content": ozet or search_text,
            "search_text": search_text,
            "yazarlar": yazarlar or "Bilinmiyor",
            "yayin_yili": yayin_yili or "Bilinmiyor",
            "dergi_adi": dergi_adi or "Bilinmiyor",
            "detected_lang": lang or "tr",
            "readability_score": float(readability) if readability is not None else 0.0,
            "ttr": float(ttr) if ttr is not None else 0.0,
            "discipline": konular or "Belirtilmemiş",
            "yayin_id": str(yayin_id) if yayin_id else "",
            "doi": doi or "",
        }
        articles.append(doc_info)
        doc_id_map[doc_id_str] = doc_info
        corpus_tokens.append(search_text.lower().split() if search_text else [])


    bm25 = BM25Okapi(corpus_tokens)

    qdrant_host = os.environ.get("QDRANT_HOST", None)
    qdrant_port = int(os.environ.get("QDRANT_PORT", 6333))

    if qdrant_host:
        qdrant_client = QdrantClient(host=qdrant_host, port=qdrant_port)
    else:
        lock_file = os.path.join(QDRANT_PATH, ".lock")
        if os.path.exists(lock_file):
            try:
                os.remove(lock_file)
            except OSError:
                pass
        qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT) if QDRANT_HOST else QdrantClient(path=QDRANT_PATH)

    embedding_model = SentenceTransformer(SBERT_MODEL)

    reranker = CrossEncoder(RERANKER_MODEL)

    return articles, doc_id_map, bm25, qdrant_client, embedding_model, reranker


with st.spinner("Modeller ve akademik veritabanı yükleniyor..."):
    articles, doc_id_map, bm25, qdrant_client, embedding_model, reranker = load_all_resources()



def _bm25_search(query_str, top_k=50):
    tokens = query_str.lower().split()
    scores = bm25.get_scores(tokens)
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{"id": articles[i]["id"], "rank": r + 1, "score": scores[i]}
            for r, i in enumerate(top_idx)]


def _vector_search(query_str, top_k=50):
    q_vec = embedding_model.encode(query_str).tolist()
    response = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=q_vec,
        limit=top_k,
        with_payload=True
    )
    results = []
    for rank, hit in enumerate(response.points, 1):
        payload = hit.payload or {}
        raw_doc_id = payload.get("doc_id", str(hit.id))
        try:
            did = str(int(float(raw_doc_id)))
        except (ValueError, TypeError):
            did = str(raw_doc_id)
        results.append({"id": did, "rank": rank, "score": hit.score})
    return results


def _rrf(bm25_res, vec_res, k=60, vec_w=0.7, bm25_w=0.3):
    scores = {}
    for r in bm25_res:
        scores[r["id"]] = scores.get(r["id"], 0.0) + (bm25_w / (k + r["rank"]))
    for r in vec_res:
        scores[r["id"]] = scores.get(r["id"], 0.0) + (vec_w / (k + r["rank"]))
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _expand_query(query):
    """Sorguyu hem İngilizce'ye hem Türkçe'ye çevirip genişletir."""
    queries = {query.strip()}
    try:
        to_en = GoogleTranslator(source='auto', target='en').translate(query.strip())
        if to_en:
            queries.add(to_en.strip())
    except Exception:
        pass
    try:
        to_tr = GoogleTranslator(source='auto', target='tr').translate(query.strip())
        if to_tr:
            queries.add(to_tr.strip())
    except Exception:
        pass
    return list(queries)


def _rerank(query, candidates, top_k=5):
    if not candidates:
        return []

    expanded = _expand_query(query)

    pairs = []
    pair_map = []
    for idx, doc in enumerate(candidates):
        doc_text = f"{doc.get('title', '')}. {doc.get('content', '')}".strip()
        for q in expanded:
            pairs.append([q, doc_text])
            pair_map.append(idx)

    scores = reranker.predict(pairs)
    norm_scores = 1 / (1 + np.exp(-scores))

    doc_scores = {}
    for idx, score in zip(pair_map, norm_scores):
        if idx not in doc_scores or score > doc_scores[idx]:
            doc_scores[idx] = score

    results = []
    for idx, doc in enumerate(candidates):
        s = float(doc_scores.get(idx, 0.0))
        if s >= RERANKER_THRESHOLD:
            doc_copy = doc.copy()
            doc_copy["rerank_score"] = round(s, 4)
            results.append(doc_copy)

    results.sort(key=lambda x: x["rerank_score"], reverse=True)
    return results[:top_k]



st.sidebar.title("🎓 Academic Search")
st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Arama Ayarları")
top_k_input = st.sidebar.slider("Getirilecek Makale Sayısı (Top-K):", 1, 20, 5)

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Filtreler")

all_langs = sorted(set(d.get("detected_lang", "tr") for d in doc_id_map.values()))
selected_lang = st.sidebar.multiselect("Dil Seçimi:", all_langs, default=all_langs)

all_years = []
for d in doc_id_map.values():
    y = d.get("yayin_yili")
    if y and str(y).strip().isdigit():
        all_years.append(int(y))
if all_years:
    year_min, year_max = min(all_years), max(all_years)
    selected_years = st.sidebar.slider("Yayın Yılı Aralığı:", year_min, year_max, (year_min, year_max))
else:
    selected_years = (0, 9999)

all_disciplines = set()
for d in doc_id_map.values():
    disc = d.get("discipline", "")
    if disc and disc != "Belirtilmemiş":
        for part in disc.split(","):
            cleaned = part.strip()
            if cleaned:
                all_disciplines.add(cleaned)
all_disciplines = sorted(all_disciplines)
selected_disciplines = st.sidebar.multiselect(
    "Disiplin / Konu:", all_disciplines, default=[],
    help="Boş bırakılırsa tüm disiplinler dahil edilir."
)

min_readability = st.sidebar.slider("Minimum Okunabilirlik (Ateşman/Flesch):", -100.0, 100.0, -100.0)



st.title("🔍 Akademik Makale Arama Motoru")
st.markdown("BM25 + Qdrant Vektör Uzayı + **BGE-Reranker** ile Anlamsal Arama")

query = st.text_input(
    "Arama sorgunuzu giriniz:",
    placeholder="Örn: 'yapay zekanın hukuk üzerindeki etkisi' veya 'quantum computing'"
)

if query:
    disc_key = '-'.join(sorted(selected_disciplines)) if selected_disciplines else "ALL"
    cache_key = f"results_{query}_{'-'.join(sorted(selected_lang))}_{selected_years}_{disc_key}_{min_readability}"

    if cache_key not in st.session_state:
        with st.spinner("Anlamsal uzayda arama ve Re-ranking yapılıyor..."):
            expanded_queries = _expand_query(query)

            all_bm25, all_vec = [], []
            for q in expanded_queries:
                all_bm25.extend(_bm25_search(q, top_k=50))
                all_vec.extend(_vector_search(q, top_k=50))

            hybrid = _rrf(all_bm25, all_vec, k=60)[:30]

            vec_best = {}
            for r in all_vec:
                did = r["id"]
                s = float(r.get("score", 0.0))
                if did not in vec_best or s > vec_best[did]:
                    vec_best[did] = s

            candidates = []
            seen = set()
            for doc_id, rrf_score in hybrid:
                if doc_id in seen:
                    continue
                doc = doc_id_map.get(str(doc_id))
                if not doc:
                    continue

                if doc["detected_lang"].lower() not in [l.lower() for l in selected_lang]:
                    continue

                doc_year = doc.get("yayin_yili")
                if doc_year and str(doc_year).strip().isdigit():
                    y = int(doc_year)
                    if y < selected_years[0] or y > selected_years[1]:
                        continue

                if selected_disciplines:
                    doc_disc = doc.get("discipline", "")
                    doc_parts = {p.strip().lower() for p in doc_disc.split(",") if p.strip()}
                    sel_lower = {s.lower() for s in selected_disciplines}
                    if not doc_parts.intersection(sel_lower):
                        continue

                if doc["readability_score"] < min_readability:
                    continue

                doc_data = doc.copy()
                doc_data["rrf_score"] = round(float(rrf_score), 5)
                doc_data["vector_score"] = round(float(vec_best.get(doc_id, 0.0)), 4)
                candidates.append(doc_data)
                seen.add(doc_id)

            st.session_state[cache_key] = _rerank(query, candidates, top_k=30)

    all_results = st.session_state[cache_key]
    results = all_results[:top_k_input]

    st.markdown(f"### 🏆 En Alakalı Sonuçlar ({len(results)} makale)")

    if not results:
        st.warning("Filtrelere veya arama kriterlerine uygun makale bulunamadı.")
    else:
        for idx, row in enumerate(results, 1):
            with st.container():
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.subheader(f"📌 {idx}. {row['title']}")
                    yayin_id = row.get('yayin_id', '')
                    meta_line = (
                        f"✍️ **Yazarlar:** {row.get('yazarlar', 'Bilinmiyor')} | "
                        f"📅 **Yıl:** {row.get('yayin_yili', '?')} | "
                        f"📖 **Dergi:** {row.get('dergi_adi', '?')}"
                    )
                    if yayin_id:
                        detail = trdizin_links.detail_url(yayin_id)
                        meta_line += f" | [🔗 TRDizin]({detail})"
                        # İmzalı TRDizin URL expire olur → yerel proxy her tıklamada taze link üretir
                        pdf_url = trdizin_links.pdf_click_url(yayin_id)
                        if pdf_url:
                            meta_line += f" | [📄 PDF]({pdf_url})"
                    doi_href = trdizin_links.doi_url(row.get("doi", ""))
                    if doi_href:
                        meta_line += f" | [DOI]({doi_href})"
                    st.caption(meta_line)
                    st.write(f"📝 **Özet:** {row['content'][:350]}...")
                with col2:
                    st.metric(label="Re-ranker", value=f"{row.get('rerank_score', 0.0):.4f}")
                    st.caption(
                        f"RRF: **{row.get('rrf_score', 0.0):.4f}** · "
                        f"Vektör: **{row.get('vector_score', 0.0):.4f}**"
                    )
                    st.caption(f"🌐 Dil: **{str(row.get('detected_lang', 'tr')).upper()}**")
                    st.caption(f"📖 Okunabilirlik: **{row.get('readability_score', 0.0):.1f}**")
                    ttr_val = row.get('ttr', 0.0)
                    if ttr_val:
                        st.caption(f"🔤 TTR: **{ttr_val:.3f}**")
                st.divider()