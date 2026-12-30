import os
import sqlite3
import warnings

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

import semantic_search

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

DB_PATH = "processed_academic_data.sqlite3"


def load_data_and_models():
    """SQLite + BM25 + Qdrant + SBERT yükler."""
    print("📂 SQLite'tan veriler yükleniyor...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT id, baslik, ozet, lemmatized_text, konular, detected_lang "
        "FROM processed_articles"
    )
    rows = cursor.fetchall()
    conn.close()

    articles = []
    corpus_tokens = []
    doc_id_map = {}

    for row in rows:
        raw_id, title, ozet, lemmatized_text, konular, lang = row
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
        }
        articles.append(doc_info)
        doc_id_map[doc_id_str] = doc_info

        tokens = search_text.lower().split() if search_text else []
        corpus_tokens.append(tokens)

    print(f"✅ {len(articles)} makale yüklendi.")

    print("🧠 BM25 İndeksi oluşturuluyor...")
    bm25 = BM25Okapi(corpus_tokens)

    print("💾 Qdrant bağlantısı kuruluyor...")
    qdrant_client = semantic_search.get_qdrant_client()

    print("🤖 SBERT Modeli yükleniyor...")
    model = SentenceTransformer(semantic_search.SBERT_MODEL_NAME)

    return articles, doc_id_map, bm25, qdrant_client, model


def bm25_search(query: str, bm25, articles, top_k: int = 50) -> list:
    """BM25 lexical arama."""
    query_tokens = query.lower().split()
    scores = bm25.get_scores(query_tokens)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

    return [
        {"id": str(articles[idx]["id"]), "rank": rank + 1, "score": scores[idx]}
        for rank, idx in enumerate(top_indices)
    ]


def vector_search(query: str, qdrant_client, model, top_k: int = 50) -> list:
    """Qdrant dense vector arama — semantic_search modülüne delege eder."""
    return semantic_search.vector_search(query, qdrant_client, model, top_k=top_k)


def reciprocal_rank_fusion(bm25_results, vector_results,
                           k=60, vector_weight=0.7, bm25_weight=0.3) -> list:
    """
    Basit RRF birleştirme — keyword filter OLMADAN.
    API ve Streamlit bu versiyonu kullanır (reranker alakasızları eler).
    """
    rrf_scores = {}

    for res in bm25_results:
        doc_id = str(res["id"])
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (bm25_weight / (k + res["rank"]))

    for res in vector_results:
        doc_id = str(res["id"])
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (vector_weight / (k + res["rank"]))

    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def main():
    print("=" * 60)
    print("🚀 Hibrit Arama — BM25 + Qdrant + RRF")
    print("=" * 60)

    articles, doc_id_map, bm25, qdrant_client, model = load_data_and_models()
    print("\n✅ Sistem hazır. Çıkmak için 'q' yazın.\n")

    while True:
        print("-" * 65)
        query = input("🔍 Hibrit Arama Sorgunuz: ").strip()

        if query.lower() in ['q', 'exit', 'cikis']:
            print("👋 Çıkılıyor...")
            break

        if not query:
            continue

        bm25_res = bm25_search(query, bm25, articles, top_k=50)
        vec_res = vector_search(query, qdrant_client, model, top_k=50)

        hybrid_res = reciprocal_rank_fusion(bm25_res, vec_res, k=60)[:5]

        print(f"\n🏆 --- HİBRİT ARAMA SONUÇLARI ---")

        if not hybrid_res:
            print("⚠️  Sonuç bulunamadı.")
            continue

        for i, (doc_id, rrf_score) in enumerate(hybrid_res):
            doc = doc_id_map.get(doc_id)
            if doc:
                print(f"\n[{i + 1}] 📌 {doc['title']}")
                print(f"    ⭐ RRF Skor  : {rrf_score:.5f}")
                print(f"    🏷️  Disiplin  : {doc['discipline']}")
                print(f"    🌐 Dil       : {doc['detected_lang'].upper()}")
                print(f"    📄 Özet      : {doc['content'][:200]}...")


if __name__ == "__main__":
    main()