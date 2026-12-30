import os
import warnings

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, Range

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
warnings.filterwarnings("ignore")

QDRANT_HOST = os.environ.get("QDRANT_HOST", "127.0.0.1")
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", 6333))
QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "academic_articles"
SBERT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


_qdrant_instance: QdrantClient = None


def get_qdrant_client() -> QdrantClient:
    """
    Singleton Qdrant client.
    QDRANT_HOST env var varsa → server mode (Docker).
    Yoksa → local file mode.
    """
    global _qdrant_instance
    if _qdrant_instance is not None:
        return _qdrant_instance

    if QDRANT_HOST:
        _qdrant_instance = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    else:
        if not os.path.exists(QDRANT_PATH):
            raise FileNotFoundError(f"❌ '{QDRANT_PATH}' dizini bulunamadı! Önce vector_indexing.py çalıştırın.")
        try:
            _qdrant_instance = QdrantClient(path=QDRANT_PATH)
        except RuntimeError:
            lock_file = os.path.join(QDRANT_PATH, ".lock")
            if os.path.exists(lock_file):
                try:
                    os.remove(lock_file)
                except OSError:
                    pass
            _qdrant_instance = QdrantClient(path=QDRANT_PATH)

    return _qdrant_instance


def close_qdrant_client():
    """Client'ı düzgün kapat (opsiyonel cleanup)."""
    global _qdrant_instance
    if _qdrant_instance is not None:
        try:
            _qdrant_instance.close()
        except Exception:
            pass
        _qdrant_instance = None


def build_filter(lang: str = None, discipline: str = None,
                 min_year: int = None, max_year: int = None) -> Filter:
    """
    Qdrant payload filter oluşturur.
    Şartname gereği: yıl, disiplin, dil ile hibrit arama desteklenir.
    """
    conditions = []

    if lang and lang.strip():
        conditions.append(
            FieldCondition(key="detected_lang", match=MatchValue(value=lang.strip().lower()))
        )

    if discipline and discipline.strip():
        conditions.append(
            FieldCondition(key="discipline", match=MatchValue(value=discipline.strip()))
        )

    if min_year is not None or max_year is not None:
        range_params = {}
        if min_year is not None:
            range_params["gte"] = min_year
        if max_year is not None:
            range_params["lte"] = max_year
        conditions.append(
            FieldCondition(key="yayin_yili", range=Range(**range_params))
        )

    if conditions:
        return Filter(must=conditions)
    return None


def vector_search(query: str, collection_or_client, model, top_k: int = 5,
                  query_filter: Filter = None) -> list:

    query_vector = model.encode(query).tolist()

    client = collection_or_client
    if not isinstance(client, QdrantClient):
        client = get_qdrant_client()

    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True
    )

    search_results = []
    for rank, hit in enumerate(response.points, 1):
        payload = hit.payload or {}
        raw_doc_id = payload.get("doc_id", str(hit.id))
        try:
            doc_id_str = str(int(float(raw_doc_id)))
        except (ValueError, TypeError):
            doc_id_str = str(raw_doc_id)

        search_results.append({
            "id": doc_id_str,
            "rank": rank,
            "score": hit.score,
            "distance": 1.0 - hit.score,
            "document": payload.get("document_text", ""),
            "metadata": {
                "baslik": payload.get("baslik", ""),
                "yazarlar": payload.get("yazarlar", ""),
                "yayin_yili": payload.get("yayin_yili", 0),
                "dergi_adi": payload.get("dergi_adi", ""),
                "discipline": payload.get("discipline", ""),
                "detected_lang": payload.get("detected_lang", "tr"),
                "ozet": payload.get("ozet", ""),
            }
        })

    return search_results


def search_and_display(query: str, client: QdrantClient, model, top_k: int = 5,
                       query_filter: Filter = None):
    """CLI çıktısı ile arama sonuçlarını gösterir."""
    print(f"\n🔎 Sorgu: '{query}'")

    results = vector_search(query, client, model, top_k=top_k, query_filter=query_filter)

    print("-" * 70)
    print(f"🏆 EN ALAKALI TOP-{top_k} SONUÇ (Cosine Similarity — Qdrant)")
    print("-" * 70)

    if not results:
        print("❌ Sonuç bulunamadı.")
        return

    for item in results:
        meta = item["metadata"]
        title = meta.get("baslik") or "Başlık Belirtilmemiş"
        lang = str(meta.get("detected_lang", "tr")).upper()
        discipline = meta.get("discipline") or "Belirtilmemiş"
        year = meta.get("yayin_yili", 0)

        print(f"\n[{item['rank']}] Skor: {item['score']:.4f} | Dil: {lang} | Yıl: {year}")
        print(f"    📌 Başlık  : {title}")
        print(f"    🏷️  Disiplin: {discipline}")
        print(f"    📝 Metin   : {item['document'][:180]}...")

    print()


def main():
    print("=" * 60)
    print("🚀 Anlamsal Arama (Semantic Search) — Qdrant")
    print("=" * 60)

    client = get_qdrant_client()

    print(f"🤖 SBERT Modeli Yükleniyor: {SBERT_MODEL_NAME}")
    model = SentenceTransformer(SBERT_MODEL_NAME)

    count = client.get_collection(COLLECTION_NAME).points_count
    print(f"✅ Qdrant'ta {count} vektör bulundu. Çıkmak için 'q' yazın.\n")

    while True:
        query = input("🔍 Arama Sorgunuz: ").strip()

        if query.lower() in ['q', 'exit', 'cikis']:
            print("👋 Çıkılıyor...")
            break

        if not query:
            print("⚠️  Boş sorgu, tekrar deneyin.")
            continue

        lang_in = input("   Dil filtresi (tr/en, boş=hepsi): ").strip() or None
        qf = build_filter(lang=lang_in) if lang_in else None

        search_and_display(query, client, model, top_k=5, query_filter=qf)


if __name__ == "__main__":
    main()