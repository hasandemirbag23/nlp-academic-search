import sqlite3
import time
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    PayloadSchemaType
)

DB_FILE = "processed_academic_data.sqlite3"
QDRANT_HOST = os.environ.get("QDRANT_HOST", None)
QDRANT_PORT = int(os.environ.get("QDRANT_PORT", 6333))
QDRANT_PATH = "./qdrant_db"
COLLECTION_NAME = "academic_articles"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_DIM = 384
BATCH_SIZE = 128


def get_qdrant_client() -> QdrantClient:
    """QDRANT_HOST varsa server mode, yoksa local file mode."""
    if QDRANT_HOST:
        return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    else:
        lock_file = os.path.join(QDRANT_PATH, ".lock")
        if os.path.exists(lock_file):
            try:
                os.remove(lock_file)
            except OSError:
                pass
        return QdrantClient(path=QDRANT_PATH)


def index_to_qdrant(df: pd.DataFrame):
    """SBERT embedding üretip Qdrant'a batch indeksleme yapar."""
    total_records = len(df)

    print(f"🤖 Embedding Modeli Yükleniyor: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print(f"💾 Qdrant bağlantısı kuruluyor (Dizin: {QDRANT_PATH})...")
    client = get_qdrant_client()

    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in collections:
        client.delete_collection(COLLECTION_NAME)
        print(f"🗑️  Eski '{COLLECTION_NAME}' collection silindi.")

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_DIM,
            distance=Distance.COSINE
        )
    )

    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="detected_lang",
        field_schema=PayloadSchemaType.KEYWORD
    )
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="yayin_yili",
        field_schema=PayloadSchemaType.INTEGER
    )
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="discipline",
        field_schema=PayloadSchemaType.KEYWORD
    )

    print(f"✅ Collection '{COLLECTION_NAME}' oluşturuldu (dim={VECTOR_DIM}, cosine).")
    print(f"⏳ {total_records} makale vektörleştiriliyor ve indeksleniyor...\n")

    for i in range(0, total_records, BATCH_SIZE):
        batch = df.iloc[i: i + BATCH_SIZE]

        documents = []
        for _, row in batch.iterrows():
            baslik = str(row.get('baslik', '')).strip()
            lem_text = row.get('lemmatized_text')
            
            if lem_text and isinstance(lem_text, str) and lem_text.strip():
                documents.append(f"{baslik}. {lem_text.strip()}")
            elif baslik:
                documents.append(baslik)
            else:
                documents.append("")

        embeddings = model.encode(
            documents, show_progress_bar=False, normalize_embeddings=True
        )

        points = []
        for j, (_, row) in enumerate(batch.iterrows()):
            raw_id = row.get('id', i + j)
            try:
                point_id = int(float(raw_id))
            except (ValueError, TypeError):
                point_id = i + j
            doc_id_str = str(point_id)  

            try:
                yayin_yili = int(float(row.get('yayin_yili', 0)))
            except (ValueError, TypeError):
                yayin_yili = 0

            payload = {
                "doc_id": doc_id_str,
                "baslik": str(row.get('baslik', '')),
                "ozet": str(row.get('ozet', ''))[:500],
                "yazarlar": str(row.get('yazarlar', '')),
                "yayin_yili": yayin_yili,
                "dergi_adi": str(row.get('dergi_adi', '')),
                "discipline": str(row.get('konular', '')),
                "detected_lang": str(row.get('detected_lang', 'tr')),
                "document_text": documents[j][:1000],
            }

            points.append(PointStruct(
                id=point_id,
                vector=embeddings[j].tolist(),
                payload=payload
            ))

        client.upsert(collection_name=COLLECTION_NAME, points=points)

        done = min(i + BATCH_SIZE, total_records)
        print(f"   📊 İlerleme: {done}/{total_records} (%{(done / total_records) * 100:.1f})")

    final_count = client.get_collection(COLLECTION_NAME).points_count
    print(f"\n🎉 Qdrant indeksleme tamamlandı. Toplam {final_count} vektör yazıldı.")


def main():
    start_time = time.time()
    print("\n" + "=" * 70)
    print("🚀 QDRANT VEKTÖR İNDEKSLEME BAŞLATILIYOR")
    print("=" * 70)

    if not os.path.exists(DB_FILE):
        raise FileNotFoundError(f"❌ '{DB_FILE}' bulunamadı! Önce preprocessing pipeline'ı çalıştırın.")

    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM processed_articles", conn)
    conn.close()

    print(f"✅ {len(df)} makale yüklendi.")
    index_to_qdrant(df)

    elapsed = time.time() - start_time
    print(f"⏱️  Toplam süre: {elapsed:.2f} saniye")


if __name__ == "__main__":
    main()