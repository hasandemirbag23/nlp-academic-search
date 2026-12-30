import sqlite3
import time
import os

import pandas as pd
import numpy as np
from collections import Counter

from gensim.models import Word2Vec, FastText
from gensim.models.phrases import Phrases, Phraser
from sentence_transformers import SentenceTransformer, util

DB_PATH = "processed_academic_data.sqlite3"
EMBEDDING_DIM = 100  

MULTILINGUAL_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
BERTURK_MODEL = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"


def train_custom_embeddings(sentences_tokens, sentences_phrased):
    """
    Standart ve N-gram birleştirilmiş kelimelerle W2V & FT eğitimi.
    Şartname: "n-gram frekans tablosunun embedding kalitesini nasıl etkilediğini analiz edin"
    """
    print("\n" + "=" * 70)
    print("📌 1. SIFIRDAN WORD2VEC VE FASTTEXT EĞİTİMİ")
    print("=" * 70)

    print("⏳ [1/4] Standart Word2Vec eğitiliyor...")
    w2v_std = Word2Vec(
        sentences=sentences_tokens, vector_size=EMBEDDING_DIM,
        window=5, min_count=3, sg=1, workers=4, epochs=10
    )

    print("⏳ [2/4] Standart FastText eğitiliyor...")
    ft_std = FastText(
        sentences=sentences_tokens, vector_size=EMBEDDING_DIM,
        window=5, min_count=3, sg=1, workers=4, epochs=10
    )

    print("⏳ [3/4] N-Gram Duyarlı Word2Vec eğitiliyor...")
    w2v_ngram = Word2Vec(
        sentences=sentences_phrased, vector_size=EMBEDDING_DIM,
        window=5, min_count=3, sg=1, workers=4, epochs=10
    )

    print("⏳ [4/4] N-Gram Duyarlı FastText eğitiliyor...")
    ft_ngram = FastText(
        sentences=sentences_phrased, vector_size=EMBEDDING_DIM,
        window=5, min_count=3, sg=1, workers=4, epochs=10
    )

    print("✅ Tüm custom embedding modelleri eğitildi.")
    return w2v_std, ft_std, w2v_ngram, ft_ngram



def intrinsic_evaluation(w2v_std, ft_std, w2v_ngram, ft_ngram):
    """Kelime benzerliği, n-gram etkisi ve OOV testi."""
    print("\n" + "=" * 70)
    print("📌 2. INTRINSIC DEĞERLENDİRME: BENZERLİK & OOV TESTİ")
    print("=" * 70)

    test_words = ["zeka", "öğrenme", "veri", "analiz", "sistem"]

    print("\n🔹 Kelime Benzerliği Karşılaştırması (Word2Vec vs FastText):")
    for word in test_words:
        if word not in w2v_std.wv:
            continue
        w2v_sims = w2v_std.wv.most_similar(word, topn=3)
        ft_sims = ft_std.wv.most_similar(word, topn=3)
        print(f"\n  '{word}':")
        print(f"    W2V → {[(w, round(s, 3)) for w, s in w2v_sims]}")
        print(f"    FT  → {[(w, round(s, 3)) for w, s in ft_sims]}")

    print("\n🔹 N-Gram Birleştirmenin Embedding Kalitesine Etkisi:")
    phrased_targets = ["yapay_zeka", "makine_öğrenme", "derin_öğrenme", "veri_madenciliği"]

    for target in phrased_targets:
        if target in w2v_ngram.wv:
            sims = w2v_ngram.wv.most_similar(target, topn=3)
            print(f"  '{target}' (birleşik kavram) → {[(w, round(s, 3)) for w, s in sims]}")
        else:
            print(f"  '{target}' — min_count eşiği karşılanamadı (korpusta nadir).")

    oov_words = ["derinöğrenmesel", "transformatör", "kuantumsal"]
    print("\n🔹 OOV (Sözlük Dışı Kelime) Testi:")

    for oov in oov_words:
        w2v_ok = oov in w2v_std.wv
        try:
            ft_std.wv[oov]
            ft_ok = True
        except Exception:
            ft_ok = False

        print(f"  '{oov}': W2V={'✅' if w2v_ok else '❌'} | FT={'✅ (subword)' if ft_ok else '❌'}")

    if not all(w in w2v_std.wv for w in oov_words):
        print("\n  💡 FastText karakter n-gram'ları sayesinde OOV kelimeleri temsil edebilir,")
        print("     Word2Vec ise sözlüğünde olmayan kelimeleri hiç işleyemez.")


def compare_berturk_vs_multilingual(df):
    """
    Şartname gereği: BERTurk ve Multilingual SBERT karşılaştırması.

    BERTurk (monolingual TR) → sadece Türkçe makalelerde test edilir.
    Multilingual SBERT → hem TR hem EN makalelerde test edilir.

    Karşılaştırma:
      - Aynı Türkçe sorgular için iki modelin döndürdüğü sonuçlar
      - Cosine similarity skorları
      - Cross-lingual arama yeteneği (multilingual avantajı)
    """
    print("\n" + "=" * 70)
    print("📌 3. BERTURK VS MULTILINGUAL SBERT KARŞILAŞTIRMASI")
    print("=" * 70)

    print(f"\n🤖 Model 1: BERTurk (TR-only) → {BERTURK_MODEL}")
    berturk = SentenceTransformer(BERTURK_MODEL)

    print(f"🤖 Model 2: Multilingual SBERT → {MULTILINGUAL_MODEL}")
    multi_sbert = SentenceTransformer(MULTILINGUAL_MODEL)

    tr_df = df[df['detected_lang'] == 'tr'].head(500).copy()
    en_df = df[df['detected_lang'] == 'en'].head(500).copy()

    tr_texts = tr_df['ozet'].fillna('').tolist()
    en_texts = en_df['ozet'].fillna('').tolist()

    tr_queries = [
        "yapay zeka ve derin öğrenme ile hastalık tespiti",
        "doğal dil işleme ve metin sınıflandırma",
        "makine öğrenmesi tarım uygulamaları",
    ]

    en_queries = [
        "machine learning in agriculture",
        "deep learning medical image classification",
    ]

    print("\n⏳ Türkçe özetler vektörleştiriliyor (iki model)...")
    tr_vecs_berturk = berturk.encode(tr_texts, convert_to_tensor=True, show_progress_bar=False)
    tr_vecs_multi = multi_sbert.encode(tr_texts, convert_to_tensor=True, show_progress_bar=False)

    print("\n" + "-" * 70)
    print("🔹 TÜRKÇE SORGULAR — BERTurk vs Multilingual (TR makalelerde)")
    print("-" * 70)

    for query in tr_queries:
        q_berturk = berturk.encode(query, convert_to_tensor=True)
        q_multi = multi_sbert.encode(query, convert_to_tensor=True)

        sims_berturk = util.cos_sim(q_berturk, tr_vecs_berturk)[0].cpu().numpy()
        sims_multi = util.cos_sim(q_multi, tr_vecs_multi)[0].cpu().numpy()

        top_bt = np.argsort(sims_berturk)[::-1][:3]
        top_ml = np.argsort(sims_multi)[::-1][:3]

        print(f"\n  Sorgu: '{query}'")
        print(f"  {'BERTurk Top-3':<45} | {'Multilingual Top-3':<45}")
        for rank in range(3):
            bt_title = str(tr_df.iloc[top_bt[rank]]['baslik'])[:40]
            bt_score = sims_berturk[top_bt[rank]]
            ml_title = str(tr_df.iloc[top_ml[rank]]['baslik'])[:40]
            ml_score = sims_multi[top_ml[rank]]
            print(f"  {bt_score:.3f} {bt_title:<40} | {ml_score:.3f} {ml_title:<40}")

    if en_texts:
        print("\n" + "-" * 70)
        print("🔹 CROSS-LINGUAL TEST — Türkçe sorgu → İngilizce makaleler")
        print("   (BERTurk bunu YAPAMAZ, Multilingual SBERT'in avantajı)")
        print("-" * 70)

        en_vecs_multi = multi_sbert.encode(en_texts, convert_to_tensor=True, show_progress_bar=False)

        cross_query = "yapay zeka ile hastalık teşhisi"
        q_multi = multi_sbert.encode(cross_query, convert_to_tensor=True)

        sims_cross = util.cos_sim(q_multi, en_vecs_multi)[0].cpu().numpy()
        top_cross = np.argsort(sims_cross)[::-1][:3]

        print(f"\n  Sorgu (TR): '{cross_query}'")
        print(f"  Bulunan EN makaleler:")
        for rank in range(min(3, len(top_cross))):
            idx = top_cross[rank]
            title = str(en_df.iloc[idx]['baslik'])[:60]
            score = sims_cross[idx]
            print(f"    [{rank+1}] {score:.3f} — {title}")

        print("\n  💡 BERTurk monolingual olduğu için Türkçe sorguyla İngilizce makale bulamaz.")
        print("     Multilingual SBERT iki dili aynı vektör uzayına yansıttığı için cross-lingual")
        print("     arama yapabilir. Bu yüzden arama pipeline'ında multilingual model tercih edildi.")

    print("\n" + "-" * 70)
    print("🔹 ÖZET: Türkçe Sorgularda Ortalama Top-1 Cosine Similarity")
    print("-" * 70)

    bt_avg, ml_avg = [], []
    for query in tr_queries:
        q_bt = berturk.encode(query, convert_to_tensor=True)
        q_ml = multi_sbert.encode(query, convert_to_tensor=True)

        bt_avg.append(float(util.cos_sim(q_bt, tr_vecs_berturk)[0].max()))
        ml_avg.append(float(util.cos_sim(q_ml, tr_vecs_multi)[0].max()))

    print(f"  BERTurk (TR-only)     : {np.mean(bt_avg):.4f}")
    print(f"  Multilingual SBERT    : {np.mean(ml_avg):.4f}")
    winner = "BERTurk" if np.mean(bt_avg) > np.mean(ml_avg) else "Multilingual SBERT"
    print(f"  Türkçe makalelerde kazanan: {winner}")
    print(f"\n  Ancak Multilingual SBERT cross-lingual arama + EN makale desteği sağlar.")
    print(f"  Production arama motoru için Multilingual tercih edilmiştir.")



def extrinsic_evaluation(df, w2v_std):
    """
    W2V mean-pooling vs Multilingual SBERT arama kalitesi karşılaştırması.
    """
    print("\n" + "=" * 70)
    print("📌 4. EXTRINSIC DEĞERLENDİRME: ARAMA KALİTESİ")
    print("=" * 70)

    multi_sbert = SentenceTransformer(MULTILINGUAL_MODEL)

    queries = [
        "yapay zeka ve derin öğrenme ile hastalık tespiti",
        "natural language processing in education",
        "tarımda makine öğrenmesi uygulamaları",
    ]

    docs = df['ozet'].fillna('').tolist()[:1000]
    titles = df['baslik'].fillna('').tolist()[:1000]

    print("⏳ SBERT ile dokümanlar vektörleştiriliyor...")
    doc_vecs_sbert = multi_sbert.encode(docs, convert_to_tensor=True, show_progress_bar=True)

    def get_w2v_doc_vector(text, model):
        words = [w for w in text.split() if w in model.wv]
        if not words:
            return np.zeros(model.vector_size)
        return np.mean(model.wv[words], axis=0)

    print("\n  Sorgu → W2V Top-2 vs SBERT Top-2:")
    print("-" * 70)

    for query in queries:
        # W2V
        q_w2v = get_w2v_doc_vector(query, w2v_std)
        w2v_scores = []
        for doc in docs:
            d_vec = get_w2v_doc_vector(doc, w2v_std)
            norm = np.linalg.norm(q_w2v) * np.linalg.norm(d_vec) + 1e-9
            w2v_scores.append(np.dot(q_w2v, d_vec) / norm)
        top_w2v = np.argsort(w2v_scores)[::-1][:2]

        # SBERT
        q_sbert = multi_sbert.encode(query, convert_to_tensor=True)
        sbert_sims = util.cos_sim(q_sbert, doc_vecs_sbert)[0].cpu().numpy()
        top_sbert = np.argsort(sbert_sims)[::-1][:2]

        print(f"\n  Sorgu: '{query}'")
        print(f"  W2V (mean-pooling):")
        for idx in top_w2v:
            print(f"    {w2v_scores[idx]:.4f} — {titles[idx][:60]}")
        print(f"  SBERT (multilingual):")
        for idx in top_sbert:
            print(f"    {sbert_sims[idx]:.4f} — {titles[idx][:60]}")


def main():
    start_time = time.time()
    print("🚀 [Aşama 3] Embedding Üretimi ve Karşılaştırmalı Analiz\n")

    if not os.path.exists(DB_PATH):
        raise FileNotFoundError(f"❌ '{DB_PATH}' bulunamadı!")

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT id, baslik, ozet, lemmatized_text, detected_lang FROM processed_articles",
        conn
    )
    conn.close()
    print(f"✅ {len(df)} makale yüklendi.")

    print("\n⏳ N-Gram kalıpları oluşturuluyor...")
    raw_sentences = [str(text).split() for text in df['lemmatized_text'].dropna()]

    phrases = Phrases(raw_sentences, min_count=2, threshold=5)
    bigram_phraser = Phraser(phrases)
    phrased_sentences = [bigram_phraser[sent] for sent in raw_sentences]

    w2v_std, ft_std, w2v_ngram, ft_ngram = train_custom_embeddings(
        raw_sentences, phrased_sentences
    )

    intrinsic_evaluation(w2v_std, ft_std, w2v_ngram, ft_ngram)

    compare_berturk_vs_multilingual(df)

    extrinsic_evaluation(df, w2v_std)

    elapsed = time.time() - start_time
    print(f"\n🎉 AŞAMA 3 TAMAMLANDI! Süre: {elapsed:.2f}s")


if __name__ == "__main__":
    main()