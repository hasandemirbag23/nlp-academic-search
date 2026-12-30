import sqlite3
import re
import math
from collections import Counter
from typing import List, Tuple, Dict

import pandas as pd
import numpy as np
import nltk
from nltk.collocations import BigramCollocationFinder, BigramAssocMeasures
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

DB_PATH = "processed_academic_data.sqlite3"

def count_turkish_syllables(word: str) -> int:
    """Türkçe ünlü sayısına göre hece hesabı."""
    vowels = "aeıioöuüAEIİOÖUÜ"
    return max(1, sum(1 for c in word if c in vowels))


def count_english_syllables(word: str) -> int:
    """İngilizce hece sayısı tahmini."""
    word = word.lower()
    if len(word) <= 3:
        return 1
    word = re.sub(r'(?:[^laeiouy]es|ed|[^laeiouy]e)$', '', word)
    word = re.sub(r'^y', '', word)
    return max(1, len(re.findall(r'[aeiouy]{1,2}', word)))


def calculate_readability_and_metrics(text: str, lang: str) -> Dict[str, float]:
    """
    Dile göre okunabilirlik skoru ve temel istatistikler.

    Türkçe  → Ateşman Formülü : 198.825 - 40.175 × (hece/kelime) - 2.610 × (kelime/cümle)
    İngilizce → Flesch Reading Ease: 206.835 - 1.015 × ASL - 84.6 × ASW
    """
    empty = {"readability_score": 0.0, "ttr": 0.0,
             "avg_words_per_sentence": 0.0, "avg_word_length": 0.0}

    if not text or not isinstance(text, str) or len(text.strip()) == 0:
        return empty

    sentences = [s.strip() for s in re.split(r'[.!?]+', text) if len(s.strip()) > 0]
    num_sentences = max(1, len(sentences))

    words = re.findall(r'\b\w+\b', text)
    num_words = len(words)
    if num_words == 0:
        return empty

    avg_words_per_sentence = num_words / num_sentences
    avg_word_length = sum(len(w) for w in words) / num_words
    ttr = len(set(w.lower() for w in words)) / num_words

    if lang == 'tr':
        total_syllables = sum(count_turkish_syllables(w) for w in words)
        avg_syllables_per_word = total_syllables / num_words
        readability_score = 198.825 - (40.175 * avg_syllables_per_word) - (2.610 * avg_words_per_sentence)
    else:
        total_syllables = sum(count_english_syllables(w) for w in words)
        avg_syllables_per_word = total_syllables / num_words
        readability_score = 206.835 - (1.015 * avg_words_per_sentence) - (84.6 * avg_syllables_per_word)

    return {
        "readability_score": round(readability_score, 2),
        "ttr": round(ttr, 4),
        "avg_words_per_sentence": round(avg_words_per_sentence, 2),
        "avg_word_length": round(avg_word_length, 2)
    }


def compare_raw_vs_lemma_ngrams(df: pd.DataFrame, top_k: int = 5):
    """Ham metin vs lemmatize metin üzerinde kelime n-gram frekans karşılaştırması."""
    print("\n" + "=" * 70)
    print("📌 N-GRAM KARŞILAŞTIRMASI: HAM VS. LEMMATIZE (2, 3, 4-GRAM)")
    print("=" * 70)

    raw_texts = df['cleaned_raw_text'].fillna('')
    lem_texts = df['lemmatized_text'].fillna('')

    for n in [2, 3, 4]:
        vec_raw = CountVectorizer(ngram_range=(n, n), max_features=top_k).fit(raw_texts)
        raw_bow = vec_raw.transform(raw_texts).sum(axis=0)
        raw_freqs = sorted(
            [(w, int(raw_bow[0, idx])) for w, idx in vec_raw.vocabulary_.items()],
            key=lambda x: x[1], reverse=True
        )

        vec_lem = CountVectorizer(ngram_range=(n, n), max_features=top_k).fit(lem_texts)
        lem_bow = vec_lem.transform(lem_texts).sum(axis=0)
        lem_freqs = sorted(
            [(w, int(lem_bow[0, idx])) for w, idx in vec_lem.vocabulary_.items()],
            key=lambda x: x[1], reverse=True
        )

        print(f"\n--- {n}-Gram ---")
        print(f" {'HAM METİN':<38} | {'LEMMATIZE METİN':<38}")
        for i in range(min(top_k, len(raw_freqs), len(lem_freqs))):
            r_w, r_f = raw_freqs[i]
            l_w, l_f = lem_freqs[i]
            print(f" • {r_w:<30} ({r_f:>4}) | • {l_w:<30} ({l_f:>4})")


def analyze_tfidf(df: pd.DataFrame, top_k: int = 15):
    """
    Şartname gereği: TF-IDF ile yüksek ağırlıklı terimleri çıkarır.
    Dillere göre ayrı analiz yapar.
    """
    print("\n" + "=" * 70)
    print("📌 TF-IDF ANALİZİ (EN YÜKSEK AĞIRLIKLI TERİMLER)")
    print("=" * 70)

    for lang, label in [('tr', 'TÜRKÇE'), ('en', 'İNGİLİZCE')]:
        texts = df[df['detected_lang'] == lang]['lemmatized_text'].dropna()
        if texts.empty:
            continue

        vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()

        mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
        top_indices = mean_scores.argsort()[::-1][:top_k]

        print(f"\n🔹 {label} - En Yüksek Ortalama TF-IDF Skorlu Terimler:")
        for idx in top_indices:
            print(f"   • {feature_names[idx]:<30} TF-IDF: {mean_scores[idx]:.4f}")


def analyze_character_ngrams(df: pd.DataFrame, char_n: int = 3, top_k: int = 10):
    """Karakter düzeyinde n-gram çıkarımı."""
    print("\n" + "=" * 70)
    print("📌 KARAKTER N-GRAM ÇIKARIMI VE OOV ANALİZİ")
    print("=" * 70)

    sample_texts = df['cleaned_raw_text'].dropna().head(200)
    char_counter = Counter()

    for text in sample_texts:
        clean = text.replace(" ", "_")
        for i in range(len(clean) - char_n + 1):
            char_counter[clean[i:i + char_n]] += 1

    print(f"\n🔹 En Sık Karakter {char_n}-Gram'ları (İlk 200 Metin):")
    for ngram, freq in char_counter.most_common(top_k):
        print(f"   • '{ngram}': {freq}")

    all_words = " ".join(df['lemmatized_text'].dropna()).split()
    word_counts = Counter(all_words)
    oov_count = sum(1 for w, c in word_counts.items() if c == 1 and len(w) > 3)

    print(f"\n🔹 OOV İstatistikleri:")
    print(f"   • Toplam benzersiz kelime: {len(word_counts)}")
    print(f"   • Hapax legomena (frekans=1, len>3): {oov_count}")
    print(f"   • Oran: %{(oov_count / max(1, len(word_counts))) * 100:.1f}")
    print("\n💡 Karakter n-gram'ları bu OOV kelimeler için subword temsil sağlar,")
    print("   FastText ve BPE tabanlı modellerde yazım hatalarına tolerans kazandırır.")


def _log_likelihood(n_ii, n_ix, n_xi, n_xx) -> float:
    """G² (Log-Likelihood Ratio) hesabı — Dunning (1993)."""
    def _safe_log(x):
        return math.log(x) if x > 0 else 0

    total = n_ii + n_ix + n_xi + n_xx
    if total == 0:
        return 0.0

    e_ii = (n_ii + n_ix) * (n_ii + n_xi) / total
    e_ix = (n_ii + n_ix) * (n_ix + n_xx) / total
    e_xi = (n_xi + n_xx) * (n_ii + n_xi) / total
    e_xx = (n_xi + n_xx) * (n_ix + n_xx) / total

    g2 = 2 * (
        n_ii * _safe_log(n_ii / e_ii if e_ii > 0 else 1) +
        n_ix * _safe_log(n_ix / e_ix if e_ix > 0 else 1) +
        n_xi * _safe_log(n_xi / e_xi if e_xi > 0 else 1) +
        n_xx * _safe_log(n_xx / e_xx if e_xx > 0 else 1)
    )
    return g2


def calculate_collocations(df: pd.DataFrame, min_freq: int = 5, top_k: int = 15):
    """PMI ve Log-Likelihood ile collocation tespiti — TR ve EN ayrı."""
    print("\n" + "=" * 70)
    print("📌 COLLOCATION TESPİTİ: PMI + LOG-LIKELIHOOD")
    print("=" * 70)

    for lang, label in [('tr', 'TÜRKÇE'), ('en', 'İNGİLİZCE')]:
        texts = df[df['detected_lang'] == lang]['lemmatized_text'].dropna().tolist()
        if not texts:
            continue

        all_words = []
        all_bigrams = []
        for text in texts:
            words = text.split()
            all_words.extend(words)
            all_bigrams.extend(
                [f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1)]
            )

        total_words = len(all_words)
        total_bigrams = len(all_bigrams)
        word_counts = Counter(all_words)
        bigram_counts = Counter(all_bigrams)

        scored = []
        for bg, count in bigram_counts.items():
            if count < min_freq:
                continue
            parts = bg.split()
            if len(parts) != 2:
                continue

            w1, w2 = parts
            c_w1 = word_counts[w1]
            c_w2 = word_counts[w2]

            p_bg = count / total_bigrams
            p_w1 = c_w1 / total_words
            p_w2 = c_w2 / total_words
            pmi = math.log2(p_bg / (p_w1 * p_w2)) if (p_w1 * p_w2) > 0 else 0

            n_ii = count
            n_ix = c_w1 - count
            n_xi = c_w2 - count
            n_xx = total_bigrams - n_ii - n_ix - n_xi
            g2 = _log_likelihood(n_ii, n_ix, n_xi, n_xx)

            scored.append((bg, count, pmi, g2))

        by_pmi = sorted(scored, key=lambda x: x[2], reverse=True)[:top_k]
        by_g2 = sorted(scored, key=lambda x: x[3], reverse=True)[:top_k]

        print(f"\n--- {label} COLLOCATIONS ---")
        print(f"\n  [PMI Sıralaması]")
        print(f"  {'Bigram':<30} {'Frekans':>8} {'PMI':>8}")
        for bg, freq, pmi, _ in by_pmi:
            print(f"  {bg:<30} {freq:>8} {pmi:>8.3f}")

        print(f"\n  [Log-Likelihood (G²) Sıralaması]")
        print(f"  {'Bigram':<30} {'Frekans':>8} {'G²':>10}")
        for bg, freq, _, g2 in by_g2:
            print(f"  {bg:<30} {freq:>8} {g2:>10.2f}")


def analyze_linguistic_features(df: pd.DataFrame):
    """Ateşman/Flesch, TTR, cümle uzunluğu — disiplinler arası karşılaştırma."""
    print("\n" + "=" * 70)
    print("📌 DİL ÖZELLİKLERİ VE DİSİPLİNLERARASI KARŞILAŞTIRMA")
    print("=" * 70)

    for lang, label, formula_name in [('tr', 'TÜRKÇE', 'Ateşman'), ('en', 'İNGİLİZCE', 'Flesch')]:
        sub = df[df['detected_lang'] == lang]
        if sub.empty:
            continue

        metrics = []
        for _, row in sub.iterrows():
            text = str(row.get('ozet', ''))
            m = calculate_readability_and_metrics(text, lang)
            if m['readability_score'] != 0.0:
                m['discipline'] = str(row.get('konular', 'Belirtilmemiş')).split(',')[0].strip()
                metrics.append(m)

        if not metrics:
            continue

        m_df = pd.DataFrame(metrics)
        print(f"\n🔹 {label} Genel Metrikler ({len(m_df)} özet):")
        print(f"   • Ort. {formula_name} Skoru : {m_df['readability_score'].mean():.2f}")
        print(f"   • Ort. TTR                  : %{m_df['ttr'].mean() * 100:.2f}")
        print(f"   • Ort. Cümle Uzunluğu       : {m_df['avg_words_per_sentence'].mean():.2f} kelime")

        top_disc = m_df['discipline'].value_counts().head(5).index
        grouped = m_df[m_df['discipline'].isin(top_disc)].groupby('discipline').agg({
            'readability_score': 'mean', 'ttr': 'mean', 'avg_words_per_sentence': 'mean'
        }).reset_index()

        if not grouped.empty:
            print(f"\n   Disiplinler Arası (Top 5):")
            print(f"   {'Disiplin':<32} | {formula_name:>10} | {'TTR':>8} | {'Cümle Uz.':>10}")
            print("   " + "-" * 70)
            for _, r in grouped.iterrows():
                print(f"   {r['discipline']:<32} | {r['readability_score']:>10.2f} | "
                      f"%{r['ttr'] * 100:>6.2f} | {r['avg_words_per_sentence']:>10.2f}")


def main():
    print("\n" + "=" * 70)
    print("🚀 AŞAMA 2: DİL BİLİMSEL ANALİZLER VE METRİKLER")
    print("=" * 70)

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT id, ozet, detected_lang, cleaned_raw_text, lemmatized_text, konular "
        "FROM processed_articles", conn
    )
    print(f"📥 {len(df)} makale yüklendi.")

    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(processed_articles)")
    existing_cols = {col[1] for col in cursor.fetchall()}

    for col in ["readability_score", "ttr", "avg_words_per_sentence", "avg_word_length"]:
        if col not in existing_cols:
            cursor.execute(f"ALTER TABLE processed_articles ADD COLUMN {col} REAL;")
    conn.commit()

    print("\n📊 Okunabilirlik skorları hesaplanıyor (Ateşman/Flesch)...")
    for _, row in df.iterrows():
        m = calculate_readability_and_metrics(str(row["ozet"]), str(row["detected_lang"]))
        cursor.execute(
            "UPDATE processed_articles "
            "SET readability_score=?, ttr=?, avg_words_per_sentence=?, avg_word_length=? "
            "WHERE id=?",
            (m["readability_score"], m["ttr"], m["avg_words_per_sentence"], m["avg_word_length"], row["id"])
        )
    conn.commit()
    print("✅ Metrikler veritabanına yazıldı.")

    compare_raw_vs_lemma_ngrams(df, top_k=5)

    analyze_tfidf(df, top_k=15)

    analyze_character_ngrams(df, char_n=3, top_k=10)

    calculate_collocations(df, min_freq=5, top_k=15)

    analyze_linguistic_features(df)

    conn.close()
    print("\n✨ [Aşama 2 Tamamlandı] Tüm dilbilimsel analizler ve metrikler işlendi.")


if __name__ == "__main__":
    main()