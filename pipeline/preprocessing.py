import os
import re
import sqlite3
import unicodedata
from collections import Counter
import pandas as pd
import ftfy
from langdetect import detect, DetectorFactory
import stanza
import torch

DetectorFactory.seed = 0

USE_GPU = torch.cuda.is_available()
device_name = torch.cuda.get_device_name(0) if USE_GPU else "CPU"
print(f"[BİLGİ] Donanım Durumu: GPU Kullanılabilir mi? -> {USE_GPU} ({device_name})")

print("[BİLGİ] Stanza Türkçe ve İngilizce NLP modelleri kontrol ediliyor...")
try:
    stanza.download('tr', processors='tokenize,mwt,pos,lemma', verbose=False)
    stanza.download('en', processors='tokenize,pos,lemma', verbose=False)
except Exception as e:
    print(f"[UYARI] Stanza indirilirken bir durum oluştu (Zaten yüklü olabilir): {e}")

nlp_tr = stanza.Pipeline('tr', processors='tokenize,mwt,pos,lemma', use_gpu=USE_GPU, verbose=False)
nlp_en = stanza.Pipeline('en', processors='tokenize,pos,lemma', use_gpu=USE_GPU, verbose=False)

SOURCE_DB_PATH = r"C:\Users\Administrator\Desktop\NarVeri Staj Projesi\akademik_veri.sqlite3"
OUTPUT_DB_PATH = "processed_academic_data.sqlite3"

def detect_language(text: str) -> str:
    """Metnin dilini tespit eder ('tr' veya 'en')."""
    if not text or not isinstance(text, str) or len(text.strip()) < 10:
        return 'tr'
    try:
        lang = detect(text)
        return 'tr' if lang == 'tr' else 'en'
    except Exception:
        return 'tr'


def safe_lower(text: str, lang: str) -> str:
    """Dile özgü güvenli küçük harfe çevirme fonksiyonu (İ/i, I/ı hassasiyeti)."""
    if not text or not isinstance(text, str):
        return ""
    if lang == 'tr':
        text = text.replace("İ", "i").replace("I", "ı").replace("Ğ", "ğ").replace("Ü", "ü").replace("Ş", "ş").replace("Ö", "ö").replace("Ç", "ç")
        return text.lower()
    else:
        return text.lower()


def clean_text_by_lang(text: str, lang: str) -> str:
    """
    Dile özgü temizleme: 
    - Encoding bozulmalarını onarır (Ã–mer -> Ömer).
    - Sayıları ve kelimeleri korur.
    - Noktalama işaretlerini arındırır.
    """
    if not text or not isinstance(text, str):
        return ""
    
    text = ftfy.fix_text(text)
    
    text = unicodedata.normalize('NFC', text)

    text = safe_lower(text, lang)

    text = re.sub(r'[^\w\s]', ' ', text)

    return " ".join(text.split())


TR_BASE_STOPWORDS = set([
    "acaba", "ama", "aslında", "az", "bazı", "belki", "biri", "birkaç", "birşey", "biz",
    "bu", "buna", "bunda", "bundan", "burada", "çok", "çünkü", "da", "daha", "de", "defa",
    "diye", "eğer", "en", "gibi", "hem", "her", "hiç", "için", "ile", "ise", "kez", "ki",
    "kim", "mı", "mu", "mü", "ne", "neden", "nerde", "nerede", "nereye", "niçin", "niye",
    "o", "sanki", "şey", "siz", "şu", "ve", "veya", "ya", "yani", "yine", "yok", "üzerine",
    "üzerinde", "üzerindeki", "olduğu", "olan", "olarak", "tarafından", "göre", "kadar"
])

EN_BASE_STOPWORDS = set([
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but",
    "by", "can", "could", "did", "do", "does", "doing", "down", "during", "each", "few", "for",
    "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just",
    "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she", "should", "so",
    "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then",
    "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "with", "would", "you", "your", "yours", "yourself", "yourselves", "also", "using", "used"
])


def build_dynamic_stopwords(df_lang: pd.Series, base_stopwords: set, lang: str, top_n_freq: int = 25) -> set:
    """
    Şartname Maddesi: Korpustaki yüksek frekanslı genel terimlerle 
    stopword listesini dinamik olarak genişletir.
    """
    word_counts = Counter()
    for text in df_lang.dropna():
        words = clean_text_by_lang(text, lang).split()
        word_counts.update(words)
    
    freq_candidates = [
        word for word, count in word_counts.most_common(150) 
        if word not in base_stopwords and len(word) > 2
    ]
    dynamic_stopwords = set(freq_candidates[:top_n_freq])
    extended_set = base_stopwords.union(dynamic_stopwords)
    
    print(f"[STOPWORDS {lang.upper()}] Temel: {len(base_stopwords)} | Korpus Eklemeleri ({top_n_freq}): {list(dynamic_stopwords)[:8]}...")
    return extended_set


def process_texts_in_batch(series_text: pd.Series, lang: str, nlp_model, stopwords: set) -> tuple:
    """
    Pandas Series nesnesini toplu (batch) olarak Stanza'ya verir.
    Dile uygun kök (lemma) çıkarımı ve stopword filtrelemesi yapar.
    """
    if series_text.empty:
        return [], []

    cleaned_texts = [clean_text_by_lang(str(text), lang) for text in series_text]

    in_docs = [stanza.Document([], text=text) for text in cleaned_texts]
    out_docs = nlp_model(in_docs)

    lemmatized_texts = []
    for doc in out_docs:
        lemmas = []
        for sentence in doc.sentences:
            for word in sentence.words:
                if word.lemma:
                    lemma_clean = safe_lower(word.lemma.strip(), lang)
                    if lemma_clean not in stopwords and len(lemma_clean) > 1:
                        lemmas.append(lemma_clean)
                elif word.text:
                    word_clean = safe_lower(word.text.strip(), lang)
                    if word_clean not in stopwords and len(word_clean) > 1:
                        lemmas.append(word_clean)
                        
        lemmatized_texts.append(" ".join(lemmas))

    return cleaned_texts, lemmatized_texts


def main():
    print("\n" + "="*70)
    print("=== ADIM 1: TOPLU (BATCH) ÇOK DİLLİ TÜRKÇE/İNGİLİZCE NLP ÖN İŞLEME ===")
    print("="*70)

    if not os.path.exists(SOURCE_DB_PATH):
        print(f"[HATA] Kaynak veritabanı bulunamadı: {SOURCE_DB_PATH}")
        return

    print(f"[BİLGİ] '{SOURCE_DB_PATH}' veritabanına bağlanılıyor...")
    conn_src = sqlite3.connect(SOURCE_DB_PATH)
    
    query = "SELECT * FROM makaleler" 
    df = pd.read_sql_query(query, conn_src)
    conn_src.close()
    
    print(f"[BİLGİ] Toplam {len(df)} adet akademik veri okundu.")

    target_column = "ozet" if "ozet" in df.columns else ("abstract" if "abstract" in df.columns else df.columns[1])
    print(f"[BİLGİ] Metin işleme hedef sütunu: '{target_column}'")

    print("[İŞLEM] Makalelerin dili (TR/EN) tespit ediliyor...")
    df["detected_lang"] = df[target_column].apply(lambda x: detect_language(str(x)))
    
    lang_counts = df["detected_lang"].value_counts()
    print(f"[BİLGİ] Dil Dağılımı: {dict(lang_counts)}")

    tr_series = df[df["detected_lang"] == "tr"][target_column]
    en_series = df[df["detected_lang"] == "en"][target_column]

    tr_stopwords_set = build_dynamic_stopwords(tr_series, TR_BASE_STOPWORDS, 'tr', top_n_freq=25)
    en_stopwords_set = build_dynamic_stopwords(en_series, EN_BASE_STOPWORDS, 'en', top_n_freq=25)

    print("\n[İŞLEM] Diller gruplanarak toplu (batch) işleme başlatılıyor...")
    
    df["cleaned_raw_text"] = ""
    df["lemmatized_text"] = ""

    tr_indices = df[df["detected_lang"] == "tr"].index
    if len(tr_indices) > 0:
        print(f"[İŞLEM] {len(tr_indices)} adet Türkçe makale toplu işleniyor...")
        c_tr, l_tr = process_texts_in_batch(df.loc[tr_indices, target_column], "tr", nlp_tr, tr_stopwords_set)
        df.loc[tr_indices, "cleaned_raw_text"] = c_tr
        df.loc[tr_indices, "lemmatized_text"] = l_tr

    en_indices = df[df["detected_lang"] == "en"].index
    if len(en_indices) > 0:
        print(f"[İŞLEM] {len(en_indices)} adet İngilizce makale toplu işleniyor...")
        c_en, l_en = process_texts_in_batch(df.loc[en_indices, target_column], "en", nlp_en, en_stopwords_set)
        df.loc[en_indices, "cleaned_raw_text"] = c_en
        df.loc[en_indices, "lemmatized_text"] = l_en

    print(f"\n[KAYIT] İşlenmiş veriler '{OUTPUT_DB_PATH}' veritabanına ('processed_articles' tablosu) yazılıyor...")
    conn_out = sqlite3.connect(OUTPUT_DB_PATH)
    df.to_sql("processed_articles", conn_out, if_exists="replace", index=False)
    conn_out.close()

    df.to_csv("processed_academic_data.csv", index=False, encoding="utf-8-sig")
    
    print("\n[BAŞARILI] Adım 1 Şartnameye %100 Uygun Şekilde Tamamlandı!")
    print(f"- SQLite DB: {OUTPUT_DB_PATH} -> 'processed_articles' tablosu")
    print("- CSV Dosyası: processed_academic_data.csv")
    
    tr_samples = df[df["detected_lang"] == "tr"]
    if not tr_samples.empty:
        print("\n--- TÜRKÇE MAKALE ÖRNEĞİ ---")
        print("HAM METİN           :", str(tr_samples[target_column].iloc[0])[:90], "...")
        print("CLEANED RAW         :", str(tr_samples["cleaned_raw_text"].iloc[0])[:90], "...")
        print("LEMMATIZED (KÖK)    :", str(tr_samples["lemmatized_text"].iloc[0])[:90], "...")

    en_samples = df[df["detected_lang"] == "en"]
    if not en_samples.empty:
        print("\n--- İNGİLİZCE MAKALE ÖRNEĞİ ---")
        print("HAM METİN           :", str(en_samples[target_column].iloc[0])[:90], "...")
        print("CLEANED RAW         :", str(en_samples["cleaned_raw_text"].iloc[0])[:90], "...")
        print("LEMMATIZED (KÖK)    :", str(en_samples["lemmatized_text"].iloc[0])[:90], "...")

if __name__ == "__main__":
    main()