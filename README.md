# NLP Academic Search — TRDizin Hibrit Akademik Arama Sistemi

> Staj / portföy dokümantasyonu. Bu README, projenin mimarisini, kullanılan teknolojileri, geliştirme sürecini, özellikleri, karşılaşılan sorunları ve ölçüm sonuçlarını tek yerde toplar.

**Proje türü:** Doğal Dil İşleme (NLP) + Bilgi Erişimi (Information Retrieval) + Full-stack istemciler (Web + Mobil)  
**Kaynak veri:** [TRDizin](https://search.trdizin.gov.tr/) (Türkiye akademik yayın dizini)  
**Durum (2026-09):** ~**69.896** işlenmiş makale (SQLite) · ~**69.858** vektör (Qdrant) · canlı API + Vite web + Expo mobil

---

## 1. Proje özeti

Bu proje, TRDizin’den toplanan akademik makaleler üzerinde **hibrit arama** yapan bir sistemdir. Kullanıcı doğal dilde (Türkçe veya İngilizce) sorgu yazar; sistem:

1. **BM25** ile sözlüksel (kelime/terim) eşleşme yapar,
2. **Çok dilli Sentence-BERT (MiniLM)** ile semantik (anlamsal) benzerlik arar,
3. **Reciprocal Rank Fusion (RRF)** ile iki listeyi birleştirir,
4. **BGE Cross-Encoder reranker** ile adayları yeniden sıralar,
5. Lexical kapsama / başlık sinyali ile sıralamayı iyileştirir,
6. Sonuçları **web** ve **mobil** arayüzlerde skor kırılımlarıyla gösterir.

Amaç: klasik anahtar kelime aramasının kaçırdığı anlam yakınlıklarını yakalamak; aynı zamanda semantik aramanın getirdiği alakasız ama “benzer görünen” sonuçları lexical sinyalle dengelemek.

---

## 2. Problem tanımı ve motivasyon

| Klasik yaklaşım | Bu projedeki çözüm |
|---|---|
| Sadece anahtar kelime (BM25) | BM25 + vektör + füzyon + rerank |
| Tek dil | TR/EN sorgu genişletme, çok dilli embedding |
| Ham metin | Stanza lemmatization + temizlik |
| Tek istemci | FastAPI + React (Vite) + React Native (Expo) |
| Ölçümsüz | P@10 / MRR benchmark seti |

Staj bağlamında proje şunları kapsar: veri toplama, ön işleme, indeksleme, IR algoritmaları, REST API, modern UI, mobil istemci, değerlendirme metrikleri, sistem yönetimi (macOS LaunchAgents).

---

## 2.1 Baştan sona geliştirme hikâyesi (kronoloji)

Bu bölüm staj defteri için “ne yapıldı, hangi sırayla” sorusunun cevabıdır.

### Aşama A — Veri toplama (TRDizin)

1. TRDizin **Search API** ile çok disiplinli sorgular (`yapay zeka`, `hukuk`, `eğitim`, `sağlık`…) üzerinden `yayin_id` kuyruğu dolduruldu.
2. `publicationById` ile metadata çekildi (başlık, özet, yazar, yıl, dergi, DOI, konular…).
3. PDF/Selenium kullanılmadan hafif collector yazıldı (`collect100k/trdizin_collector.py`).
4. `collect_supervisor.py` / monitör scriptleri ile uzun süren toplama izlendi.
5. Ham veri: `akademik_collect.sqlite3` (yüz binlerce aday; sonra NLP ile işlenen alt küme).

### Aşama B — Ön işleme (NLP)

`preprocessing.py` + `nlp_merge_run.py` + `linguistic_analysis.py`:

1. **ftfy** ile bozuk Unicode düzeltme, NFC normalizasyon.
2. **langdetect** ile dil (`tr`/`en`).
3. Türkçe İ/ı hassas küçük harf, noktalama temizliği, stopword.
4. **Stanza** pipeline:
   - TR: `tokenize, mwt, pos, lemma`
   - EN: `tokenize, pos, lemma`
5. Lemma’lanmış metin BM25 için `lemmatized_text` kolonuna yazıldı.
6. Okunabilirlik skoru, TTR, ortalama cümle/kelime uzunluğu hesaplandı.
7. Merge: yeni collect kayıtları mevcut processed DB’ye eklendi; lemma varsa tekrar işlenmedi (hız).

Çıktı: `processed_academic_data.sqlite3`.

### Aşama C — Embedding deneyleri ve seçim

`embedding_pipeline.py` içinde ayrıca:

- Sıfırdan **Word2Vec** / **FastText** (standart + n-gram),
- BerTurk / MiniLM karşılaştırmaları

yapıldı. **Canlı arama motorunda** karar verilen üretim modeli:

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d, çok dilli).

### Aşama D — Vektör indeks (Qdrant)

1. Her makale için MiniLM embedding üretildi.
2. Qdrant koleksiyonu `academic_articles` (Cosine, 384).
3. macOS’ta App Support + LaunchAgent ile Qdrant sürekli ayakta tutuldu.
4. Reindex scriptleri (`reindex_qdrant_54k.py` vb.) kalite düşüşünde geri dönüş için kullanıldı.

### Aşama E — Arama motoru evrimi

1. İlk: BM25 veya semantik ayrı scriptler (`hybrid_search.py`, `semantic_search.py`).
2. Sonra: **hibrit** = BM25 + vektör + **RRF** + **BGE reranker**.
3. Lexical kapsama / başlık sinyali eklendi (alakasız semantik sonuçları dengelemek).
4. `top_k` ve sonuç sayısı bug’ları düzeltildi.
5. Üç mod (hibrit/semantik/BM25) aynı rerank hattından geçtiği için benzer sonuç veriyordu → **modlar ayrıldı**.
6. Dil filtresi bug’ı (EN seçilince TR doldurma) kapatıldı.

### Aşama F — API

- FastAPI + Uvicorn, port **8001**, host **0.0.0.0** (mobil LAN).
- Uçlar: `/`, `/search`, `/article/{id}`, `/pdf/{yayin_id}`.
- CORS açıldı; PDF imzalı URL proxy’si API’ye taşındı.

### Aşama G — Arayüzler

1. Erken dönem: **Streamlit** (`app.py`) — docker-compose’ta hâlâ referans var.
2. Üretim UI: **React + Vite** koyu tema, skor çubukları, inspector.
3. BibTeX/CSV export eklenip sonra kapsam sadeleştirme için kaldırıldı.
4. **Expo / React Native** mobil istemci: filtreler, skorlar, tema, Expo Go.

### Aşama H — Kalite ve ölçek

| Adım | Ne oldu |
|---|---|
| ~179k indeks | Kalite bozuldu |
| ~54k’ya dönüş | Arama toparlandı |
| 60k → 65k → ~70k | Benchmark ile kontrollü büyüme |
| P@10 ≈ 0.71, MRR ≈ 0.89 | `@70k` ölçümü |

### Aşama I — Operasyon

- Desktop iCloud Metro/Qdrant sorunları → **App Support** çalışma dizini.
- LaunchAgents: API, frontend, Qdrant, merge, collect.
- Node 26 Expo hang → Node 20 + `start-mobile.sh`.

---

## 2.2 Ana dosya haritası

| Dosya / klasör | Görev |
|---|---|
| `collect100k/trdizin_collector.py` | TRDizin metadata toplama |
| `collect_supervisor.py` | Uzun toplama süreci denetimi |
| `preprocessing.py` | Stanza lemma, temizlik, dil |
| `linguistic_analysis.py` | Okunabilirlik / TTR vb. |
| `nlp_merge_run.py` | Collect → processed merge + batch NLP |
| `embedding_pipeline.py` | W2V/FT/MiniLM deneyleri |
| `semantic_search.py` | Qdrant semantik arama yardımcıları |
| `hybrid_search.py` | Erken hibrit denemeler |
| `main.py` / `app/main.py` | **Canlı FastAPI arama servisi** |
| `trdizin_links.py` | Detay/DOI/PDF link + imza |
| `pdf_proxy.py` | Eski yerel PDF proxy (yerini API aldı) |
| `run_benchmark_api.py` | P@10 / MRR ölçümü |
| `frontend/` | Vite React web UI |
| `mobile/` | Expo mobil istemci |
| `start-mobile.sh` | Node20 + App Support sync + Expo |
| `docker-compose.yml` | Opsiyonel Qdrant/API/Streamlit |
| `requirements.txt` | Python bağımlılıkları |
| `README.md` | Bu doküman |

---

## 3. Sistem mimarisi

```
┌─────────────┐   HTTP    ┌──────────────────┐
│  Web (Vite) │──────────▶│                  │
│  :5173      │           │  FastAPI API     │
└─────────────┘           │  0.0.0.0:8001    │
                          │                  │
┌─────────────┐   HTTP    │  POST /search    │
│ Expo Mobile │──────────▶│  GET  /article   │
│ (Expo Go)   │           │  GET  /pdf/{id}  │
└─────────────┘           └────────┬─────────┘
                                   │
                    ┌──────────────┼──────────────┐
                    ▼              ▼              ▼
             ┌──────────┐   ┌──────────┐   ┌─────────────┐
             │ SQLite   │   │ BM25     │   │ Qdrant      │
             │ metadata │   │ (RAM)    │   │ :6333       │
             │ ~70k     │   │ Okapi    │   │ MiniLM 384  │
             └──────────┘   └──────────┘   └─────────────┘
                                   │
                                   ▼
                            CrossEncoder
                          BGE-reranker-base
```

### Veri akışı (uçtan uca)

1. **Toplama:** TRDizin API / scrape → ham kayıtlar (`akademik_collect.sqlite3` vb.)
2. **Ön işleme:** metin temizleme, dil tespiti, Stanza lemma, okunabilirlik/TTR
3. **Depolama:** `processed_academic_data.sqlite3`
4. **Vektör indeks:** MiniLM embedding → Qdrant koleksiyonu `academic_articles`
5. **Arama zamanı:** sorgu → genişletme → BM25 + vektör → RRF → filtreler → rerank → yanıt
6. **İstemci:** web/mobil skorları, özeti, künyeyi, TRDizin/DOI/PDF linklerini gösterir

---

## 4. Kullanılan teknolojiler

### 4.1 Backend / NLP / IR

| Teknoloji | Rol |
|---|---|
| **Python 3.13** | Ana geliştirme dili |
| **FastAPI** | REST API, OpenAPI, CORS, RedirectResponse |
| **Uvicorn** | ASGI sunucu (`0.0.0.0:8001`) |
| **Pydantic** | İstek/yanıt şemaları |
| **SQLite3** | Makale metadata + lemmatize metin |
| **rank-bm25 (BM25Okapi)** | Sözlüksel skorlama |
| **Qdrant** | Vektör veritabanı (Cosine, 384 boyut) |
| **qdrant-client** | İndeks / (kısmen) erişim |
| **sentence-transformers** | Embedding + CrossEncoder |
| **paraphrase-multilingual-MiniLM-L12-v2** | Çok dilli 384-d embedding |
| **BAAI/bge-reranker-base** | Cross-encoder yeniden sıralama |
| **Stanza** | Türkçe (ve ilgili) lemmatization pipeline |
| **langdetect / ftfy** | Dil tespiti, Unicode düzeltme |
| **NLTK / scikit-learn / gensim** | Yardımcı NLP / ML araçları |
| **deep-translator** | Sorgu genişletme (TR→EN vb.) |
| **NumPy / Pandas** | Sayısal işlem, veri işleme |
| **Requests** | TRDizin PDF/metadata HTTP çağrıları |

### 4.2 Frontend (Web)

| Teknoloji | Rol |
|---|---|
| **React 19** | UI |
| **TypeScript** | Tip güvenliği |
| **Vite 8** | Dev server + build (`:5173`) |
| **Instrument Sans + Source Serif 4** | Tipografi |
| Koyu tema CSS değişkenleri | Ürün görünümü |

### 4.3 Mobil

| Teknoloji | Rol |
|---|---|
| **Expo SDK 57** | Geliştirme / Expo Go |
| **React Native 0.86** | Mobil UI |
| **Expo Router** | Dosya tabanlı navigasyon |
| **AsyncStorage** | API URL + tema tercihi |
| **Node 20** (nvm) | Expo kararlılığı (Node 26 sorunlu) |
| **TypeScript** | Tip güvenliği |

### 4.4 Altyapı / işletim

| Teknoloji | Rol |
|---|---|
| **macOS LaunchAgents** | Qdrant, API, frontend, merge/index işleri |
| **Docker / docker-compose** | (opsiyonel) Qdrant + API + eski Streamlit |
| **caffeinate** | API sürecinin uykuya düşmesini engelleme |
| **App Support dizini** | iCloud Desktop dışı çalışma (Metro/Qdrant stabilitesi) |

---

## 5. Veri seti ve depolama

### 5.1 SQLite (`processed_academic_data.sqlite3`)

Yaklaşık **69.896** kayıt. Tipik kolonlar:

| Kolon | Açıklama |
|---|---|
| `id` | Dahili kayıt kimliği |
| `yayin_id` | TRDizin yayın ID |
| `doi` | DOI (varsa) |
| `baslik` | Başlık |
| `ozet` | Özet |
| `yazarlar` | Yazar listesi |
| `yayin_yili` | Yıl |
| `dergi_adi` | Dergi |
| `anahtar_kelimeler` | Anahtar kelimeler |
| `konular` | Disiplin / konu (API’de `discipline`) |
| `detected_lang` | `tr` / `en` / boş |
| `cleaned_raw_text` | Temizlenmiş ham metin |
| `lemmatized_text` | Lemma’lanmış metin (BM25 için) |
| `readability_score` | Okunabilirlik |
| `ttr` | Type-Token Ratio (sözcük çeşitliliği) |
| `avg_words_per_sentence`, `avg_word_length` | Dilbilimsel metrikler |

**Dil dağılımı (örnek ölçüm):**

- `tr`: ~63.800 (%91)
- `en`: ~6.058 (%9)
- boş: ~38

**Disiplin (`konular`):** ~%98.5 dolu (Hukuk, Eğitim, İşletme, İktisat, Tarih…). ~%1.5 boş / “Belirtilmemiş”.

### 5.2 Qdrant

- Koleksiyon: `academic_articles`
- Vektör: **384 boyut**, **Cosine** benzerlik
- Payload: `doc_id`, başlık/özet özeti, dil, yıl vb.
- Nokta sayısı: ~**69.858** (SQLite ile küçük fark olabilir; senkron/reindex sonrası)

### 5.3 Neden SQLite kaldı?

Proje ölçeği (~70k) için SQLite yeterli, sıfır kurulum, tek dosya yedekleme. Postgres/MySQL’e geçiş deploy / çok kullanıcılı senaryoda düşünülebilir; staj kapsamında bilinçli olarak SQLite tercih edildi.

### 5.4 Kalite notu: ~179k deneyimi

İndeks ~179k’ya çıkarıldığında arama kalitesi bozuldu (gürültü, alakasız sonuçlar). **~54k’ya geri dönülüp** dikkatli büyütmeyle ~70k’ya çıkıldı. Bu, “daha çok veri her zaman daha iyi sonuç” varsayımının yanlışlanabilir olduğunu gösterir; IR’de **indeks kalitesi ve sıralama** kritiktir.

---

## 6. Arama motoru — ayrıntılı işleyiş

### 6.1 Arama modları

| Mod | `search_type` | Davranış |
|---|---|---|
| **Hibrit** | `hybrid` (varsayılan) | BM25 + vektör → RRF → lexical kapı → BGE rerank → kapsama karışımı |
| **Semantik** | `semantic` | Yalnız vektör adayları; vektör skoruna göre sıralama; bilgi amaçlı rerank skoru |
| **Sözlüksel (BM25)** | `bm25` | Yalnız BM25 adayları; BM25 skoruna göre sıralama |

> Erken dönemde üç mod da aynı rerank hattından geçtiği için sonuçlar birbirine çok benziyordu. Modlar ayrıştırıldı: semantik/BM25 kendi skorlarıyla sıralanır; hibrit tam pipeline’ı kullanır.

### 6.2 Sorgu genişletme

Örnek: `yapay zeka ve hukuk` → ek olarak `artificial intelligence law` (İngilizce varyant).  
Amaç: TR sorgularında EN makalelere de semantik köprü kurmak. Dil filtresi `en` iken BM25 tarafında da EN genişletme kullanılır.

### 6.3 BM25

- Lemma’lanmış gövde üzerinde Okapi BM25
- Büyük aday havuzu (ör. `top_k * 10`, dil filtresinde daha da büyütülür)
- UI için top-K dışı dokümanların da gerçek BM25 skoru tutulabilir (`score_sink`)

### 6.4 Vektör arama

- Model: `paraphrase-multilingual-MiniLM-L12-v2`
- Normalize embedding + Qdrant HTTP `points/search`
- Metal/MPS sorunlarından kaçınmak için embedding/rerank **CPU** sabitlendi

### 6.5 RRF (Reciprocal Rank Fusion)

Kodda füzyon ağırlıkları (sıra tabanlı):

- `k = 60`
- vektör ağırlığı `vec_w = 0.4`
- BM25 ağırlığı `bm25_w = 0.6`

Formül özeti: her kaynak için `ağırlık / (k + rank)` toplanır.

### 6.6 Filtreler

- **Dil** (`lang_filter`: `tr` / `en`) — tüm aday ekleme yollarında zorunlu (eski bug: eksik sonuçlar TR ile dolduruluyordu)
- **Yıl** (`min_year`, `max_year`)
- **Disiplin** (`discipline_filter`, `konular` içinde alt dizgi)

### 6.7 Lexical kapı ve başlık sinyali (hibrit)

- İçerik token kapsaması (`_lexical_keep`, `_coverage`)
- Yeterli aday varsa başlık kapsamı yüksek olanlar öne alınır (eleme değil, yeniden sıralama)
- Amaç: “anlamsal yakın ama sorgu terimi hiç geçmeyen” sonuçları kontrol etmek

### 6.8 Reranker

- Model: `BAAI/bge-reranker-base`
- Eşik: `RERANKER_THRESHOLD = 0.15` (sigmoid sonrası)
- Hibritte ek olarak `rerank_score * (0.20 + 0.80 * blend)` ile kapsama karışımı
- `top_k` kullanıcı isteğine saygı (sonuç sayısı kesilmez; sıralama için skor kullanılır)

### 6.9 API uçları

| Method | Path | Açıklama |
|---|---|---|
| `GET` | `/` | Sağlık: indeks sayısı, DB yolu, Qdrant modu |
| `POST` | `/search` | Hibrit/semantik/BM25 arama |
| `GET` | `/article/{id}` | Makale detayı + linkler |
| `GET` | `/pdf/{yayin_id}` | TRDizin imzalı PDF’e 302 yönlendirme |

**Örnek arama gövdesi:**

```json
{
  "query": "yapay zeka ve hukuk",
  "top_k": 30,
  "search_type": "hybrid",
  "lang_filter": "tr",
  "min_year": 2020,
  "max_year": null
}
```

**Yanıtta skor alanları:** `rerank_score`, `vector_score`, `bm25_score`, `rrf_score`, `bm25_rank`, `vector_rank`, telemetri (`bm25_candidates`, `vector_candidates`, `fused_candidates`, `elapsed_ms`, `expanded_queries`, …).

---

## 7. PDF / TRDizin entegrasyonu

TRDizin PDF URL’leri **imzalı ve kısa ömürlü**dür. Bu yüzden:

1. UI’da kalıcı link: `http://<API_HOST>:8001/pdf/{yayin_id}`
2. Tıklanınca API taze imzalı URL üretir → 302
3. PDF yoksa TRDizin detay sayfasına düşer

**Mobil sorun ve çözüm:** Erken sürümde link `127.0.0.1:8766` idi; telefon kendi localhost’una bakıyordu. PDF proxy FastAPI’ye taşındı; linkler `Request.base_url` (LAN IP) ile üretiliyor. Mobil istemci ayrıca `127.0.0.1` → yapılandırılmış API host dönüşümü yapar.

---

## 8. Web arayüzü

- **Stack:** React + TypeScript + Vite
- **Tema:** Koyu akademik arayüz (teal / mavi / amber skor çubukları)
- **Özellikler:**
  - Üst arama çubuğu
  - Yan panel: mod (Hibrit / Semantik / Sözlüksel), sonuç sayısı, dil, yıl + kısayollar
  - Sonuç kartları: sıra, başlık, meta, özet önizleme, **Reranker / Vektör / BM25** çubukları
  - Sağ inspector: Özet / Skorlar / Künye sekmeleri
  - Telemetri kutuları (süre, aday sayıları, eşik)
  - API sağlık göstergesi (indeksli makale sayısı)
- **Export (BibTeX/CSV):** eklenip sonra kaldırıldı (kapsam sadeleştirme)

---

## 9. Mobil arayüz (Expo)

- **Stack:** Expo SDK 57, Expo Router, React Native, TypeScript
- **Çalıştırma:** Desktop/iCloud Metro’yu bozduğu için App Support kopyasından (`start-mobile.sh`)
- **Node:** zorunlu **Node 20** (Node 26 ile Expo takılıyordu)
- **Expo Go (iOS):** CLI + uygulama aynı Expo hesabına giriş zorunlu (SDK 57 politikası)

### Özellikler

- Ana arama: kaydırılabilir header + sonuç listesi (form sonuçları ezmiyor)
- Mod segmenti: Hibrit / Semantik / Sözlüksel
- Filtre bottom-sheet: dil, yıl, sonuç sayısı, yıl kısayolları
- Kartlarda skor çubukları + RRF / sıra meta
- Detay: Özet / Skorlar / Künye; TRDizin, DOI, PDF; paylaş
- **Koyu / açık tema** (AsyncStorage)
- API adresi ayarı + bağlantı testi (LAN IP, örn. `http://192.168.1.112:8001`)
- Örnek sorgular, iskelet yükleme, pull-to-refresh

---

## 10. Değerlendirme (benchmark)

Betik: `run_benchmark_api.py` + `benchmark_v2_queries.json`  
Metrikler: **Precision@10 (P@10)**, **MRR** (Mean Reciprocal Rank), sorgu bazlı must-term kapsaması.

### Örnek sonuç (~69.896 makale, `benchmark_v2_69896.json`)

| Metrik | Değer |
|---|---|
| `mean_p_at_k` (P@10 ort.) | **0.712** |
| `mean_mrr` | **0.885** |
| Süre | ~21 s (tüm set) |

Örnek sorgular: “yapay zeka ve hukuk”, “yapay zekanın din üzerindeki etkisi”, “iklim değişikliği tarım”, “makine öğrenmesi tıbbi tanı”…

İndeks büyüdükçe (54k → 60k → 65k → 70k) metrikler izlendi; kalite düşüşünde geri alınabilir yedek (`*.179k.bak`) tutuldu.

---

## 11. Klasör / çalışma dizinleri

### Geliştirme (Desktop — kaynak)

`~/Desktop/nlp_academic_search/`

- `main.py`, `preprocessing.py`, `embedding_pipeline.py`, `hybrid_search.py`, …
- `frontend/` — Vite React
- `mobile/` — Expo kaynak (kod burada düzenlenir)
- `start-mobile.sh`, `start_qdrant.sh`, `requirements.txt`
- Benchmark JSON/CSV çıktıları

### Çalışma zamanı (App Support — iCloud dışı)

`~/Library/Application Support/nlp_academic_search/`

- `processed_academic_data.sqlite3` — aktif DB
- `qdrant_storage/` — Qdrant verisi
- `app/` — API (`main.py`, `run_api.sh`, `trdizin_links.py`)
- `frontend/`, `mobile/` — çalışan kopyalar
- `logs/`, `venv/`, LaunchAgent betikleri

> Desktop iCloud “dataless” dosyalar Metro/watchers’ı bozduğu için mobil ve ağır servisler App Support’tan çalıştırılır.

---

## 12. Servisler ve portlar

| Servis | Adres | Not |
|---|---|---|
| FastAPI | `0.0.0.0:8001` | LAN erişimi (mobil) |
| Vite web | `127.0.0.1:5173` | Geliştirme UI |
| Qdrant | `127.0.0.1:6333` | Vektör DB |
| Expo Metro | `8081` | Mobil paketleyici |
| Eski PDF proxy | `8766` | Yerini API `/pdf` aldı |

macOS LaunchAgent örnekleri: `com.hasan.nlpapi`, `com.hasan.nlpfrontend`, `com.hasan.qdrant`, `com.hasan.nlpmerge`, TRDizin toplama monitörleri…

---

## 13. Kurulum ve çalıştırma (özet)

### Backend

```bash
# venv + bağımlılıklar
pip install -r requirements.txt

# Qdrant ayakta olmalı (:6333)
# API
export ACADEMIC_DB_PATH=".../processed_academic_data.sqlite3"
export QDRANT_HOST=127.0.0.1 QDRANT_PORT=6333
# App Support'tan:
./run_api.sh
# veya: python main.py --api
```

### Web

```bash
cd frontend
npm install
npm run dev   # http://127.0.0.1:5173
```

### Mobil

```bash
# Node 20 zorunlu
nvm use 20
cd ~/Desktop/nlp_academic_search
npx expo login          # bir kez (iOS Expo Go)
./start-mobile.sh       # App Support'a sync + expo start --lan
```

Telefonda: Expo Go (aynı hesap) → QR → Ayarlar → API `http://<MAC_LAN_IP>:8001`

---

## 14. Geliştirme sürecinde çözülen önemli sorunlar

| Sorun | Çözüm |
|---|---|
| ~179k indeks kalite çöküşü | 54k’ya dönüş + kontrollü büyüme |
| Sadece 1 sonuç / top_k yoksayma | top_k’ya saygı; eleme yerine sıralama |
| “din” özel case baskısı | Genel lexical/kapsama; özel kelime hack’i kaldırıldı |
| Duplicate ID / PK yok | Dedup + unique index yaklaşımı |
| Metal/MPS alakasız sonuç | Embedding/rerank CPU |
| Desktop iCloud Metro hang | App Support çalışma dizini |
| Node 26 Expo takılması | Node 20 + `start-mobile.sh` PATH zorlaması |
| Üç arama modu aynı sonuç | Mod bazlı sıralama ayrımı |
| EN filtrede TR sonuç | Filtre tüm aday yollarında zorunlu + havuz büyütme |
| PDF `127.0.0.1` telefonda açılmıyor | `/pdf` API’de + LAN base_url |
| Mobil linkler hiç açılmıyor | Dinamik import kaldırıldı; sabit `Linking` |
| Expo Go giriş zorunluluğu | `npx expo login` + uygulama içi aynı hesap |
| `fontFamily: Menlo` crash | Sistem fontuna dönüş |

---

## 15. Özellik listesi (kontrol listesi)

### Arama / NLP

- [x] BM25 Okapi (lemma metin)
- [x] MiniLM çok dilli semantik arama
- [x] RRF füzyon
- [x] BGE Cross-Encoder rerank
- [x] Hibrit / Semantik / BM25 modları
- [x] TR↔EN sorgu genişletme
- [x] Dil / yıl / disiplin filtreleri
- [x] Lexical kapsama + başlık sinyali
- [x] Skor kırılımı (rerank, vektör, BM25, RRF, sıralar)
- [x] Okunabilirlik + TTR metrikleri
- [x] P@10 / MRR benchmark

### API / entegrasyon

- [x] FastAPI REST
- [x] CORS (web + mobil)
- [x] LAN bind (`0.0.0.0`)
- [x] TRDizin detay / DOI / PDF yönlendirme
- [x] Sağlık uç noktası

### Web

- [x] Profesyonel koyu UI
- [x] Telemetri + skor çubukları
- [x] Makale inspector (özet / skor / künye)

### Mobil

- [x] Expo Go ile LAN kullanım
- [x] Filtre sheet, skorlar, detay sekmeleri
- [x] Koyu/açık tema
- [x] API ayarı + test
- [x] PDF/TRDizin/DOI link açma (LAN güvenli)

### Operasyon

- [x] LaunchAgents ile servis sürekliliği
- [x] Büyük indeks yedekleri
- [x] Docker-compose iskeleti (opsiyonel)

---

## 16. Staj defteri için önerilen günlük başlıkları

Bu README’den deftere aktarılabilecek örnek maddeler:

1. **Veri toplama:** TRDizin kaynaklı akademik makale derleme, SQLite şeması
2. **Ön işleme:** Stanza lemmatization, dil tespiti, okunabilirlik/TTR
3. **Vektör indeksleme:** MiniLM 384-d, Qdrant Cosine koleksiyonu
4. **BM25 + hibrit IR:** RRF, reranker, lexical kapı tasarımı
5. **REST API:** FastAPI, Pydantic modelleri, CORS, LAN erişimi
6. **Değerlendirme:** P@10, MRR; indeks boyutu–kalite ilişkisi
7. **Web UI:** React/Vite, skor görselleştirme
8. **Mobil istemci:** React Native/Expo, tema, filtreler, cihaz–API ağı
9. **Hata ayıklama:** Metal, iCloud, Node sürümü, dil filtresi, PDF proxy
10. **Dokümantasyon ve sürümleme:** yedek stratejisi, LaunchAgents

---

## 17. Bilinen sınırlılıklar ve gelecek işler

- Bazı `detected_lang=en` kayıtların başlığı Türkçe (etiket gürültüsü)
- Mobil skor detayı son arama snapshot’ına bağlı (`/article` skor döndürmez)
- Canlı public deploy yok (LAN / yerel makine)
- Favoriler / son aramalar henüz yok
- PDF uygulama içi viewer yok (Safari/sistem tarayıcı)
- ~70k üzerinde büyütme kaliteyi tekrar düşürebilir; kontrollü artış + benchmark şart

**Olası sonraki adımlar:** dil etiketi temizliği, disiplin rozeti UI, favoriler, deploy, Postgres migrasyonu (gerekirse), otomatik tamamlama.

---

## 18. Lisans / akademik kullanım notu

Veri kaynağı TRDizin’dir; yayın metadata ve PDF erişimi TRDizin kullanım koşullarına tabidir. Bu proje eğitim / staj / araştırma prototipi amaçlıdır.

---

## 19. Kısa teknik kimlik kartı

| Alan | Değer |
|---|---|
| Embedding | MiniLM multilingual L12, 384-d, Cosine |
| Reranker | BGE-reranker-base, eşik 0.15 |
| Füzyon | RRF k=60, BM25 w=0.6, vec w=0.4 |
| Korpus | ~69.9k SQLite / ~69.9k Qdrant |
| API | FastAPI `:8001` |
| Web | Vite React `:5173` |
| Mobil | Expo 57 + Expo Go |
| Benchmark | P@10 ≈ 0.71, MRR ≈ 0.89 (@70k) |

---

*Son güncelleme: Eylül 2026 — hibrit arama, web + mobil istemciler, mod ayrımı, dil filtresi düzeltmesi, PDF LAN erişimi, koyu/açık tema.*
