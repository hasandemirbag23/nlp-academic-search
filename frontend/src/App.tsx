import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import { fetchArticle, healthCheck, searchArticles } from "./api";
import type { ArticleDetail, SearchResponse, SearchType } from "./api";
import "./index.css";

const MODES: { id: SearchType; label: string; note: string }[] = [
  { id: "hybrid", label: "Hibrit", note: "BM25 + vektör + reranker" },
  { id: "semantic", label: "Semantik", note: "MiniLM vektör benzerliği" },
  { id: "bm25", label: "Sözlüksel", note: "BM25 Okapi terim eşleşmesi" },
];

const LANGS = [
  { id: "", label: "Tümü" },
  { id: "tr", label: "Türkçe" },
  { id: "en", label: "İngilizce" },
];

/** Skor 0-1 aralığına indirilir; BM25 sınırsız olduğu için yumuşak normalize edilir. */
function pct(value: number, max: number): number {
  if (!max || max <= 0) return 0;
  return Math.max(0, Math.min(100, (value / max) * 100));
}

function readabilityNote(score: number): string {
  if (score >= 70) return "Kolay okunur";
  if (score >= 50) return "Orta düzey";
  if (score >= 30) return "Akademik / yoğun";
  return "Çok yoğun";
}

export default function App() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchType>("hybrid");
  const [topK, setTopK] = useState(30);
  const [lang, setLang] = useState("");
  const [minYear, setMinYear] = useState("");
  const [maxYear, setMaxYear] = useState("");

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [data, setData] = useState<SearchResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<ArticleDetail | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [tab, setTab] = useState<"ozet" | "skor" | "meta">("ozet");
  const [indexed, setIndexed] = useState<number | null>(null);
  const [apiUp, setApiUp] = useState(false);

  useEffect(() => {
    healthCheck()
      .then((h) => {
        setIndexed(h.indexed_articles ?? null);
        setApiUp(true);
      })
      .catch(() => setApiUp(false));
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setDetailLoading(true);
    fetchArticle(selectedId)
      .then((d) => !cancelled && setDetail(d))
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setDetailLoading(false));
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const results = data?.results ?? [];
  const selected = useMemo(
    () => results.find((r) => r.id === selectedId) ?? null,
    [results, selectedId]
  );

  const maxBm25 = useMemo(
    () => Math.max(0.0001, ...results.map((r) => r.bm25_score)),
    [results]
  );

  async function onSearch(e?: FormEvent) {
    e?.preventDefault();
    const q = query.trim();
    if (!q) return;
    setLoading(true);
    setError("");
    setSelectedId(null);
    setDetail(null);
    try {
      const res = await searchArticles({
        query: q,
        top_k: topK,
        search_type: mode,
        lang_filter: lang || undefined,
        min_year: minYear ? Number(minYear) : undefined,
        max_year: maxYear ? Number(maxYear) : undefined,
      });
      setData(res);
      if (res.results[0]) setSelectedId(res.results[0].id);
    } catch (err) {
      setData(null);
      setError(err instanceof Error ? err.message : "Arama başarısız");
    } finally {
      setLoading(false);
    }
  }

  function resetFilters() {
    setMode("hybrid");
    setTopK(10);
    setLang("");
    setMinYear("");
    setMaxYear("");
  }

  return (
    <div className="shell">
      <header className="topbar">
        <div className="logo">
          <div className="logo-mark">AA</div>
          <div className="logo-text">
            <strong>Akademik Arama</strong>
            <span>TRDizin · Hibrit NLP</span>
          </div>
        </div>

        <form className="command" onSubmit={onSearch}>
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="11" cy="11" r="7" />
            <path d="m20 20-3.5-3.5" />
          </svg>
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Araştırma sorgusu — örn. derin öğrenme ile tıbbi görüntü analizi"
            autoFocus
          />
          <span className="kbd">Enter</span>
          <button className="run" type="submit" disabled={loading || !query.trim()}>
            {loading ? "Aranıyor" : "Ara"}
          </button>
        </form>

        <div className="health">
          <span className={apiUp ? "dot" : "dot off"} />
          {apiUp
            ? `${(indexed ?? 0).toLocaleString("tr-TR")} makale indeksli`
            : "API bağlantısı yok"}
        </div>
      </header>

      <aside className="sidebar">
        <div className="group">
          <h4>Arama motoru</h4>
          <div className="seg">
            {MODES.map((m) => (
              <button
                key={m.id}
                type="button"
                className={mode === m.id ? "on" : ""}
                onClick={() => setMode(m.id)}
              >
                <span>
                  <strong>{m.label}</strong>
                  <small>{m.note}</small>
                </span>
              </button>
            ))}
          </div>
        </div>

        <div className="group">
          <h4>Sonuç sayısı</h4>
          <input
            className="slider"
            type="range"
            min={5}
            max={30}
            step={5}
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
          />
          <div className="slider-row">
            <span>5</span>
            <span>{topK} sonuç</span>
            <span>30</span>
          </div>
        </div>

        <div className="group">
          <h4>Dil</h4>
          <div className="pills">
            {LANGS.map((l) => (
              <button
                key={l.id || "all"}
                type="button"
                className={lang === l.id ? "pill on" : "pill"}
                onClick={() => setLang(l.id)}
              >
                {l.label}
              </button>
            ))}
          </div>
        </div>

        <div className="group">
          <h4>Yayın yılı</h4>
          <div className="range">
            <input
              type="number"
              placeholder="1990"
              value={minYear}
              onChange={(e) => setMinYear(e.target.value)}
            />
            <span>—</span>
            <input
              type="number"
              placeholder="2026"
              value={maxYear}
              onChange={(e) => setMaxYear(e.target.value)}
            />
          </div>
          <div className="pills" style={{ marginTop: "0.45rem" }}>
            {[
              { label: "Son 2 yıl", min: "2025" },
              { label: "Son 5 yıl", min: "2022" },
              { label: "2015+", min: "2015" },
            ].map((p) => (
              <button
                key={p.label}
                type="button"
                className={minYear === p.min && !maxYear ? "pill on" : "pill"}
                onClick={() => {
                  setMinYear(p.min);
                  setMaxYear("");
                }}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <button className="reset" type="button" onClick={resetFilters}>
          Filtreleri sıfırla
        </button>
      </aside>

      <div className="main">
        <section className="stream">
          {error && <div className="err">{error}</div>}

          {data?.stats && !loading && (
            <>
              <div className="telemetry">
                <div className="tele">
                  <label>Sonuç</label>
                  <b>{data.total_results}</b>
                </div>
                <div className="tele">
                  <label>Süre</label>
                  <b>{(data.stats.elapsed_ms / 1000).toFixed(2)}s</b>
                </div>
                <div className="tele">
                  <label>BM25 aday</label>
                  <b>{data.stats.bm25_candidates}</b>
                </div>
                <div className="tele">
                  <label>Vektör aday</label>
                  <b>{data.stats.vector_candidates}</b>
                </div>
                <div className="tele">
                  <label>Füzyon</label>
                  <b>{data.stats.fused_candidates}</b>
                </div>
                <div className="tele">
                  <label>Eşik</label>
                  <b>{data.stats.reranker_threshold.toFixed(2)}</b>
                </div>
              </div>

              {data.stats.expanded_queries.length > 1 && (
                <div className="chips-row">
                  Sorgu genişletme:
                  {data.stats.expanded_queries.map((q) => (
                    <span className="qchip" key={q}>
                      {q}
                    </span>
                  ))}
                </div>
              )}
            </>
          )}

          {loading && (
            <div className="skeleton">
              {Array.from({ length: 5 }).map((_, i) => (
                <div className="sk" key={i} />
              ))}
            </div>
          )}

          {!loading && !data && !error && (
            <div className="empty">
              <strong>Hibrit akademik arama</strong>
              BM25 sözlüksel eşleşme, MiniLM vektör benzerliği ve BGE reranker birlikte çalışır.
              <br />
              Sorgu TR ve EN olarak genişletilir.
            </div>
          )}

          {!loading && data && results.length === 0 && (
            <div className="empty">
              <strong>Sonuç yok</strong>
              Eşiği aşan makale bulunamadı. Filtreleri gevşetip tekrar dene.
            </div>
          )}

          {!loading && results.length > 0 && (
            <div className="cards">
              {results.map((r, i) => (
                <button
                  type="button"
                  key={r.id}
                  className={selectedId === r.id ? "card on" : "card"}
                  style={{ animationDelay: `${i * 35}ms` }}
                  onClick={() => setSelectedId(r.id)}
                >
                  <div className="card-head">
                    <span className="rank">{i + 1}</span>
                    <h3>{r.title}</h3>
                    <span className="badge">{r.rerank_score.toFixed(3)}</span>
                  </div>

                  <div className="card-meta">
                    <span className="tag">{r.yayin_yili || "yıl yok"}</span>
                    <span className="tag">{(r.detected_lang || "tr").toUpperCase()}</span>
                    <span>{r.dergi_adi || "Dergi belirtilmemiş"}</span>
                    {r.ozet_length > 0 && <span>{r.ozet_length} karakter özet</span>}
                  </div>

                  {r.summary_preview && <p>{r.summary_preview}</p>}

                  <div className="bars">
                    <div className="bar">
                      <label>
                        Reranker <b>{r.rerank_score.toFixed(3)}</b>
                      </label>
                      <div className="track">
                        <div className="fill rerank" style={{ width: `${pct(r.rerank_score, 1)}%` }} />
                      </div>
                    </div>
                    <div className="bar">
                      <label>
                        Vektör <b>{r.vector_score ? r.vector_score.toFixed(3) : "—"}</b>
                      </label>
                      <div className="track">
                        <div className="fill vec" style={{ width: `${pct(r.vector_score, 1)}%` }} />
                      </div>
                    </div>
                    <div className="bar">
                      <label>
                        BM25 <b>{Number(r.bm25_score).toFixed(2)}</b>
                      </label>
                      <div className="track">
                        <div className="fill bm" style={{ width: `${pct(r.bm25_score, maxBm25)}%` }} />
                      </div>
                    </div>
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>

        <aside className="inspector">
          {!selectedId && (
            <div className="empty">
              <strong>Makale incelemesi</strong>
              Bir sonuca tıkla; tam özet, skor kırılımı ve dilbilimsel metrikler burada açılır.
            </div>
          )}

          {selectedId && detailLoading && (
            <div className="skeleton">
              <div className="sk" style={{ height: 40 }} />
              <div className="sk" style={{ height: 160 }} />
            </div>
          )}

          {selectedId && !detailLoading && detail && (
            <>
              <h2 className="insp-title">{detail.title}</h2>

              <div className="links">
                {detail.trdizin_url && (
                  <a className="link" href={detail.trdizin_url} target="_blank" rel="noreferrer">
                    TRDizin kaydı
                  </a>
                )}
                {detail.pdf_url && (
                  <a className="link" href={detail.pdf_url} target="_blank" rel="noreferrer">
                    PDF indir
                  </a>
                )}
              </div>

              <div className="tabs">
                <button className={tab === "ozet" ? "on" : ""} onClick={() => setTab("ozet")}>
                  Özet
                </button>
                <button className={tab === "skor" ? "on" : ""} onClick={() => setTab("skor")}>
                  Skorlar
                </button>
                <button className={tab === "meta" ? "on" : ""} onClick={() => setTab("meta")}>
                  Künye
                </button>
              </div>

              {tab === "ozet" && <p className="abstract">{detail.ozet || "Özet bulunmuyor."}</p>}

              {tab === "skor" && (
                <div>
                  {selected ? (
                    <>
                      <div className="metric">
                        <div className="metric-head">
                          <span>Reranker (BGE) güven skoru</span>
                          <b>{selected.rerank_score.toFixed(4)}</b>
                        </div>
                        <div className="track lg">
                          <div
                            className="fill rerank"
                            style={{ width: `${pct(selected.rerank_score, 1)}%` }}
                          />
                        </div>
                        <div className="metric-note">
                          Eşik {data?.stats.reranker_threshold.toFixed(2)} — altı elenir.
                        </div>
                      </div>

                      <div className="metric">
                        <div className="metric-head">
                          <span>
                            Vektör benzerliği
                            {selected.vector_rank ? ` · sıra #${selected.vector_rank}` : ""}
                          </span>
                          <b>{selected.vector_score ? selected.vector_score.toFixed(4) : "—"}</b>
                        </div>
                        <div className="track lg">
                          <div
                            className="fill vec"
                            style={{ width: `${pct(selected.vector_score, 1)}%` }}
                          />
                        </div>
                        <div className="metric-note">MiniLM 384 boyutlu kosinüs benzerliği.</div>
                      </div>

                      <div className="metric">
                        <div className="metric-head">
                          <span>
                            BM25 skoru
                            {selected.bm25_rank ? ` · sıra #${selected.bm25_rank}` : ""}
                          </span>
                          <b>{Number(selected.bm25_score).toFixed(3)}</b>
                        </div>
                        <div className="track lg">
                          <div
                            className="fill bm"
                            style={{ width: `${pct(selected.bm25_score, maxBm25)}%` }}
                          />
                        </div>
                        <div className="metric-note">
                          Lemmatize gövde üzerinde terim eşleşmesi.
                          {selected.bm25_score > 0 && !selected.bm25_rank
                            ? " Bu makale BM25 ilk 50 listesine girmedi; skor tam korpustan hesaplandı."
                            : ""}
                          {selected.bm25_score === 0
                            ? " Sorgu terimleri bu makalede hiç geçmiyor; sonuç vektör benzerliğinden geldi."
                            : ""}
                        </div>
                      </div>

                      <div className="metric">
                        <div className="metric-head">
                          <span>RRF füzyon skoru</span>
                          <b>{selected.rrf_score.toFixed(5)}</b>
                        </div>
                        <div className="metric-note">
                          Vektör ağırlığı 0.40 · BM25 ağırlığı 0.60 · k = 60
                        </div>
                      </div>

                      <div className="metric">
                        <div className="metric-head">
                          <span>Okunabilirlik ({readabilityNote(detail.readability_score)})</span>
                          <b>{detail.readability_score.toFixed(1)}</b>
                        </div>
                        <div className="track lg">
                          <div
                            className="fill vec"
                            style={{ width: `${pct(detail.readability_score, 100)}%` }}
                          />
                        </div>
                      </div>

                      <div className="metric">
                        <div className="metric-head">
                          <span>Sözcük çeşitliliği (TTR)</span>
                          <b>{detail.ttr.toFixed(3)}</b>
                        </div>
                        <div className="track lg">
                          <div className="fill bm" style={{ width: `${pct(detail.ttr, 1)}%` }} />
                        </div>
                        <div className="metric-note">
                          Farklı sözcük / toplam sözcük oranı — yüksek değer zengin sözcük dağarcığı.
                        </div>
                      </div>
                    </>
                  ) : (
                    <div className="metric-note">Skor bilgisi bu makale için mevcut değil.</div>
                  )}
                </div>
              )}

              {tab === "meta" && (
                <dl className="kv">
                  <dt>Yazarlar</dt>
                  <dd>{detail.yazarlar || "—"}</dd>
                  <dt>Yıl</dt>
                  <dd>{detail.yayin_yili || "—"}</dd>
                  <dt>Dergi</dt>
                  <dd>{detail.dergi_adi || "—"}</dd>
                  <dt>Alan</dt>
                  <dd>{detail.discipline || "—"}</dd>
                  <dt>Dil</dt>
                  <dd>{(detail.detected_lang || "tr").toUpperCase()}</dd>
                  <dt>TRDizin ID</dt>
                  <dd>{detail.yayin_id || "—"}</dd>
                  <dt>Kayıt ID</dt>
                  <dd>{detail.id}</dd>
                </dl>
              )}
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
