export type SearchType = "hybrid" | "semantic" | "bm25";

export interface SearchResult {
  id: string;
  title: string;
  yayin_id: string;
  rrf_score: number;
  rerank_score: number;
  bm25_score: number;
  vector_score: number;
  bm25_rank: number | null;
  vector_rank: number | null;
  readability_score: number;
  ttr: number;
  discipline: string;
  detected_lang: string;
  summary_preview: string;
  ozet_length: number;
  yayin_yili: string;
  dergi_adi: string;
  yazarlar: string;
  trdizin_url: string;
  pdf_url: string;
  doi_url: string;
}

export interface SearchStats {
  expanded_queries: string[];
  bm25_candidates: number;
  vector_candidates: number;
  fused_candidates: number;
  after_filters: number;
  reranked: number;
  elapsed_ms: number;
  reranker_threshold: number;
}

export interface SearchResponse {
  query: string;
  search_type: string;
  total_results: number;
  results: SearchResult[];
  stats: SearchStats;
}

export interface ArticleDetail {
  id: string;
  title: string;
  ozet: string;
  yazarlar: string;
  yayin_yili: string;
  dergi_adi: string;
  discipline: string;
  detected_lang: string;
  yayin_id: string;
  doi: string;
  readability_score: number;
  ttr: number;
  trdizin_url: string;
  pdf_url: string;
  doi_url: string;
}

export interface SearchParams {
  query: string;
  top_k: number;
  search_type: SearchType;
  lang_filter?: string;
  min_year?: number;
  max_year?: number;
}

const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8001";

export async function searchArticles(params: SearchParams): Promise<SearchResponse> {
  const res = await fetch(`${API_BASE}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      top_k: params.top_k,
      search_type: params.search_type,
      lang_filter: params.lang_filter || null,
      min_year: params.min_year ?? null,
      max_year: params.max_year ?? null,
    }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(detail || `Arama hatası (${res.status})`);
  }
  return res.json();
}

export async function fetchArticle(id: string): Promise<ArticleDetail> {
  const res = await fetch(`${API_BASE}/article/${encodeURIComponent(id)}`);
  if (!res.ok) {
    throw new Error(`Makale yüklenemedi (${res.status})`);
  }
  return res.json();
}

export async function healthCheck(): Promise<{ indexed_articles?: number; status?: string }> {
  const res = await fetch(`${API_BASE}/`);
  if (!res.ok) throw new Error("API yanıt vermiyor");
  return res.json();
}
