import { Alert, Linking } from "react-native";
import { getApiBase } from "./config";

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

const TIMEOUT_MS = 120_000;

async function fetchJson(path: string, init?: RequestInit): Promise<Response> {
  const base = await getApiBase();
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), TIMEOUT_MS);
  try {
    return await fetch(`${base}${path}`, {
      ...init,
      signal: ctrl.signal,
    });
  } finally {
    clearTimeout(timer);
  }
}

export async function healthCheck(): Promise<{
  indexed_articles?: number;
  status?: string;
  service?: string;
}> {
  const res = await fetchJson("/");
  if (!res.ok) throw new Error(`API yanıt vermiyor (${res.status})`);
  return res.json();
}

export async function searchArticles(
  params: SearchParams
): Promise<SearchResponse> {
  const res = await fetchJson("/search", {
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
  const res = await fetchJson(`/article/${encodeURIComponent(id)}`);
  if (!res.ok) throw new Error(`Makale yüklenemedi (${res.status})`);
  return res.json();
}

/** Telefon Safari: 127.0.0.1 Mac'i göstermez → API host'una çevir. */
export async function resolveOpenableUrl(url: string): Promise<string> {
  const raw = (url || "").trim();
  if (!raw) return "";
  try {
    const u = new URL(raw);
    if (u.hostname !== "127.0.0.1" && u.hostname !== "localhost") {
      return raw;
    }
    const base = new URL(await getApiBase());
    u.protocol = base.protocol;
    u.hostname = base.hostname;
    if (u.port === "8766" || u.pathname.startsWith("/pdf/")) {
      u.port = base.port;
    }
    return u.toString();
  } catch {
    return raw;
  }
}

export async function openExternalUrl(url: string): Promise<void> {
  const target = await resolveOpenableUrl(url);
  if (!target) {
    Alert.alert("Link yok", "Bu makale için bağlantı bulunamadı.");
    return;
  }
  try {
    // canOpenURL kullanma: iOS’ta https için false dönebilir
    await Linking.openURL(target);
  } catch (e) {
    Alert.alert(
      "Link açılamadı",
      `${target}\n\n${e instanceof Error ? e.message : String(e)}`
    );
  }
}
