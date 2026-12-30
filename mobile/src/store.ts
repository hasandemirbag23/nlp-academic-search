import type { SearchResult } from "./api";

/** Detay ekranı skorları arama yanıtından okur; /article endpoint'i skor döndürmez. */
interface Snapshot {
  byId: Map<string, { item: SearchResult; rank: number }>;
  maxBm25: number;
  threshold: number;
}

let snapshot: Snapshot = { byId: new Map(), maxBm25: 1, threshold: 0 };

export function setLastResults(results: SearchResult[], threshold: number) {
  const byId = new Map<string, { item: SearchResult; rank: number }>();
  results.forEach((item, i) => byId.set(item.id, { item, rank: i + 1 }));
  snapshot = {
    byId,
    maxBm25: Math.max(0.0001, ...results.map((r) => Number(r.bm25_score) || 0)),
    threshold,
  };
}

export function getResultScores(id: string) {
  const hit = snapshot.byId.get(id);
  return hit
    ? { ...hit, maxBm25: snapshot.maxBm25, threshold: snapshot.threshold }
    : null;
}
