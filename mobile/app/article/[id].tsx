import { useEffect, useMemo, useState } from "react";
import {
  ActivityIndicator,
  Pressable,
  ScrollView,
  Share,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { Stack, useLocalSearchParams } from "expo-router";
import { Ionicons } from "@expo/vector-icons";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { fetchArticle, openExternalUrl, type ArticleDetail } from "../../src/api";
import { getResultScores } from "../../src/store";
import { pct, radius, readabilityNote, useTheme, type ThemeColors } from "../../src/theme";
import { Tag, Track } from "../../src/ui";

type Tab = "ozet" | "skor" | "meta";

export default function ArticleScreen() {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  const params = useLocalSearchParams<{ id: string }>();
  const id = String(params.id ?? "");
  const insets = useSafeAreaInsets();
  const [detail, setDetail] = useState<ArticleDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [tab, setTab] = useState<Tab>("ozet");
  const [reload, setReload] = useState(0);

  const scores = useMemo(() => getResultScores(id), [id]);

  useEffect(() => {
    let cancelled = false;
    if (!id) return;
    setLoading(true);
    setError(null);
    fetchArticle(id)
      .then((d) => !cancelled && setDetail(d))
      .catch((e) => !cancelled && setError(e instanceof Error ? e.message : String(e)))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [id, reload]);

  if (loading) {
    return (
      <View style={styles.center}>
        <ActivityIndicator color={colors.teal} size="large" />
      </View>
    );
  }

  if (error || !detail) {
    return (
      <View style={styles.center}>
        <Ionicons name="alert-circle-outline" size={34} color={colors.rose} />
        <Text style={styles.errText}>{error || "Makale bulunamadı"}</Text>
        <Pressable style={styles.retry} onPress={() => setReload((n) => n + 1)}>
          <Text style={styles.retryText}>Tekrar dene</Text>
        </Pressable>
      </View>
    );
  }

  const shareUrl = detail.doi_url || detail.trdizin_url;

  return (
    <>
      <Stack.Screen
        options={{
          headerRight: shareUrl
            ? () => (
                <Pressable
                  hitSlop={10}
                  onPress={() => Share.share({ message: `${detail.title}\n${shareUrl}` })}
                >
                  <Ionicons name="share-outline" size={21} color={colors.teal} />
                </Pressable>
              )
            : undefined,
        }}
      />
      <ScrollView
        style={styles.root}
        contentContainerStyle={[styles.content, { paddingBottom: insets.bottom + 32 }]}
      >
        <View style={styles.heroCard}>
          <View style={styles.heroGlow} />
          <View style={styles.tags}>
            {scores ? (
              <View style={styles.rankPill}>
                <Text style={styles.rankPillText}>#{scores.rank}</Text>
              </View>
            ) : null}
            <Tag label={detail.yayin_yili || "yıl yok"} tone="teal" />
            <Tag label={(detail.detected_lang || "tr").toUpperCase()} />
            {scores ? (
              <Tag
                label={`Rerank ${Number(scores.item.rerank_score).toFixed(3)}`}
                tone="teal"
              />
            ) : null}
          </View>

          <Text style={styles.title}>{detail.title}</Text>

          {detail.yazarlar ? (
            <Text style={styles.authors} numberOfLines={2}>
              {detail.yazarlar}
            </Text>
          ) : null}
          <Text style={styles.journalLine} numberOfLines={1}>
            {detail.dergi_adi || "Dergi yok"}
            {detail.discipline ? ` · ${detail.discipline}` : ""}
          </Text>

          <View style={styles.links}>
            {detail.trdizin_url ? (
              <LinkBtn label="TRDizin" icon="globe-outline" url={detail.trdizin_url} />
            ) : null}
            {detail.pdf_url ? (
              <LinkBtn label="PDF" icon="document-outline" url={detail.pdf_url} />
            ) : null}
            {detail.doi_url ? (
              <LinkBtn label="DOI" icon="link-outline" url={detail.doi_url} />
            ) : null}
          </View>
        </View>

        <View style={styles.tabs}>
          <TabBtn label="Özet" on={tab === "ozet"} onPress={() => setTab("ozet")} />
          <TabBtn label="Skorlar" on={tab === "skor"} onPress={() => setTab("skor")} />
          <TabBtn label="Künye" on={tab === "meta"} onPress={() => setTab("meta")} />
        </View>

        {tab === "ozet" ? (
          <View style={styles.panel}>
            <Text style={styles.abstract} selectable>
              {detail.ozet || "Özet bulunmuyor."}
            </Text>
          </View>
        ) : null}

        {tab === "skor" ? (
          <View>
            {scores ? (
              <>
                <Metric
                  title="Reranker (BGE) güven skoru"
                  value={Number(scores.item.rerank_score).toFixed(4)}
                  percent={pct(Number(scores.item.rerank_score), 1)}
                  color={colors.teal}
                  note={`Eşik ${scores.threshold.toFixed(2)} — altı elenir.`}
                />
                <Metric
                  title={`Vektör benzerliği${
                    scores.item.vector_rank ? ` · sıra #${scores.item.vector_rank}` : ""
                  }`}
                  value={
                    scores.item.vector_score ? Number(scores.item.vector_score).toFixed(4) : "—"
                  }
                  percent={pct(Number(scores.item.vector_score), 1)}
                  color={colors.blue}
                  note="MiniLM 384 boyutlu kosinüs benzerliği."
                />
                <Metric
                  title={`BM25 skoru${
                    scores.item.bm25_rank ? ` · sıra #${scores.item.bm25_rank}` : ""
                  }`}
                  value={Number(scores.item.bm25_score).toFixed(3)}
                  percent={pct(Number(scores.item.bm25_score), scores.maxBm25)}
                  color={colors.amber}
                  note={bm25Note(Number(scores.item.bm25_score), scores.item.bm25_rank)}
                />
                <Metric
                  title="RRF füzyon skoru"
                  value={Number(scores.item.rrf_score).toFixed(5)}
                  note="Vektör ağırlığı 0.40 · BM25 ağırlığı 0.60 · k = 60"
                />
              </>
            ) : (
              <Text style={styles.note}>
                Arama skorları bu makale için mevcut değil (yeniden arama yapın).
              </Text>
            )}
            <Metric
              title={`Okunabilirlik (${readabilityNote(detail.readability_score)})`}
              value={detail.readability_score.toFixed(1)}
              percent={pct(detail.readability_score, 100)}
              color={colors.blue}
            />
            <Metric
              title="Sözcük çeşitliliği (TTR)"
              value={detail.ttr.toFixed(3)}
              percent={pct(detail.ttr, 1)}
              color={colors.amber}
              note="Farklı sözcük / toplam sözcük oranı — yüksek değer zengin sözcük dağarcığı."
            />
          </View>
        ) : null}

        {tab === "meta" ? (
          <View style={styles.kv}>
            <KV k="Yazarlar" v={detail.yazarlar} />
            <KV k="Yıl" v={detail.yayin_yili} />
            <KV k="Dergi" v={detail.dergi_adi} />
            <KV k="Alan" v={detail.discipline} />
            <KV k="Dil" v={(detail.detected_lang || "tr").toUpperCase()} />
            <KV k="DOI" v={detail.doi} />
            <KV k="TRDizin ID" v={detail.yayin_id} />
            <KV k="Kayıt ID" v={detail.id} last />
          </View>
        ) : null}
      </ScrollView>
    </>
  );
}

function bm25Note(score: number, rank: number | null): string {
  let n = "Lemmatize gövde üzerinde terim eşleşmesi.";
  if (score > 0 && !rank)
    n += " Bu makale BM25 ilk 50 listesine girmedi; skor tam korpustan hesaplandı.";
  if (score === 0)
    n += " Sorgu terimleri bu makalede hiç geçmiyor; sonuç vektör benzerliğinden geldi.";
  return n;
}

function Metric({
  title,
  value,
  percent,
  color,
  note,
}: {
  title: string;
  value: string;
  percent?: number;
  color?: string;
  note?: string;
}) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  return (
    <View style={styles.metric}>
      <View style={styles.metricHead}>
        <Text style={styles.metricTitle}>{title}</Text>
        <Text style={styles.metricValue}>{value}</Text>
      </View>
      {percent !== undefined && color ? <Track percent={percent} color={color} large /> : null}
      {note ? <Text style={styles.note}>{note}</Text> : null}
    </View>
  );
}

function KV({ k, v, last }: { k: string; v?: string; last?: boolean }) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  return (
    <View style={[styles.kvRow, last && { borderBottomWidth: 0 }]}>
      <Text style={styles.kvKey}>{k}</Text>
      <Text style={styles.kvVal} selectable>
        {v || "—"}
      </Text>
    </View>
  );
}

function TabBtn({ label, on, onPress }: { label: string; on: boolean; onPress: () => void }) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  return (
    <Pressable style={[styles.tab, on && styles.tabOn]} onPress={onPress}>
      <Text style={[styles.tabText, on && styles.tabTextOn]}>{label}</Text>
    </Pressable>
  );
}

function LinkBtn({
  label,
  url,
  icon,
}: {
  label: string;
  url: string;
  icon: keyof typeof Ionicons.glyphMap;
}) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  return (
    <Pressable
      style={({ pressed }) => [styles.link, pressed && styles.linkPressed]}
      onPress={() => {
        openExternalUrl(url).catch(() => undefined);
      }}
    >
      <Ionicons name={icon} size={14} color={colors.teal} />
      <Text style={styles.linkText}>{label}</Text>
    </Pressable>
  );
}

function makeStyles(colors: ThemeColors) {
  return StyleSheet.create({
    root: { flex: 1, backgroundColor: colors.bg },
    center: {
      flex: 1,
      backgroundColor: colors.bg,
      alignItems: "center",
      justifyContent: "center",
      padding: 24,
      gap: 12,
    },
    errText: { color: colors.roseText, textAlign: "center", fontSize: 14 },
    retry: {
      paddingHorizontal: 16,
      paddingVertical: 10,
      borderRadius: radius.sm,
      borderWidth: 1,
      borderColor: colors.line2,
      backgroundColor: colors.bg2,
    },
    retryText: { color: colors.ink, fontWeight: "600" },
    content: { paddingHorizontal: 16, paddingTop: 12 },
    heroCard: {
      backgroundColor: colors.bg1,
      borderRadius: 22,
      borderWidth: 1,
      borderColor: colors.line,
      padding: 16,
      overflow: "hidden",
      marginBottom: 4,
    },
    heroGlow: {
      position: "absolute",
      right: -40,
      top: -50,
      width: 160,
      height: 160,
      borderRadius: 80,
      backgroundColor: colors.tealSoft,
    },
    tags: { flexDirection: "row", flexWrap: "wrap", gap: 6, alignItems: "center" },
    rankPill: {
      backgroundColor: colors.tealSoft,
      borderWidth: 1,
      borderColor: colors.tealLine,
      borderRadius: 8,
      paddingHorizontal: 8,
      paddingVertical: 3,
    },
    rankPillText: { color: colors.teal, fontSize: 12, fontWeight: "800" },
    title: {
      color: colors.ink,
      fontSize: 22,
      fontWeight: "800",
      lineHeight: 29,
      marginTop: 12,
    },
    authors: { color: colors.ink2, fontSize: 13, marginTop: 8, fontWeight: "600" },
    journalLine: { color: colors.ink3, fontSize: 12, marginTop: 4 },
    links: { flexDirection: "row", flexWrap: "wrap", gap: 8, marginTop: 16 },
    link: {
      flexDirection: "row",
      alignItems: "center",
      gap: 6,
      paddingHorizontal: 14,
      paddingVertical: 10,
      borderRadius: radius.pill,
      borderWidth: 1,
      borderColor: colors.line,
      backgroundColor: colors.bg2,
    },
    linkPressed: { borderColor: colors.tealLine, backgroundColor: colors.tealSoft },
    linkText: { color: colors.ink, fontSize: 13, fontWeight: "700" },
    tabs: {
      flexDirection: "row",
      gap: 6,
      marginTop: 16,
      marginBottom: 12,
      backgroundColor: colors.bg2,
      borderRadius: radius.pill,
      padding: 4,
      borderWidth: 1,
      borderColor: colors.line,
    },
    tab: {
      flex: 1,
      paddingVertical: 10,
      borderRadius: radius.pill,
      alignItems: "center",
    },
    tabOn: { backgroundColor: colors.teal },
    tabText: { color: colors.ink3, fontSize: 13, fontWeight: "700" },
    tabTextOn: { color: colors.tealInk, fontWeight: "800" },
    panel: {
      backgroundColor: colors.bg1,
      borderRadius: 18,
      borderWidth: 1,
      borderColor: colors.line,
      padding: 16,
    },
    abstract: { color: colors.ink, fontSize: 15, lineHeight: 25 },
    metric: {
      backgroundColor: colors.bg1,
      borderWidth: 1,
      borderColor: colors.line,
      borderRadius: 18,
      padding: 14,
      marginBottom: 10,
    },
    metricHead: {
      flexDirection: "row",
      justifyContent: "space-between",
      alignItems: "baseline",
      gap: 10,
      marginBottom: 8,
    },
    metricTitle: { flex: 1, color: colors.ink2, fontSize: 13, fontWeight: "600" },
    metricValue: { color: colors.ink, fontSize: 14, fontWeight: "800" },
    note: { color: colors.ink3, fontSize: 12, lineHeight: 17, marginTop: 8 },
    kv: {
      backgroundColor: colors.bg1,
      borderWidth: 1,
      borderColor: colors.line,
      borderRadius: 18,
      paddingHorizontal: 14,
    },
    kvRow: {
      flexDirection: "row",
      gap: 12,
      paddingVertical: 11,
      borderBottomWidth: StyleSheet.hairlineWidth,
      borderBottomColor: colors.line2,
    },
    kvKey: {
      width: 86,
      color: colors.ink3,
      fontSize: 11,
      letterSpacing: 0.6,
      textTransform: "uppercase",
      paddingTop: 2,
      fontWeight: "700",
    },
    kvVal: { flex: 1, color: colors.ink, fontSize: 14, lineHeight: 20, fontWeight: "500" },
  });
}
