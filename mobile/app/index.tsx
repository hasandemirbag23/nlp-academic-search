import {useCallback, useEffect, useMemo, useRef, useState} from "react";
import {ActivityIndicator, FlatList, Keyboard, KeyboardAvoidingView, Modal, Platform, Pressable, RefreshControl, ScrollView, StyleSheet, Text, TextInput, View} from "react-native";
import {useFocusEffect, useRouter} from "expo-router";
import {Ionicons} from "@expo/vector-icons";
import {useSafeAreaInsets} from "react-native-safe-area-context";
import {healthCheck, searchArticles, type SearchResponse, type SearchResult, type SearchType} from "../src/api";
import {setLastResults} from "../src/store";
import {MiniBar, ScoreChip, Tag} from "../src/ui";
import {pct, radius, useTheme, type ThemeColors} from "../src/theme";

const MODES: {
  id: SearchType;
  label: string;
  note: string;
  icon: keyof typeof Ionicons.glyphMap;
}[] = [
  { id: "hybrid", label: "Hibrit", note: "BM25 + vektör + rerank", icon: "git-merge-outline" },
  { id: "semantic", label: "Semantik", note: "MiniLM benzerlik", icon: "planet-outline" },
  { id: "bm25", label: "Sözlüksel", note: "Terim eşleşmesi", icon: "text-outline" },
];

const LANGS = [
  { id: "", label: "Tümü" },
  { id: "tr", label: "Türkçe" },
  { id: "en", label: "İngilizce" },
];

const TOP_K_OPTIONS = [5, 10, 20, 30, 50];

const YEAR_PRESETS = [
  { label: "Son 2 yıl", min: "2025" },
  { label: "Son 5 yıl", min: "2022" },
  { label: "2015+", min: "2015" },
];

const EXAMPLES = [
  "derin öğrenme ile tıbbi görüntü analizi",
  "yapay zeka ve hukuk",
  "iklim değişikliği tarım",
  "öğretmen tükenmişliği",
];

interface Filters {
  lang: string;
  minYear: string;
  maxYear: string;
  topK: number;
}

const DEFAULT_FILTERS: Filters = { lang: "", minYear: "", maxYear: "", topK: 30 };

export default function SearchScreen() {
  const router = useRouter();
  const insets = useSafeAreaInsets();
  const { colors, mode: themeMode, toggle } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  const listRef = useRef<FlatList<SearchResult>>(null);

  const [query, setQuery] = useState("");
  const [mode, setMode] = useState<SearchType>("hybrid");
  const [filters, setFilters] = useState<Filters>(DEFAULT_FILTERS);
  const [filterOpen, setFilterOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<SearchResponse | null>(null);
  const [apiUp, setApiUp] = useState<boolean | null>(null);
  const [indexed, setIndexed] = useState<number | null>(null);
  const [kbOpen, setKbOpen] = useState(false);

  useEffect(() => {
    const showEvt = Platform.OS === "ios" ? "keyboardWillShow" : "keyboardDidShow";
    const hideEvt = Platform.OS === "ios" ? "keyboardWillHide" : "keyboardDidHide";
    const show = Keyboard.addListener(showEvt, () => setKbOpen(true));
    const hide = Keyboard.addListener(hideEvt, () => setKbOpen(false));
    return () => {
      show.remove();
      hide.remove();
    };
  }, []);

  useFocusEffect(
    useCallback(() => {
      let cancelled = false;
      (async () => {
        try {
          // Bayat IP varsa Expo LAN ile yenile
          const { clearApiBaseCache, getApiBase, setApiBase, suggestedApiBase } =
            await import("../src/config");
          const current = await getApiBase();
          const suggested = suggestedApiBase();
          // Sadece bilinen bayat varsayılanı düzelt
          if (current.includes("192.168.1.112") && suggested) {
            clearApiBaseCache();
            await setApiBase(suggested);
          }
          const h = await healthCheck();
          if (cancelled) return;
          setApiUp(true);
          setIndexed(h.indexed_articles ?? null);
        } catch {
          if (!cancelled) setApiUp(false);
        }
      })();
      return () => {
        cancelled = true;
      };
    }, [])
  );

  const runSearch = useCallback(
    async (opts?: { q?: string; mode?: SearchType; filters?: Filters }) => {
      const q = (opts?.q ?? query).trim();
      if (!q) return;
      const m = opts?.mode ?? mode;
      const f = opts?.filters ?? filters;
      Keyboard.dismiss();
      setLoading(true);
      setError(null);
      try {
        const res = await searchArticles({
          query: q,
          top_k: f.topK,
          search_type: m,
          lang_filter: f.lang || undefined,
          min_year: f.minYear ? parseInt(f.minYear, 10) : undefined,
          max_year: f.maxYear ? parseInt(f.maxYear, 10) : undefined,
        });
        setLastResults(res.results, res.stats?.reranker_threshold ?? 0);
        setData(res);
        setApiUp(true);
        listRef.current?.scrollToOffset({ offset: 0, animated: false });
      } catch (e) {
        setData(null);
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    [query, mode, filters]
  );

  const onModeChange = (m: SearchType) => {
    setMode(m);
    if (data) runSearch({ mode: m });
  };

  const results = data?.results ?? [];
  const maxBm25 = useMemo(
    () => Math.max(0.0001, ...results.map((r) => Number(r.bm25_score) || 0)),
    [results]
  );

  const activeCount =
    (filters.lang ? 1 : 0) +
    (filters.minYear || filters.maxYear ? 1 : 0) +
    (filters.topK !== DEFAULT_FILTERS.topK ? 1 : 0);

  const clearFilter = (kind: "lang" | "year" | "topK") => {
    const next =
      kind === "lang"
        ? { ...filters, lang: "" }
        : kind === "year"
          ? { ...filters, minYear: "", maxYear: "" }
          : { ...filters, topK: DEFAULT_FILTERS.topK };
    setFilters(next);
    if (data) runSearch({ filters: next });
  };

  const header = (
    <View style={[styles.header, { paddingTop: insets.top + 6 }]}>
      <View style={styles.hero}>
        <View style={styles.heroBlob} />
        <View style={styles.topBar}>
          <View style={styles.brandRow}>
            <View style={styles.logoMark}>
              <Ionicons name="library" size={20} color={colors.tealInk} />
            </View>
            <View style={{ flex: 1 }}>
              <Text style={styles.logoTitle}>Akademik Arama</Text>
              <Text style={styles.logoSub}>TRDIZIN · HİBRİT NLP</Text>
            </View>
          </View>
          <View style={styles.topActions}>
            <Pressable hitSlop={10} style={styles.iconBtn} onPress={toggle}>
              <Ionicons
                name={themeMode === "dark" ? "sunny-outline" : "moon-outline"}
                size={18}
                color={colors.ink2}
              />
            </Pressable>
            <Pressable
              hitSlop={10}
              style={styles.iconBtn}
              onPress={() => router.push("/settings")}
            >
              <Ionicons name="settings-outline" size={18} color={colors.ink2} />
            </Pressable>
          </View>
        </View>

        <View style={styles.statsRow}>
          <View style={styles.statCard}>
            <Text style={styles.statValue}>
              {indexed != null ? indexed.toLocaleString("tr-TR") : "—"}
            </Text>
            <Text style={styles.statLabel}>indeksli makale</Text>
          </View>
          <View style={styles.statCard}>
            <View style={styles.statStatusRow}>
              <View
                style={[
                  styles.dot,
                  apiUp === false && styles.dotOff,
                  apiUp === null && styles.dotWait,
                ]}
              />
              <Text style={styles.statValueSm}>
                {apiUp === null ? "…" : apiUp ? "Online" : "Kapalı"}
              </Text>
            </View>
            <Text style={styles.statLabel}>API durumu</Text>
          </View>
          <View style={styles.statCard}>
            <Text style={styles.statValueSm}>
              {MODES.find((m) => m.id === mode)?.label ?? "Hibrit"}
            </Text>
            <Text style={styles.statLabel}>aktif motor</Text>
          </View>
        </View>
      </View>

      <Text style={styles.blockTitle}>Arama motoru</Text>
      <View style={styles.modeGrid}>
        {MODES.map((m) => {
          const on = mode === m.id;
          return (
            <Pressable
              key={m.id}
              style={[styles.modeCard, on && styles.modeCardOn]}
              onPress={() => onModeChange(m.id)}
            >
              <View style={[styles.modeIcon, on && styles.modeIconOn]}>
                <Ionicons name={m.icon} size={18} color={on ? colors.tealInk : colors.teal} />
              </View>
              <Text style={[styles.modeCardLabel, on && styles.modeCardLabelOn]}>{m.label}</Text>
              <Text style={styles.modeCardNote} numberOfLines={2}>
                {m.note}
              </Text>
            </Pressable>
          );
        })}
      </View>

      <View style={styles.filterRow}>
        <Pressable style={styles.filterBtn} onPress={() => setFilterOpen(true)}>
          <Ionicons name="options-outline" size={15} color={colors.teal} />
          <Text style={styles.filterBtnText}>Filtreler</Text>
          {activeCount ? (
            <View style={styles.badgeCount}>
              <Text style={styles.badgeCountText}>{activeCount}</Text>
            </View>
          ) : null}
        </Pressable>
        {LANGS.filter((l) => l.id).map((l) => (
          <Pressable
            key={l.id}
            style={[styles.quickPill, filters.lang === l.id && styles.quickPillOn]}
            onPress={() => {
              const next = {
                ...filters,
                lang: filters.lang === l.id ? "" : l.id,
              };
              setFilters(next);
              if (data) runSearch({ filters: next });
            }}
          >
            <Text
              style={[styles.quickPillText, filters.lang === l.id && styles.quickPillTextOn]}
            >
              {l.label}
            </Text>
          </Pressable>
        ))}
        {filters.minYear || filters.maxYear ? (
          <FilterChip
            label={`${filters.minYear || "…"} – ${filters.maxYear || "…"}`}
            onClear={() => clearFilter("year")}
          />
        ) : null}
        {filters.topK !== DEFAULT_FILTERS.topK ? (
          <FilterChip label={`${filters.topK} sonuç`} onClear={() => clearFilter("topK")} />
        ) : null}
      </View>

      {error ? (
        <View style={styles.err}>
          <Ionicons name="alert-circle" size={17} color={colors.rose} />
          <Text style={styles.errText} numberOfLines={5}>
            {error}
          </Text>
        </View>
      ) : null}

      {data?.stats && !loading ? (
        <View style={styles.telePanel}>
          <Text style={styles.blockTitle}>Bu arama</Text>
          <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.teleRow}>
            <Tele label="Sonuç" value={String(data.total_results)} />
            <Tele label="Süre" value={`${(data.stats.elapsed_ms / 1000).toFixed(2)}s`} />
            <Tele label="BM25" value={String(data.stats.bm25_candidates)} />
            <Tele label="Vektör" value={String(data.stats.vector_candidates)} />
            <Tele label="Füzyon" value={String(data.stats.fused_candidates)} />
            <Tele label="Eşik" value={data.stats.reranker_threshold.toFixed(2)} />
          </ScrollView>
          {data.stats.expanded_queries.length > 1 ? (
            <View style={styles.expandBox}>
              <Text style={styles.expandLabel}>Sorgu genişletme</Text>
              <View style={styles.expandChips}>
                {data.stats.expanded_queries.map((q) => (
                  <View key={q} style={styles.qchip}>
                    <Text style={styles.qchipText}>{q}</Text>
                  </View>
                ))}
              </View>
            </View>
          ) : null}
        </View>
      ) : null}

      {results.length > 0 && !loading ? (
        <Text style={[styles.blockTitle, { marginTop: 8 }]}>
          Sonuçlar · {results.length}
        </Text>
      ) : null}
    </View>
  );

  const empty = loading ? (
    <View style={styles.skeletonWrap}>
      {[0, 1, 2, 3].map((i) => (
        <View key={i} style={styles.sk}>
          <View style={[styles.skLine, { width: "80%" }]} />
          <View style={[styles.skLine, { width: "55%" }]} />
          <View style={styles.skBars}>
            <View style={styles.skBar} />
            <View style={styles.skBar} />
            <View style={styles.skBar} />
          </View>
        </View>
      ))}
    </View>
  ) : data ? (
    <View style={styles.empty}>
      <View style={styles.emptyIcon}>
        <Ionicons name="file-tray-outline" size={28} color={colors.teal} />
      </View>
      <Text style={styles.emptyTitle}>Eşleşen makale yok</Text>
      <Text style={styles.emptyText}>
        Rerank eşiğini geçen sonuç çıkmadı. Dil/yıl filtresini kaldır veya hibrit moda geç.
      </Text>
      <View style={styles.emptyTips}>
        <Text style={styles.emptyTip}>· Filtreleri sıfırla</Text>
        <Text style={styles.emptyTip}>· Daha genel bir sorgu dene</Text>
        <Text style={styles.emptyTip}>· top‑k değerini yükselt</Text>
      </View>
    </View>
  ) : (
    <View style={styles.empty}>
      <View style={styles.featureRow}>
        <View style={styles.featureCard}>
          <Ionicons name="flash-outline" size={22} color={colors.teal} />
          <Text style={styles.featureTitle}>Hibrit</Text>
          <Text style={styles.featureText}>BM25 + vektör + BGE</Text>
        </View>
        <View style={styles.featureCard}>
          <Ionicons name="language-outline" size={22} color={colors.blue} />
          <Text style={styles.featureTitle}>TR ↔ EN</Text>
          <Text style={styles.featureText}>Sorgu genişletme</Text>
        </View>
        <View style={styles.featureCard}>
          <Ionicons name="document-text-outline" size={22} color={colors.amber} />
          <Text style={styles.featureTitle}>PDF</Text>
          <Text style={styles.featureText}>Canlı erişim</Text>
        </View>
      </View>
      <Text style={styles.emptyTitle}>Ne aramak istersin?</Text>
      <Text style={styles.emptyText}>
        Örneklere dokun veya alttaki turuncu çubuğa yaz — hibrit motor BM25 + vektör birleştirir.
      </Text>
      <View style={styles.examples}>
        {EXAMPLES.map((ex) => (
          <Pressable
            key={ex}
            style={({ pressed }) => [styles.example, pressed && styles.pressed]}
            onPress={() => {
              setQuery(ex);
              runSearch({ q: ex });
            }}
          >
            <View style={styles.exampleIcon}>
              <Ionicons name="sparkles-outline" size={16} color={colors.teal} />
            </View>
            <Text style={styles.exampleText}>{ex}</Text>
            <Ionicons name="arrow-forward" size={14} color={colors.ink3} />
          </Pressable>
        ))}
      </View>
    </View>
  );

  return (
    <KeyboardAvoidingView
      style={styles.root}
      behavior={Platform.OS === "ios" ? "padding" : undefined}
      keyboardVerticalOffset={0}
    >
      <FlatList
        ref={listRef}
        style={{ flex: 1 }}
        data={loading ? [] : results}
        keyExtractor={(item) => item.id}
        ListHeaderComponent={header}
        ListEmptyComponent={empty}
        keyboardShouldPersistTaps="handled"
        keyboardDismissMode="on-drag"
        contentContainerStyle={{ paddingBottom: 20 }}
        ItemSeparatorComponent={() => <View style={{ height: 10 }} />}
        refreshControl={
          data ? (
            <RefreshControl
              refreshing={false}
              onRefresh={() => runSearch()}
              tintColor={colors.teal}
            />
          ) : undefined
        }
        renderItem={({ item, index }) => (
          <ResultCard
            item={item}
            index={index}
            maxBm25={maxBm25}
            onPress={() =>
              router.push({ pathname: "/article/[id]", params: { id: item.id } })
            }
          />
        )}
      />

      <View style={[styles.dock, { paddingBottom: kbOpen ? 10 : Math.max(insets.bottom, 10) }]}>
        <View style={styles.command}>
          <Ionicons name="search" size={17} color={colors.ink3} />
          <TextInput
            style={styles.commandInput}
            placeholder="Sorgunu yaz…"
            placeholderTextColor={colors.ink3}
            value={query}
            onChangeText={setQuery}
            onSubmitEditing={() => runSearch()}
            returnKeyType="search"
            autoCorrect={false}
            selectionColor={colors.teal}
          />
          {query ? (
            <Pressable hitSlop={8} onPress={() => setQuery("")}>
              <Ionicons name="close-circle" size={18} color={colors.ink3} />
            </Pressable>
          ) : null}
          <Pressable
            style={[styles.run, (!query.trim() || loading) && styles.runOff]}
            disabled={!query.trim() || loading}
            onPress={() => runSearch()}
          >
            {loading ? (
              <ActivityIndicator size="small" color={colors.tealInk} />
            ) : (
              <Ionicons name="arrow-up" size={18} color={colors.tealInk} />
            )}
          </Pressable>
        </View>
      </View>

      <FilterSheet
        visible={filterOpen}
        initial={filters}
        onClose={() => setFilterOpen(false)}
        onApply={(f) => {
          setFilters(f);
          setFilterOpen(false);
          if (query.trim()) runSearch({ filters: f });
        }}
      />
    </KeyboardAvoidingView>
  );
}

function Tele({ label, value }: { label: string; value: string }) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  return (
    <View style={styles.tele}>
      <Text style={styles.teleLabel}>{label}</Text>
      <Text style={styles.teleValue}>{value}</Text>
    </View>
  );
}

function FilterChip({ label, onClear }: { label: string; onClear: () => void }) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  return (
    <Pressable style={styles.fchip} onPress={onClear}>
      <Text style={styles.fchipText}>{label}</Text>
      <Ionicons name="close" size={12} color={colors.teal} />
    </Pressable>
  );
}

function ResultCard({
  item,
  index,
  maxBm25,
  onPress,
}: {
  item: SearchResult;
  index: number;
  maxBm25: number;
  onPress: () => void;
}) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  const bm25 = Number(item.bm25_score) || 0;
  const vec = Number(item.vector_score) || 0;
  const rerank = Number(item.rerank_score) || 0;
  const rrf = Number(item.rrf_score) || 0;

  return (
    <Pressable
      style={({ pressed }) => [styles.card, pressed && styles.cardPressed]}
      onPress={onPress}
    >
      <View style={styles.cardAccent} />
      <View style={styles.cardInner}>
        <View style={styles.cardHead}>
          <View style={styles.rankBadge}>
            <Text style={styles.rankBadgeText}>{index + 1}</Text>
          </View>
          <Text style={styles.cardTitle} numberOfLines={3}>
            {item.title}
          </Text>
          <View style={styles.matchPill}>
            <Text style={styles.matchPillText}>{Math.round(pct(rerank, 1))}%</Text>
          </View>
        </View>

        <View style={styles.meta}>
          <Tag label={item.yayin_yili || "yıl yok"} tone="teal" />
          <Tag label={(item.detected_lang || "tr").toUpperCase()} />
          {item.ozet_length > 0 ? <Tag label={`${item.ozet_length} kr`} /> : null}
        </View>
        <Text style={styles.journal} numberOfLines={1}>
          {item.dergi_adi || "Dergi belirtilmemiş"}
          {item.yazarlar ? ` · ${item.yazarlar}` : ""}
        </Text>

        {item.summary_preview ? (
          <Text style={styles.preview} numberOfLines={3}>
            {item.summary_preview}
          </Text>
        ) : null}

        <View style={styles.bars}>
          <MiniBar
            label="Rerank"
            value={rerank.toFixed(3)}
            percent={pct(rerank, 1)}
            color={colors.teal}
          />
          <MiniBar
            label="Vektör"
            value={vec ? vec.toFixed(3) : "—"}
            percent={pct(vec, 1)}
            color={colors.blue}
          />
          <MiniBar
            label="BM25"
            value={bm25.toFixed(2)}
            percent={pct(bm25, maxBm25)}
            color={colors.amber}
          />
        </View>

        <View style={styles.chipRow}>
          <ScoreChip label="RRF" value={rrf.toFixed(4)} color={colors.teal} emphasize />
          <ScoreChip
            label="BM25 sıra"
            value={item.bm25_rank ? `#${item.bm25_rank}` : "—"}
            color={colors.ink}
          />
          <ScoreChip
            label="Vektör sıra"
            value={item.vector_rank ? `#${item.vector_rank}` : "—"}
            color={colors.ink}
          />
        </View>
      </View>
    </Pressable>
  );
}

function FilterSheet({
  visible,
  initial,
  onClose,
  onApply,
}: {
  visible: boolean;
  initial: Filters;
  onClose: () => void;
  onApply: (f: Filters) => void;
}) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  const insets = useSafeAreaInsets();
  const [draft, setDraft] = useState<Filters>(initial);

  const minY = draft.minYear ? parseInt(draft.minYear, 10) : null;
  const maxY = draft.maxYear ? parseInt(draft.maxYear, 10) : null;
  const yearInvalid =
    (draft.minYear.length > 0 && draft.minYear.length < 4) ||
    (draft.maxYear.length > 0 && draft.maxYear.length < 4) ||
    (minY !== null && maxY !== null && minY > maxY);

  return (
    <Modal
      visible={visible}
      animationType="fade"
      transparent
      statusBarTranslucent
      onShow={() => setDraft(initial)}
      onRequestClose={onClose}
    >
      <KeyboardAvoidingView
        style={styles.sheetWrap}
        behavior={Platform.OS === "ios" ? "padding" : undefined}
      >
        <Pressable style={styles.backdrop} onPress={onClose} />
        <View style={[styles.sheet, { paddingBottom: insets.bottom + 16 }]}>
          <View style={styles.grabber} />
          <View style={styles.sheetHead}>
            <Text style={styles.sheetTitle}>Filtreler</Text>
            <Pressable hitSlop={8} onPress={() => setDraft(DEFAULT_FILTERS)}>
              <Text style={styles.resetText}>Filtreleri sıfırla</Text>
            </Pressable>
          </View>

          <ScrollView keyboardShouldPersistTaps="handled" bounces={false}>
            <Text style={styles.sheetLabel}>Sonuç sayısı</Text>
            <View style={styles.pills}>
              {TOP_K_OPTIONS.map((k) => (
                <Pill
                  key={k}
                  label={String(k)}
                  on={draft.topK === k}
                  onPress={() => setDraft({ ...draft, topK: k })}
                />
              ))}
            </View>

            <Text style={styles.sheetLabel}>Dil</Text>
            <View style={styles.pills}>
              {LANGS.map((l) => (
                <Pill
                  key={l.id || "all"}
                  label={l.label}
                  on={draft.lang === l.id}
                  onPress={() => setDraft({ ...draft, lang: l.id })}
                />
              ))}
            </View>

            <Text style={styles.sheetLabel}>Yayın yılı</Text>
            <View style={styles.yearRow}>
              <TextInput
                style={styles.yearInput}
                keyboardType="number-pad"
                placeholder="1990"
                placeholderTextColor={colors.ink3}
                maxLength={4}
                value={draft.minYear}
                selectionColor={colors.teal}
                onChangeText={(t) => setDraft({ ...draft, minYear: t.replace(/\D/g, "") })}
              />
              <Text style={styles.yearDash}>—</Text>
              <TextInput
                style={styles.yearInput}
                keyboardType="number-pad"
                placeholder="2026"
                placeholderTextColor={colors.ink3}
                maxLength={4}
                value={draft.maxYear}
                selectionColor={colors.teal}
                onChangeText={(t) => setDraft({ ...draft, maxYear: t.replace(/\D/g, "") })}
              />
            </View>
            <View style={[styles.pills, { marginTop: 8 }]}>
              {YEAR_PRESETS.map((p) => (
                <Pill
                  key={p.label}
                  label={p.label}
                  on={draft.minYear === p.min && !draft.maxYear}
                  onPress={() => setDraft({ ...draft, minYear: p.min, maxYear: "" })}
                />
              ))}
            </View>
            {yearInvalid ? (
              <Text style={styles.yearErr}>Yılları 4 haneli ve min ≤ max olacak şekilde gir.</Text>
            ) : null}
          </ScrollView>

          <Pressable
            style={[styles.applyBtn, yearInvalid && styles.runOff]}
            disabled={yearInvalid}
            onPress={() => onApply(draft)}
          >
            <Text style={styles.applyText}>Uygula</Text>
          </Pressable>
        </View>
      </KeyboardAvoidingView>
    </Modal>
  );
}

function Pill({ label, on, onPress }: { label: string; on: boolean; onPress: () => void }) {
  const { colors } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  return (
    <Pressable style={[styles.pill, on && styles.pillOn]} onPress={onPress}>
      <Text style={[styles.pillText, on && styles.pillTextOn]}>{label}</Text>
    </Pressable>
  );
}

function makeStyles(colors: ThemeColors) {
  return StyleSheet.create({
  root: { flex: 1, backgroundColor: colors.bg },
  pressed: { opacity: 0.75 },
  header: { paddingHorizontal: 16, paddingBottom: 8 },

  hero: {
    backgroundColor: colors.bg1,
    borderRadius: 22,
    borderWidth: 1,
    borderColor: colors.line,
    padding: 14,
    marginBottom: 14,
    overflow: "hidden",
  },
  heroBlob: {
    position: "absolute",
    right: -30,
    top: -40,
    width: 140,
    height: 140,
    borderRadius: 70,
    backgroundColor: colors.tealSoft,
  },
  topBar: { flexDirection: "row", alignItems: "flex-start", justifyContent: "space-between", gap: 8 },
  brandRow: { flexDirection: "row", alignItems: "center", gap: 10, flex: 1 },
  logoMark: {
    width: 44,
    height: 44,
    borderRadius: 14,
    backgroundColor: colors.teal,
    alignItems: "center",
    justifyContent: "center",
  },
  logoTitle: { color: colors.ink, fontSize: 20, fontWeight: "800", letterSpacing: -0.4 },
  logoSub: { color: colors.ink3, fontSize: 10, letterSpacing: 1.1, marginTop: 2, fontWeight: "700" },
  topActions: { flexDirection: "row", alignItems: "center", gap: 8 },
  iconBtn: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: colors.bg2,
    borderWidth: 1,
    borderColor: colors.line,
    alignItems: "center",
    justifyContent: "center",
  },

  statsRow: { flexDirection: "row", gap: 8, marginTop: 14 },
  statCard: {
    flex: 1,
    backgroundColor: colors.bg2,
    borderRadius: 14,
    paddingVertical: 10,
    paddingHorizontal: 10,
    borderWidth: 1,
    borderColor: colors.line,
  },
  statValue: { color: colors.ink, fontSize: 15, fontWeight: "800" },
  statValueSm: { color: colors.ink, fontSize: 14, fontWeight: "800" },
  statLabel: { color: colors.ink3, fontSize: 10, marginTop: 2, fontWeight: "600" },
  statStatusRow: { flexDirection: "row", alignItems: "center", gap: 6 },

  blockTitle: {
    color: colors.ink3,
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.2,
    textTransform: "uppercase",
    marginBottom: 8,
    marginTop: 4,
  },

  modeGrid: { flexDirection: "row", gap: 8, marginBottom: 12 },
  modeCard: {
    flex: 1,
    backgroundColor: colors.bg1,
    borderRadius: 16,
    padding: 10,
    borderWidth: 1,
    borderColor: colors.line,
    minHeight: 108,
  },
  modeCardOn: {
    backgroundColor: colors.tealSoft,
    borderColor: colors.tealLine,
  },
  modeIcon: {
    width: 32,
    height: 32,
    borderRadius: 10,
    backgroundColor: colors.tealSoft,
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 8,
  },
  modeIconOn: { backgroundColor: colors.teal },
  modeCardLabel: { color: colors.ink, fontSize: 13, fontWeight: "800" },
  modeCardLabelOn: { color: colors.teal },
  modeCardNote: { color: colors.ink3, fontSize: 10, marginTop: 4, lineHeight: 13 },

  filterRow: {
    flexDirection: "row",
    flexWrap: "wrap",
    alignItems: "center",
    gap: 6,
    marginBottom: 4,
  },
  filterBtn: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: colors.line2,
    backgroundColor: colors.bg1,
  },
  filterBtnText: { color: colors.ink, fontSize: 13, fontWeight: "700" },
  badgeCount: {
    minWidth: 17,
    height: 17,
    borderRadius: 9,
    backgroundColor: colors.teal,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 4,
  },
  badgeCountText: { color: colors.tealInk, fontSize: 10, fontWeight: "800" },
  quickPill: {
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: colors.line,
    backgroundColor: colors.bg1,
  },
  quickPillOn: { backgroundColor: colors.teal, borderColor: colors.teal },
  quickPillText: { color: colors.ink2, fontSize: 12, fontWeight: "700" },
  quickPillTextOn: { color: colors.tealInk },
  fchip: {
    flexDirection: "row",
    alignItems: "center",
    gap: 4,
    paddingHorizontal: 10,
    paddingVertical: 7,
    borderRadius: radius.pill,
    backgroundColor: colors.tealSoft,
    borderWidth: 1,
    borderColor: colors.tealLine,
  },
  fchipText: { color: colors.teal, fontSize: 12, fontWeight: "700" },

  dot: { width: 8, height: 8, borderRadius: 4, backgroundColor: colors.teal },
  dotOff: { backgroundColor: colors.rose },
  dotWait: { backgroundColor: colors.ink3 },

  err: {
    flexDirection: "row",
    gap: 8,
    alignItems: "flex-start",
    backgroundColor: colors.roseSoft,
    borderWidth: 1,
    borderColor: colors.roseLine,
    borderRadius: radius.md,
    padding: 12,
    marginTop: 10,
  },
  errText: { flex: 1, color: colors.roseText, fontSize: 13, lineHeight: 18 },

  telePanel: {
    marginTop: 12,
    backgroundColor: colors.bg1,
    borderRadius: 18,
    borderWidth: 1,
    borderColor: colors.line,
    padding: 12,
  },
  teleRow: { gap: 8, paddingRight: 4 },
  tele: {
    minWidth: 76,
    backgroundColor: colors.bg2,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: 14,
    paddingVertical: 10,
    paddingHorizontal: 12,
  },
  teleLabel: {
    color: colors.ink3,
    fontSize: 9,
    letterSpacing: 0.6,
    textTransform: "uppercase",
    marginBottom: 2,
    fontWeight: "700",
  },
  teleValue: { color: colors.ink, fontSize: 14, fontWeight: "800" },
  expandBox: { marginTop: 10 },
  expandLabel: { color: colors.ink3, fontSize: 11, fontWeight: "700", marginBottom: 6 },
  expandChips: { flexDirection: "row", flexWrap: "wrap", gap: 6 },
  qchip: {
    backgroundColor: colors.bg2,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: 8,
    paddingHorizontal: 8,
    paddingVertical: 4,
  },
  qchipText: { color: colors.ink2, fontSize: 11, fontWeight: "600" },

  dock: {
    paddingHorizontal: 12,
    paddingTop: 10,
    backgroundColor: colors.bg1,
    borderTopWidth: 1,
    borderTopColor: colors.line,
    shadowColor: "#000",
    shadowOpacity: 0.08,
    shadowRadius: 12,
    shadowOffset: { width: 0, height: -4 },
  },
  command: {
    flexDirection: "row",
    alignItems: "center",
    gap: 8,
    height: 52,
    paddingLeft: 16,
    paddingRight: 6,
    backgroundColor: colors.bg2,
    borderWidth: 1.5,
    borderColor: colors.tealLine,
    borderRadius: radius.pill,
  },
  commandInput: { flex: 1, color: colors.ink, fontSize: 15, height: "100%", fontWeight: "500" },
  run: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: colors.teal,
    alignItems: "center",
    justifyContent: "center",
  },
  runOff: { opacity: 0.45 },
  runText: { color: colors.tealInk, fontWeight: "700", fontSize: 14 },

  card: {
    marginHorizontal: 16,
    backgroundColor: colors.bg1,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: 18,
    overflow: "hidden",
    flexDirection: "row",
    shadowColor: colors.teal,
    shadowOpacity: 0.06,
    shadowRadius: 8,
    shadowOffset: { width: 0, height: 3 },
  },
  cardPressed: { backgroundColor: colors.bg2, borderColor: colors.tealLine },
  cardAccent: { width: 5, backgroundColor: colors.teal },
  cardInner: { flex: 1, padding: 14 },
  cardHead: { flexDirection: "row", gap: 10, alignItems: "flex-start" },
  rankBadge: {
    width: 30,
    height: 30,
    borderRadius: 10,
    backgroundColor: colors.tealSoft,
    borderWidth: 1,
    borderColor: colors.tealLine,
    alignItems: "center",
    justifyContent: "center",
  },
  rankBadgeText: { color: colors.teal, fontSize: 13, fontWeight: "800" },
  cardTitle: {
    flex: 1,
    color: colors.ink,
    fontSize: 15,
    fontWeight: "700",
    lineHeight: 21,
  },
  meta: { flexDirection: "row", flexWrap: "wrap", gap: 6, marginTop: 10 },
  journal: { color: colors.ink3, fontSize: 12, marginTop: 6, fontWeight: "500" },
  preview: { color: colors.ink2, fontSize: 13, lineHeight: 19, marginTop: 8 },
  bars: { flexDirection: "row", gap: 8, marginTop: 12 },
  chipRow: { flexDirection: "row", flexWrap: "wrap", gap: 6, marginTop: 10 },

  skeletonWrap: { gap: 10 },
  sk: {
    marginHorizontal: 16,
    height: 120,
    borderRadius: 18,
    backgroundColor: colors.bg1,
    borderWidth: 1,
    borderColor: colors.line,
    padding: 14,
    gap: 10,
  },
  skLine: { height: 12, borderRadius: 6, backgroundColor: colors.bg3 },
  skBars: { flexDirection: "row", gap: 10, marginTop: "auto" },
  skBar: { flex: 1, height: 4, borderRadius: 2, backgroundColor: colors.bg3 },

  empty: { paddingHorizontal: 16, paddingTop: 8, alignItems: "stretch" },
  emptyIcon: {
    alignSelf: "center",
    width: 56,
    height: 56,
    borderRadius: 18,
    backgroundColor: colors.tealSoft,
    alignItems: "center",
    justifyContent: "center",
    marginBottom: 10,
  },
  emptyTitle: {
    color: colors.ink,
    fontSize: 18,
    fontWeight: "800",
    marginBottom: 6,
    textAlign: "center",
  },
  emptyText: { color: colors.ink3, fontSize: 13, lineHeight: 20, textAlign: "center" },
  emptyTips: { marginTop: 14, gap: 6, alignSelf: "stretch", paddingHorizontal: 8 },
  emptyTip: { color: colors.ink2, fontSize: 13, fontWeight: "600" },
  matchPill: {
    backgroundColor: colors.teal,
    borderRadius: radius.pill,
    paddingHorizontal: 8,
    paddingVertical: 4,
    minWidth: 44,
    alignItems: "center",
  },
  matchPillText: { color: colors.tealInk, fontSize: 12, fontWeight: "800" },
  featureRow: { flexDirection: "row", gap: 8, marginBottom: 18 },
  featureCard: {
    flex: 1,
    backgroundColor: colors.bg1,
    borderRadius: 16,
    borderWidth: 1,
    borderColor: colors.line,
    padding: 12,
    gap: 4,
  },
  featureTitle: { color: colors.ink, fontSize: 13, fontWeight: "800", marginTop: 4 },
  featureText: { color: colors.ink3, fontSize: 10, lineHeight: 13 },
  examples: { alignSelf: "stretch", gap: 8, marginTop: 16 },
  example: {
    flexDirection: "row",
    alignItems: "center",
    gap: 10,
    backgroundColor: colors.bg1,
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: 16,
    paddingHorizontal: 12,
    paddingVertical: 12,
  },
  exampleIcon: {
    width: 32,
    height: 32,
    borderRadius: 10,
    backgroundColor: colors.tealSoft,
    alignItems: "center",
    justifyContent: "center",
  },
  exampleText: { color: colors.ink2, fontSize: 14, flex: 1, fontWeight: "600" },

  sheetWrap: { flex: 1, justifyContent: "flex-end" },
  backdrop: { ...StyleSheet.absoluteFill, backgroundColor: colors.backdrop },
  sheet: {
    maxHeight: "85%",
    backgroundColor: colors.bg1,
    borderTopLeftRadius: 28,
    borderTopRightRadius: 28,
    borderWidth: 1,
    borderColor: colors.line,
    paddingHorizontal: 20,
    paddingTop: 8,
  },
  grabber: {
    alignSelf: "center",
    width: 40,
    height: 5,
    borderRadius: 3,
    backgroundColor: colors.line2,
    marginBottom: 12,
  },
  sheetHead: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 4,
  },
  sheetTitle: { color: colors.ink, fontSize: 20, fontWeight: "800" },
  resetText: { color: colors.ink2, fontSize: 13, fontWeight: "600" },
  sheetLabel: {
    color: colors.ink3,
    fontSize: 11,
    fontWeight: "800",
    letterSpacing: 1.1,
    textTransform: "uppercase",
    marginTop: 18,
    marginBottom: 8,
  },
  pills: { flexDirection: "row", flexWrap: "wrap", gap: 6 },
  pill: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: radius.pill,
    borderWidth: 1,
    borderColor: colors.line,
    backgroundColor: colors.bg2,
  },
  pillOn: { backgroundColor: colors.tealSoft, borderColor: colors.tealLine },
  pillText: { color: colors.ink2, fontSize: 13, fontWeight: "600" },
  pillTextOn: { color: colors.teal, fontWeight: "800" },
  yearRow: { flexDirection: "row", alignItems: "center", gap: 10 },
  yearInput: {
    flex: 1,
    height: 44,
    borderRadius: radius.md,
    borderWidth: 1,
    borderColor: colors.line,
    backgroundColor: colors.bg2,
    paddingHorizontal: 12,
    color: colors.ink,
    fontSize: 14,
  },
  yearDash: { color: colors.ink3 },
  yearErr: { color: colors.rose, fontSize: 12, marginTop: 8 },
  applyBtn: {
    marginTop: 22,
    height: 52,
    borderRadius: radius.pill,
    backgroundColor: colors.teal,
    alignItems: "center",
    justifyContent: "center",
  },
  applyText: { color: colors.tealInk, fontSize: 15, fontWeight: "800" },
});
}
