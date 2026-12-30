import { useCallback, useEffect, useMemo, useState } from "react";
import {
  ActivityIndicator,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { Ionicons } from "@expo/vector-icons";
import { healthCheck } from "../src/api";
import {
  clearApiBaseCache,
  getApiBase,
  setApiBase,
  suggestedApiBase,
} from "../src/config";
import { radius, useTheme, type ThemeColors, type ThemeMode } from "../src/theme";
import { SectionLabel } from "../src/ui";

type Status = { ok: boolean; text: string } | null;

export default function SettingsScreen() {
  const { colors, mode, setMode } = useTheme();
  const styles = useMemo(() => makeStyles(colors), [colors]);
  const suggested = useMemo(() => suggestedApiBase(), []);
  const [url, setUrl] = useState(suggested);
  const [status, setStatus] = useState<Status>(null);
  const [loading, setLoading] = useState(false);
  const [live, setLive] = useState<{ ok: boolean; indexed: number; base: string } | null>(null);

  useEffect(() => {
    getApiBase().then(setUrl);
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const base = await getApiBase();
        const h = await healthCheck();
        if (!cancelled) {
          setLive({
            ok: true,
            indexed: h.indexed_articles ?? 0,
            base,
          });
        }
      } catch {
        const base = await getApiBase().catch(() => suggested);
        if (!cancelled) setLive({ ok: false, indexed: 0, base });
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [suggested]);

  const onSave = useCallback(async () => {
    const saved = await setApiBase(url);
    setUrl(saved);
    setStatus({ ok: true, text: `Kaydedildi: ${saved}` });
  }, [url]);

  const onUseSuggested = useCallback(async () => {
    const s = suggestedApiBase();
    clearApiBaseCache();
    const saved = await setApiBase(s);
    setUrl(saved);
    setStatus({ ok: true, text: `LAN adresi uygulandı: ${saved}` });
  }, []);

  const onTest = useCallback(async () => {
    setLoading(true);
    setStatus(null);
    try {
      await setApiBase(url);
      const h = await healthCheck();
      setStatus({
        ok: true,
        text: `Bağlandı · ${(h.indexed_articles ?? 0).toLocaleString("tr-TR")} makale indeksli`,
      });
    } catch (e) {
      setStatus({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setLoading(false);
    }
  }, [url]);

  const ThemeBtn = ({
    m,
    label,
    icon,
  }: {
    m: ThemeMode;
    label: string;
    icon: keyof typeof Ionicons.glyphMap;
  }) => {
    const on = mode === m;
    return (
      <Pressable
        style={[styles.themeBtn, on && styles.themeBtnOn]}
        onPress={() => setMode(m)}
      >
        <Ionicons name={icon} size={18} color={on ? colors.teal : colors.ink2} />
        <Text style={[styles.themeBtnText, on && styles.themeBtnTextOn]}>{label}</Text>
      </Pressable>
    );
  };

  return (
    <View style={styles.root}>
      <View style={[styles.liveCard, live?.ok ? styles.liveOk : live ? styles.liveErr : styles.liveWait]}>
        <Ionicons
          name={live == null ? "hourglass-outline" : live.ok ? "cloud-done-outline" : "cloud-offline-outline"}
          size={20}
          color={live?.ok ? colors.teal : live ? colors.rose : colors.ink3}
        />
        <View style={{ flex: 1 }}>
          <Text style={styles.liveTitle}>
            {live == null ? "API kontrol ediliyor…" : live.ok ? "API bağlı" : "API ulaşılamıyor"}
          </Text>
          <Text style={styles.liveSub} numberOfLines={2}>
            {live == null
              ? "Bekleniyor"
              : live.ok
                ? `${live.indexed.toLocaleString("tr-TR")} makale · ${live.base}`
                : live.base}
          </Text>
        </View>
      </View>

      <View style={styles.card}>
        <SectionLabel>Görünüm</SectionLabel>
        <View style={styles.themeRow}>
          <ThemeBtn m="light" label="Açık" icon="sunny" />
          <ThemeBtn m="dark" label="Koyu" icon="moon" />
        </View>
      </View>

      <View style={[styles.card, { marginTop: 12 }]}>
        <SectionLabel>API adresi</SectionLabel>
        <View style={styles.inputWrap}>
          <Ionicons name="server-outline" size={17} color={colors.ink3} />
          <TextInput
            style={styles.input}
            autoCapitalize="none"
            autoCorrect={false}
            keyboardType="url"
            value={url}
            onChangeText={setUrl}
            placeholder={suggested}
            placeholderTextColor={colors.ink3}
            selectionColor={colors.teal}
          />
        </View>
        <Text style={styles.help}>
          Telefon ve Mac aynı Wi‑Fi’de olmalı. Önerilen LAN: {suggested}
        </Text>

        <Pressable style={styles.suggestBtn} onPress={onUseSuggested}>
          <Ionicons name="flash-outline" size={16} color={colors.teal} />
          <Text style={styles.suggestText}>Bu Mac’in LAN adresini kullan</Text>
        </Pressable>

        <View style={styles.actions}>
          <Pressable style={[styles.btn, styles.btnGhost]} onPress={onTest} disabled={loading}>
            {loading ? (
              <ActivityIndicator color={colors.teal} />
            ) : (
              <Text style={styles.btnGhostText}>Bağlantıyı test et</Text>
            )}
          </Pressable>
          <Pressable style={[styles.btn, styles.btnPrimary]} onPress={onSave}>
            <Text style={styles.btnPrimaryText}>Kaydet</Text>
          </Pressable>
        </View>
      </View>

      {status ? (
        <View style={[styles.status, status.ok ? styles.statusOk : styles.statusErr]}>
          <Ionicons
            name={status.ok ? "checkmark-circle" : "alert-circle"}
            size={17}
            color={status.ok ? colors.teal : colors.rose}
          />
          <Text
            style={[styles.statusText, { color: status.ok ? colors.teal : colors.roseText }]}
          >
            {status.text}
          </Text>
        </View>
      ) : null}
    </View>
  );
}

function makeStyles(colors: ThemeColors) {
  return StyleSheet.create({
    root: { flex: 1, backgroundColor: colors.bg, padding: 16 },
    liveCard: {
      flexDirection: "row",
      alignItems: "center",
      gap: 12,
      padding: 14,
      borderRadius: radius.lg,
      borderWidth: 1,
      marginBottom: 12,
    },
    liveOk: { backgroundColor: colors.tealSoft, borderColor: colors.tealLine },
    liveErr: { backgroundColor: colors.roseSoft, borderColor: colors.roseLine },
    liveWait: { backgroundColor: colors.bg2, borderColor: colors.line },
    liveTitle: { color: colors.ink, fontWeight: "800", fontSize: 14 },
    liveSub: { color: colors.ink3, fontSize: 12, marginTop: 2 },
    card: {
      backgroundColor: colors.bg1,
      borderRadius: radius.lg,
      padding: 16,
      borderWidth: 1,
      borderColor: colors.line,
    },
    themeRow: { flexDirection: "row", gap: 8 },
    themeBtn: {
      flex: 1,
      flexDirection: "row",
      alignItems: "center",
      justifyContent: "center",
      gap: 8,
      height: 48,
      borderRadius: radius.pill,
      borderWidth: 1,
      borderColor: colors.line,
      backgroundColor: colors.bg2,
    },
    themeBtnOn: {
      backgroundColor: colors.tealSoft,
      borderColor: colors.tealLine,
    },
    themeBtnText: { color: colors.ink2, fontWeight: "600", fontSize: 14 },
    themeBtnTextOn: { color: colors.teal },
    inputWrap: {
      flexDirection: "row",
      alignItems: "center",
      gap: 8,
      borderWidth: 1,
      borderColor: colors.line2,
      backgroundColor: colors.bg2,
      borderRadius: radius.md,
      paddingHorizontal: 12,
      height: 46,
    },
    input: { flex: 1, fontSize: 14, color: colors.ink, height: "100%" },
    help: { color: colors.ink3, fontSize: 12, lineHeight: 18, marginTop: 10 },
    suggestBtn: {
      flexDirection: "row",
      alignItems: "center",
      gap: 8,
      marginTop: 12,
      paddingVertical: 10,
      paddingHorizontal: 12,
      borderRadius: radius.pill,
      borderWidth: 1,
      borderColor: colors.tealLine,
      backgroundColor: colors.tealSoft,
    },
    suggestText: { color: colors.teal, fontWeight: "700", fontSize: 13 },
    actions: { flexDirection: "row", gap: 8, marginTop: 16 },
    btn: {
      flex: 1,
      height: 44,
      borderRadius: radius.pill,
      alignItems: "center",
      justifyContent: "center",
    },
    btnPrimary: { backgroundColor: colors.teal },
    btnPrimaryText: { color: colors.tealInk, fontWeight: "700", fontSize: 14 },
    btnGhost: { backgroundColor: colors.bg2, borderWidth: 1, borderColor: colors.line2 },
    btnGhostText: { color: colors.ink, fontWeight: "600", fontSize: 14 },
    status: {
      flexDirection: "row",
      gap: 8,
      alignItems: "center",
      borderRadius: radius.md,
      borderWidth: 1,
      padding: 12,
      marginTop: 12,
    },
    statusOk: { backgroundColor: colors.tealSoft, borderColor: colors.tealLine },
    statusErr: { backgroundColor: colors.roseSoft, borderColor: colors.roseLine },
    statusText: { flex: 1, fontSize: 13, fontWeight: "600" },
  });
}
