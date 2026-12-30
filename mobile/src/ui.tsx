import { StyleSheet, Text, View } from "react-native";
import { radius, useTheme, type ThemeColors } from "./theme";

export function Track({
  percent,
  color,
  large,
}: {
  percent: number;
  color: string;
  large?: boolean;
}) {
  const { colors } = useTheme();
  const w = Number.isFinite(percent) ? Math.max(0, Math.min(100, percent)) : 0;
  return (
    <View
      style={[
        styles.track,
        { backgroundColor: colors.bg3 },
        large && styles.trackLg,
      ]}
    >
      <View style={[styles.fill, { width: `${w}%`, backgroundColor: color }]} />
    </View>
  );
}

export function MiniBar({
  label,
  value,
  percent,
  color,
}: {
  label: string;
  value: string;
  percent: number;
  color: string;
}) {
  const { colors } = useTheme();
  return (
    <View style={styles.bar}>
      <View style={styles.barHead}>
        <Text style={[styles.barLabel, { color: colors.ink3 }]} numberOfLines={1}>
          {label}
        </Text>
        <Text style={[styles.barValue, { color: colors.ink2 }]} numberOfLines={1}>
          {String(value ?? "—")}
        </Text>
      </View>
      <Track percent={percent} color={color} />
    </View>
  );
}

/** Liste kartı için skor chip (turuncu vurgu / nötr). */
export function ScoreChip({
  label,
  value,
  color,
  emphasize,
}: {
  label: string;
  value: string;
  color: string;
  emphasize?: boolean;
}) {
  const { colors } = useTheme();
  const fg = emphasize ? color : colors.ink2;
  const bg = emphasize ? color + "18" : colors.bg2;
  const border = emphasize ? color + "66" : colors.line;
  return (
    <View style={[styles.chip, { borderColor: border, backgroundColor: bg }]}>
      {emphasize ? <View style={[styles.chipDot, { backgroundColor: color }]} /> : null}
      <Text style={[styles.chipLabel, { color: colors.ink3 }]}>{label}</Text>
      <Text style={[styles.chipValue, { color: fg }]}>{value}</Text>
    </View>
  );
}

export function Tag({ label, tone }: { label: string; tone?: "teal" }) {
  const { colors } = useTheme();
  return (
    <View
      style={[
        styles.tag,
        { borderColor: colors.line },
        tone === "teal" && {
          backgroundColor: colors.tealSoft,
          borderColor: colors.tealLine,
        },
      ]}
    >
      <Text
        style={[
          styles.tagText,
          { color: colors.ink2 },
          tone === "teal" && { color: colors.teal, fontWeight: "600" },
        ]}
        numberOfLines={1}
      >
        {String(label)}
      </Text>
    </View>
  );
}

export function SectionLabel({ children }: { children: string }) {
  const { colors } = useTheme();
  return <Text style={[styles.section, { color: colors.ink3 }]}>{children}</Text>;
}

export function makeUiStyles(_c: ThemeColors) {
  return styles;
}

const styles = StyleSheet.create({
  track: {
    height: 4,
    borderRadius: radius.pill,
    overflow: "hidden",
  },
  trackLg: { height: 6 },
  fill: { height: "100%", borderRadius: radius.pill },
  bar: { flex: 1, minWidth: 0 },
  barHead: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 4,
  },
  barLabel: {
    fontSize: 10,
    letterSpacing: 0.4,
    textTransform: "uppercase",
    flexShrink: 1,
    marginRight: 4,
  },
  barValue: {
    fontSize: 11,
    fontWeight: "600",
    flexShrink: 0,
  },
  tag: {
    borderWidth: 1,
    borderRadius: 6,
    paddingHorizontal: 7,
    paddingVertical: 2,
    maxWidth: 240,
  },
  tagText: { fontSize: 11 },
  section: {
    fontSize: 11,
    fontWeight: "600",
    letterSpacing: 1.1,
    textTransform: "uppercase",
    marginBottom: 8,
  },
  chip: {
    flexDirection: "row",
    alignItems: "center",
    gap: 5,
    paddingHorizontal: 8,
    paddingVertical: 5,
    borderRadius: radius.pill,
    borderWidth: 1,
  },
  chipDot: { width: 6, height: 6, borderRadius: 3 },
  chipLabel: { fontSize: 10, fontWeight: "600", textTransform: "uppercase" },
  chipValue: { fontSize: 12, fontWeight: "700" },
});
