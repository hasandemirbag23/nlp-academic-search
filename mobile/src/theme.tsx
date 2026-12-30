import AsyncStorage from "@react-native-async-storage/async-storage";
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";

export type ThemeMode = "dark" | "light";

export type ThemeColors = {
  bg: string;
  bg1: string;
  bg2: string;
  bg3: string;
  bgHover: string;
  line: string;
  line2: string;
  ink: string;
  ink2: string;
  ink3: string;
  teal: string;
  tealSoft: string;
  tealLine: string;
  tealInk: string;
  blue: string;
  amber: string;
  rose: string;
  roseSoft: string;
  roseLine: string;
  roseText: string;
  backdrop: string;
};

/** Beyaz / siyah / turuncu. */
const light: ThemeColors = {
  bg: "#ffffff",
  bg1: "#ffffff",
  bg2: "#f5f5f5",
  bg3: "#ebebeb",
  bgHover: "#e0e0e0",
  line: "rgba(0,0,0,0.1)",
  line2: "rgba(0,0,0,0.2)",
  ink: "#000000",
  ink2: "#333333",
  ink3: "#737373",
  teal: "#f97316",
  tealSoft: "rgba(249,115,22,0.12)",
  tealLine: "rgba(249,115,22,0.5)",
  tealInk: "#ffffff",
  blue: "#f97316",
  amber: "#ea580c",
  rose: "#000000",
  roseSoft: "rgba(0,0,0,0.06)",
  roseLine: "rgba(0,0,0,0.2)",
  roseText: "#000000",
  backdrop: "rgba(0,0,0,0.45)",
};

const dark: ThemeColors = {
  bg: "#000000",
  bg1: "#111111",
  bg2: "#1a1a1a",
  bg3: "#262626",
  bgHover: "#333333",
  line: "rgba(255,255,255,0.12)",
  line2: "rgba(255,255,255,0.22)",
  ink: "#ffffff",
  ink2: "#d4d4d4",
  ink3: "#a3a3a3",
  teal: "#f97316",
  tealSoft: "rgba(249,115,22,0.18)",
  tealLine: "rgba(249,115,22,0.55)",
  tealInk: "#000000",
  blue: "#fb923c",
  amber: "#f97316",
  rose: "#ffffff",
  roseSoft: "rgba(255,255,255,0.08)",
  roseLine: "rgba(255,255,255,0.2)",
  roseText: "#ffffff",
  backdrop: "rgba(0,0,0,0.7)",
};

export const palettes = { dark, light } as const;

/** Geriye dönük: açık palet varsayılan. */
export const colors = light;

export const radius = { sm: 8, md: 12, lg: 16, xl: 22, pill: 999 };

export function pct(value: number, max: number): number {
  if (!max || max <= 0 || !Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, (value / max) * 100));
}

export function readabilityNote(score: number): string {
  if (score >= 70) return "Kolay okunur";
  if (score >= 50) return "Orta düzey";
  if (score >= 30) return "Akademik / yoğun";
  return "Çok yoğun";
}

const KEY = "nlp_theme_mode_v6";

type ThemeCtx = {
  mode: ThemeMode;
  colors: ThemeColors;
  setMode: (m: ThemeMode) => void;
  toggle: () => void;
  ready: boolean;
};

const ThemeContext = createContext<ThemeCtx | null>(null);

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [mode, setModeState] = useState<ThemeMode>("light");
  const [ready, setReady] = useState(false);

  useEffect(() => {
    AsyncStorage.getItem(KEY)
      .then((v) => {
        if (v === "light" || v === "dark") setModeState(v);
      })
      .finally(() => setReady(true));
  }, []);

  const setMode = useCallback((m: ThemeMode) => {
    setModeState(m);
    AsyncStorage.setItem(KEY, m).catch(() => undefined);
  }, []);

  const toggle = useCallback(() => {
    setModeState((prev) => {
      const next: ThemeMode = prev === "dark" ? "light" : "dark";
      AsyncStorage.setItem(KEY, next).catch(() => undefined);
      return next;
    });
  }, []);

  const value = useMemo(
    () => ({ mode, colors: palettes[mode], setMode, toggle, ready }),
    [mode, setMode, toggle, ready]
  );

  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeCtx {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    return {
      mode: "light",
      colors: light,
      setMode: () => undefined,
      toggle: () => undefined,
      ready: true,
    };
  }
  return ctx;
}
