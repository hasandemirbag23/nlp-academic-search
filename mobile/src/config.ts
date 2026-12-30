import AsyncStorage from "@react-native-async-storage/async-storage";
import Constants from "expo-constants";

const KEY = "nlp_api_base_v2";
const LEGACY_KEY = "nlp_api_base";

/** Expo Go debugger host → Mac LAN IP → http://IP:8001 */
export function guessApiBaseFromExpo(): string | null {
  const candidates = [
    Constants.expoConfig?.hostUri,
    // Expo Go / legacy
    (Constants as { manifest?: { debuggerHost?: string } }).manifest?.debuggerHost,
    (
      Constants as {
        manifest2?: { extra?: { expoGo?: { debuggerHost?: string } } };
      }
    ).manifest2?.extra?.expoGo?.debuggerHost,
  ].filter(Boolean) as string[];

  for (const raw of candidates) {
    const host = String(raw).split(":")[0]?.trim();
    if (host && /^\d{1,3}(\.\d{1,3}){3}$/.test(host)) {
      return `http://${host}:8001`;
    }
  }
  return null;
}

/** Güncel varsayılan (Expo yoksa / simülatör). */
export const DEFAULT_API_BASE =
  guessApiBaseFromExpo() || "http://192.168.1.201:8001";

export const LAN_API_HINT = DEFAULT_API_BASE;

let cached: string | null = null;

export async function getApiBase(): Promise<string> {
  if (cached) return cached;

  const stored = await AsyncStorage.getItem(KEY);
  if (stored) {
    cached = stored.replace(/\/$/, "");
    return cached;
  }

  // Eski kayıt (yanlış IP) — Expo tahminini tercih et
  const legacy = await AsyncStorage.getItem(LEGACY_KEY);
  const guessed = guessApiBaseFromExpo();
  const next = (guessed || legacy || DEFAULT_API_BASE).replace(/\/$/, "");

  // Eski 192.168.1.112 gibi bayat IP'yi atla
  if (legacy && guessed && legacy !== guessed) {
    await AsyncStorage.setItem(KEY, guessed);
    await AsyncStorage.removeItem(LEGACY_KEY);
    cached = guessed.replace(/\/$/, "");
    return cached;
  }

  cached = next;
  return cached;
}

export async function setApiBase(url: string): Promise<string> {
  const clean = url.trim().replace(/\/$/, "");
  await AsyncStorage.setItem(KEY, clean);
  await AsyncStorage.removeItem(LEGACY_KEY);
  cached = clean;
  return cached;
}

export function clearApiBaseCache() {
  cached = null;
}

/** Ayarlar ekranı: Expo’dan türetilen öneri. */
export function suggestedApiBase(): string {
  return guessApiBaseFromExpo() || DEFAULT_API_BASE;
}
