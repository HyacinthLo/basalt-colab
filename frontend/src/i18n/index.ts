import { computed, ref } from "vue";
import { safeStorageGet, safeStorageSet } from "../utils/dom";
import { en, type MessageKey } from "./en";
import { zh } from "./zh";

export type Locale = "en" | "zh-CN";
export type { MessageKey };

const LOCALE_KEY = "basalt_colab_locale";

function readInitialLocale(): Locale {
  const saved = safeStorageGet(localStorage, LOCALE_KEY);
  if (saved === "zh-CN" || saved === "zh") return "zh-CN";
  if (saved === "en") return "en";
  return "en";
}

export const locale = ref<Locale>(readInitialLocale());

function syncHtmlLang(val: Locale): void {
  if (typeof document !== "undefined") {
    document.documentElement.lang = val;
  }
}

syncHtmlLang(locale.value);

export function setLocale(next: Locale): void {
  locale.value = next;
  safeStorageSet(localStorage, LOCALE_KEY, next);
  syncHtmlLang(next);
}

export function toggleLocale(): void {
  setLocale(locale.value === "en" ? "zh-CN" : "en");
}

// Button displays the target locale to switch to (Chinese label while in EN, "EN" while in zh-CN).
export const localeToggleText = computed(() => (locale.value === "en" ? "\u4e2d\u6587" : "EN"));

const DICTS: Record<Locale, Record<MessageKey, string>> = {
  en,
  "zh-CN": zh,
};

export function t(key: MessageKey, params?: Record<string, string | number>): string {
  const dict = DICTS[locale.value] || en;
  let out = dict[key] ?? en[key] ?? key;
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      out = out.split(`{${k}}`).join(String(v));
    }
  }
  return out;
}
