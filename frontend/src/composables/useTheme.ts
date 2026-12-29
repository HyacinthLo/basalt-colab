import { computed, onMounted, onUnmounted, ref } from "vue";
import { t } from "../i18n";
import { safeStorageGet, safeStorageRemove, safeStorageSet } from "../utils/dom";

const THEME_KEY = "basalt_console_theme";
const LEGACY_THEME_KEY = "basalt_preline_theme";

const storedTheme = ref<"light" | "dark" | null>(null);
const sysDark = ref(false);
let initialized = false;
let mql: MediaQueryList | null = null;

function readStored(): "light" | "dark" | null {
  const cur = safeStorageGet(localStorage, THEME_KEY);
  if (cur === "light" || cur === "dark") return cur;
  const legacy = safeStorageGet(localStorage, LEGACY_THEME_KEY);
  if (legacy === "light" || legacy === "dark") {
    safeStorageSet(localStorage, THEME_KEY, legacy);
    return legacy;
  }
  return null;
}

function syncMeta(): void {
  storedTheme.value = readStored();
  if (mql) sysDark.value = mql.matches;
  const metaCS = document.querySelector<HTMLMetaElement>('meta[name="color-scheme"]');
  if (metaCS) metaCS.content = storedTheme.value || "light dark";
}

export function useTheme() {
  const resolvedTheme = computed<"light" | "dark">(() => storedTheme.value || (sysDark.value ? "dark" : "light"));
  const toggleLabel = computed(() => (resolvedTheme.value === "dark" ? t("theme.toLight") : t("theme.toDark")));

  function toggleTheme(): void {
    const cur = resolvedTheme.value;
    const target: "light" | "dark" = cur === "dark" ? "light" : "dark";
    const sys: "light" | "dark" = sysDark.value ? "dark" : "light";
    if (target === sys) {
      safeStorageRemove(localStorage, THEME_KEY);
      safeStorageRemove(localStorage, LEGACY_THEME_KEY);
    } else {
      safeStorageSet(localStorage, THEME_KEY, target);
    }
    syncMeta();
  }

  const onStorage = (e: StorageEvent) => {
    if (e.key === THEME_KEY || e.key === LEGACY_THEME_KEY) syncMeta();
  };
  const onMqlChange = () => {
    if (!readStored()) syncMeta();
  };

  onMounted(() => {
    if (!initialized) {
      initialized = true;
      mql = window.matchMedia("(prefers-color-scheme: dark)");
      syncMeta();
      window.addEventListener("storage", onStorage);
      mql.addEventListener("change", onMqlChange);
    } else {
      syncMeta();
    }
  });

  onUnmounted(() => {
    // Shared singleton theme listener stays mounted for app lifetime
  });

  return { resolvedTheme, toggleLabel, toggleTheme };
}
