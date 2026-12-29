<script setup lang="ts">
import { computed } from "vue";
import {
  activeProxyNode,
  askConfirm,
  baseState,
  hasUnsavedChanges,
  logout,
  runGpuAction,
  store,
  toast,
} from "../composables/useConsoleStore";
import { useTheme } from "../composables/useTheme";
import { localeToggleText, t, toggleLocale } from "../i18n";
import { formatUncensorSummary, stateLabel } from "../utils/format";

const { toggleLabel, toggleTheme } = useTheme();

const statusInfo = computed(() => stateLabel(store.status));

const modelFamily = computed(() => {
  const st = store.status;
  return st?.model_family || (String(st?.model || "").toLowerCase().includes("mistral") ? "mistral5-flash" : "deepseek41");
});

const modelSummary = computed(() => {
  const st = store.status;
  if (!st) return t("topbar.syncing");
  const uncSummary = formatUncensorSummary(st.uncensor, modelFamily.value);
  const pn = activeProxyNode.value;
  const nodeTag = pn && pn.id ? t("topbar.exitTag", { name: pn.name }) : "";
  return t("topbar.summary", {
    model: st.model || "—",
    uncensor: uncSummary,
    effort: st.effort || "—",
    nodeTag,
  });
});

const effectiveStarting = computed(
  () =>
    baseState.value === "starting" ||
    Boolean(store.status?.restarting) ||
    store.controlAction === "start" ||
    store.controlAction === "restart"
);
const effectiveStopping = computed(() => baseState.value === "stopping" || store.controlAction === "stop");
const showStop = computed(() => effectiveStarting.value || baseState.value === "ready" || effectiveStopping.value);

const startLabel = computed(() =>
  effectiveStarting.value ? t("topbar.starting") : effectiveStopping.value ? t("topbar.stopping") : t("topbar.startG4")
);
const stopLabel = computed(() =>
  effectiveStopping.value
    ? t("topbar.stoppingBtn")
    : effectiveStarting.value && baseState.value !== "ready"
      ? t("topbar.cancelStart")
      : t("topbar.stopG4")
);

const waitTooltip = computed(() => {
  const capMin = Number(
    store.draftConfig?.colab?.wait_gpu_min ?? store.savedConfig?.colab?.wait_gpu_min ?? store.status?.wait_gpu_min ?? 120
  );
  const cap = capMin > 0 ? t("topbar.waitCapMin", { min: capMin }) : t("topbar.waitCapUnlimited");
  return t("topbar.waitTooltip", { cap });
});

function onWaitToggle(e: Event): void {
  const checked = (e.target as HTMLInputElement).checked;
  store.topWaitGpu = checked;
  store.waitGpuTouched = true;
  const capMin = Number(
    store.draftConfig?.colab?.wait_gpu_min ?? store.savedConfig?.colab?.wait_gpu_min ?? store.status?.wait_gpu_min ?? 120
  );
  const cap = capMin > 0 ? t("topbar.waitCapMin", { min: capMin }) : t("topbar.waitCapUnlimited");
  if (checked) {
    toast(t("topbar.waitOnToast", { cap }), "info", 4200);
  } else {
    toast(t("topbar.waitOffToast"), "info", 3500);
  }
}

async function onLogout(): Promise<void> {
  if (hasUnsavedChanges(true)) {
    const ok = await askConfirm(t("topbar.logoutTitle"), t("topbar.logoutDesc"), t("topbar.logoutOk"), true);
    if (!ok) return;
  }
  logout();
}
</script>

<template>
  <header class="topbar">
    <div class="topbar-inner">
      <div class="topbar-left">
        <span class="brand">
          <svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <rect width="24" height="24" rx="6" fill="var(--primary)" />
            <path d="M12 5.5L18 9v6l-6 3.5L6 15V9l6-3.5Z" stroke="#fff" stroke-width="1.8" stroke-linejoin="round" />
            <path d="M12 12l6-3M12 12v6.5M12 12L6 9" stroke="#fff" stroke-width="1.6" stroke-linejoin="round" />
          </svg>
          <span class="brand-name">basalt-colab</span>
        </span>
        <span id="topStatusPill" class="status-dot-wrap" :class="statusInfo.cls">
          <span class="status-dot"></span>
          <span id="topStatusText">{{ statusInfo.text }}</span>
        </span>
        <span id="topModelSummary" class="topbar-model">{{ modelSummary }}</span>
      </div>

      <div class="topbar-right">
        <label id="topWaitGpuLabel" class="switch-label" :title="waitTooltip">
          <input
            id="topWaitGpu"
            type="checkbox"
            role="switch"
            switch
            :checked="store.topWaitGpu"
            :disabled="!store.draftConfig || effectiveStarting || effectiveStopping"
            @change="onWaitToggle"
          />
          <span>{{ t("topbar.waitGpu") }}</span>
        </label>

        <button
          v-show="baseState !== 'ready'"
          id="btnStartG4"
          type="button"
          class="btn btn-primary btn-sm"
          :disabled="store.savingConfig || effectiveStarting || effectiveStopping || baseState === 'ready'"
          @click="runGpuAction('start')"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M8 5v14l11-7z" /></svg>
          <span>{{ startLabel }}</span>
        </button>

        <button
          v-show="baseState === 'ready'"
          id="btnRestartG4"
          type="button"
          class="btn btn-warn btn-sm"
          :disabled="store.savingConfig || effectiveStarting || effectiveStopping || baseState !== 'ready'"
          @click="runGpuAction('restart')"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 12a9 9 0 1 1-2.64-6.36" />
            <polyline points="21 3 21 9 15 9" />
          </svg>
          <span>{{ store.controlAction === "restart" ? t("topbar.restarting") : t("topbar.restartG4") }}</span>
        </button>

        <button
          v-show="showStop"
          id="btnStopG4"
          type="button"
          class="btn btn-soft-danger btn-sm"
          :disabled="!showStop || effectiveStopping"
          @click="runGpuAction('stop')"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6" y="6" width="12" height="12" rx="2" /></svg>
          <span>{{ stopLabel }}</span>
        </button>

        <a
          v-show="baseState === 'ready'"
          id="btnWebUi"
          class="btn btn-sm"
          href="/"
          target="_blank"
          rel="noopener"
        >Basalt Web UI</a>

        <span class="topbar-sep" aria-hidden="true"></span>

        <button
          id="btnLocale"
          type="button"
          class="btn btn-ghost btn-sm"
          :title="t('locale.switchTitle')"
          :aria-label="t('locale.switchTitle')"
          @click="toggleLocale"
        >{{ localeToggleText }}</button>

        <button
          id="btnTheme"
          type="button"
          class="btn btn-ghost btn-icon"
          :title="toggleLabel"
          :aria-label="toggleLabel"
          @click="toggleTheme"
        >
          <span class="ico-moon" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
              <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
            </svg>
          </span>
          <span class="ico-sun" aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
              <circle cx="12" cy="12" r="4" />
              <path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41" />
            </svg>
          </span>
        </button>

        <button id="btnLogout" type="button" class="btn btn-ghost btn-sm" @click="onLogout">{{ t("topbar.logout") }}</button>
      </div>
    </div>
  </header>
</template>
