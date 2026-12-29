<script setup lang="ts">
import { computed, onMounted, onUnmounted } from "vue";
import AuthView from "./components/AuthView.vue";
import BootCard from "./components/BootCard.vue";
import ClientsPage from "./components/ClientsPage.vue";
import ConfigPage from "./components/ConfigPage.vue";
import ConfirmDialog from "./components/ConfirmDialog.vue";
import KpiStrip from "./components/KpiStrip.vue";
import OverviewPage from "./components/OverviewPage.vue";
import ProxyNodeDialog from "./components/ProxyNodeDialog.vue";
import SidebarNav from "./components/SidebarNav.vue";
import ToastRegion from "./components/ToastRegion.vue";
import TopBar from "./components/TopBar.vue";
import UsageLogsPage from "./components/UsageLogsPage.vue";
import {
  baseState,
  fetchFreshStatus,
  hasUnsavedChanges,
  openLogsView,
  reconnectEventStream,
  runErrorRecovery,
  runGpuAction,
  store,
  syncRemoteConfig,
  verifyAndBoot,
} from "./composables/useConsoleStore";
import { useTheme } from "./composables/useTheme";
import { t } from "./i18n";
import { formatColdFields, formatError } from "./utils/format";

useTheme();

const errorBanner = computed(() => {
  const st = store.status;
  if (!st?.last_error || baseState.value !== "off") return null;
  if (store.dismissedErrorKey === st.last_error) return null;
  return formatError(st.last_error, st.last_stop, st.last_error_info);
});

const coldRestartBanner = computed(() => {
  const st = store.status;
  if (!st?.config_restart_required || baseState.value !== "ready" || st.restarting) return null;
  return formatColdFields(st.pending_cold_fields);
});

const recoveryBusy = computed(
  () => store.savingConfig || store.nodeBusy || store.controlAction !== null
);

function dismissErrorBanner(): void {
  store.dismissedErrorKey = store.status?.last_error || null;
}

function onBeforeUnload(e: BeforeUnloadEvent): void {
  if (hasUnsavedChanges(true)) {
    e.preventDefault();
    e.returnValue = "";
  }
}

function onVisibilityChange(): void {
  if (document.visibilityState === "visible" && store.authenticated && store.apiKey) {
    void fetchFreshStatus();
  }
}

onMounted(() => {
  window.addEventListener("beforeunload", onBeforeUnload);
  document.addEventListener("visibilitychange", onVisibilityChange);
  if (store.apiKey) {
    void verifyAndBoot();
  }
});

onUnmounted(() => {
  window.removeEventListener("beforeunload", onBeforeUnload);
  document.removeEventListener("visibilitychange", onVisibilityChange);
});
</script>

<template>
  <AuthView v-if="!store.authenticated" />

  <div v-else id="appView">
    <TopBar />

    <div class="shell">
      <SidebarNav />

      <main class="main">
        <div
          v-if="store.sseDisconnected"
          id="sseDisconnectedBanner"
          class="alert alert-warn"
          role="status"
        >
          <div class="alert-body">
            <div class="alert-title">{{ t("banner.sseTitle") }}</div>
            <div class="alert-desc">{{ t("banner.sseDesc") }}</div>
          </div>
          <div class="alert-actions">
            <button
              id="btnSseRefresh"
              type="button"
              class="btn btn-sm"
              @click="reconnectEventStream()"
            >{{ t("banner.sseReconnect") }}</button>
          </div>
        </div>

        <div
          v-if="store.remoteConfigStale"
          id="remoteStaleBanner"
          class="alert alert-warn"
          role="status"
        >
          <div class="alert-body">
            <div class="alert-title">{{ t("banner.staleTitle") }}</div>
            <div class="alert-desc">{{ t("banner.staleDesc") }}</div>
          </div>
          <div class="alert-actions">
            <button
              id="btnSyncRemoteCfg"
              type="button"
              class="btn btn-sm btn-primary"
              @click="syncRemoteConfig"
            >{{ t("banner.staleSync") }}</button>
          </div>
        </div>

        <div
          v-if="coldRestartBanner"
          id="coldRestartBanner"
          class="alert alert-warn"
          role="status"
        >
          <div class="alert-body">
            <div class="alert-title">{{ t("banner.coldTitle", { fields: coldRestartBanner }) }}</div>
            <div class="alert-desc">{{ t("banner.coldDesc") }}</div>
          </div>
          <div class="alert-actions">
            <button
              id="btnColdRestart"
              type="button"
              class="btn btn-sm btn-warn"
              :disabled="store.savingConfig || store.controlAction !== null"
              @click="runGpuAction('restart')"
            >{{ t("banner.coldRestart") }}</button>
          </div>
        </div>

        <div
          v-if="errorBanner"
          id="errBanner"
          class="alert"
          :class="`alert-${errorBanner.tone}`"
          role="alert"
        >
          <div class="alert-body">
            <div id="errTitle" class="alert-title">{{ errorBanner.title }}</div>
            <div id="errText" class="alert-desc">{{ errorBanner.detail }}</div>
          </div>
          <div class="alert-actions">
            <button
              v-if="errorBanner.recoveryAction && errorBanner.recoveryLabel"
              id="btnErrRecovery"
              type="button"
              class="btn btn-sm btn-primary"
              :disabled="recoveryBusy"
              @click="runErrorRecovery(errorBanner.recoveryAction)"
            >{{ errorBanner.recoveryLabel }}</button>
            <button
              v-if="errorBanner.showLogBtn"
              id="btnErrLogs"
              type="button"
              class="btn btn-sm"
              @click="openLogsView(true)"
            >{{ t("banner.viewLogs") }}</button>
            <button
              id="btnErrDismiss"
              type="button"
              class="btn btn-ghost btn-icon"
              :aria-label="t('banner.dismiss')"
              :title="t('banner.dismiss')"
              @click="dismissErrorBanner"
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true">
                <line x1="18" y1="6" x2="6" y2="18" />
                <line x1="6" y1="6" x2="18" y2="18" />
              </svg>
            </button>
          </div>
        </div>

        <KpiStrip />
        <BootCard />

        <OverviewPage v-if="store.page === 'overview'" />
        <ConfigPage v-else-if="store.page === 'config'" />
        <ClientsPage v-else-if="store.page === 'clients'" />
        <UsageLogsPage v-else />
      </main>
    </div>
  </div>

  <ConfirmDialog />
  <ProxyNodeDialog v-if="store.proxyNodesSupported" />
  <ToastRegion />
</template>
