<script setup lang="ts">
import { computed, nextTick, ref, watch } from "vue";
import { copyWithToast, loadLogs, loadUsage, logScrollNonce, store } from "../composables/useConsoleStore";
import { t } from "../i18n";
import type { LogLevel } from "../types/console";
import { formatStopReason, mmss } from "../utils/format";

const logBoxRef = ref<HTMLPreElement | null>(null);
const copiedLogs = ref(false);
let copyTimer: ReturnType<typeof setTimeout> | null = null;

const ledgerMeta = computed(() => {
  const u = store.usageData;
  if (!u) return t("usage.loadingMeta");
  return t("usage.metaSummary", {
    count: u.sessions_count || 0,
    today: Number(u.today_cu || 0).toFixed(2),
  });
});

const chartData = computed(() => {
  const days = store.usageData?.daily || [];
  const rawMax = Math.max(0, ...days.map((d) => Number(d.cu) || 0));
  const hasUsage = rawMax > 0;
  const maxCu = Math.max(0.5, rawMax);
  return {
    hasUsage,
    peakText: t("usage.peakLabel", { val: hasUsage ? rawMax.toFixed(2) : "0.00" }),
    bars: days.map((d, i) => {
      const val = Number(d.cu) || 0;
      const pct = val > 0 ? Math.max(6, Math.round((val / maxCu) * 100)) : 0;
      const showLbl = i % 2 === 0 || i === days.length - 1;
      return {
        date: d.date,
        val,
        pct,
        sessions: d.sessions || 0,
        label: showLbl ? (d.date || "").slice(5) : "\u00A0",
        index: i,
      };
    }),
  };
});

const recentSessions = computed(() => (store.usageData?.recent || []).slice(0, 12));

const filteredLogText = computed(() => {
  const combined =
    (store.logsLocal || t("usage.noLocalLogs")) +
    (store.logsVm ? `\n\n${t("usage.vmLogsHeader")}\n${store.logsVm}` : "");
  const q = store.logQuery.trim().toLowerCase();
  const lvl = store.logLevel;
  const lines = combined.split("\n").filter((ln) => {
    const low = ln.toLowerCase();
    if (q && !low.includes(q)) return false;
    if (lvl === "warn") {
      return /error|fail|warn|exception|timeout|503|429|412|401|403|killed|oom|precondition|exhausted|deadline/i.test(ln);
    }
    if (lvl === "steps") {
      return /mcp|stage0|storage plan|abliterat|backbone|flash staged|wave fetch|basalt built|weights loaded|engram|first token|ready|starting|stopping|config saved/i.test(
        ln
      );
    }
    return true;
  });
  return lines.length ? lines.join("\n") : t("usage.noMatchingLogs");
});

watch(logScrollNonce, () => {
  nextTick(() => {
    if (logBoxRef.value) logBoxRef.value.scrollTop = logBoxRef.value.scrollHeight;
  });
});

function setLogLevel(lvl: LogLevel): void {
  store.logLevel = lvl;
}

function onVmToggle(e: Event): void {
  store.includeVmLogs = (e.target as HTMLInputElement).checked;
  void loadLogs({ showError: true });
}

async function copyLogs(): Promise<void> {
  const ok = await copyWithToast(filteredLogText.value);
  if (!ok) return;
  copiedLogs.value = true;
  if (copyTimer) clearTimeout(copyTimer);
  copyTimer = setTimeout(() => {
    copiedLogs.value = false;
    copyTimer = null;
  }, 1400);
}
</script>

<template>
  <div id="page-usage" class="page-stack view-enter">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>{{ t("usage.title") }}</h2>
          <p id="ledgerMeta">{{ ledgerMeta }}</p>
        </div>
        <button id="btnRefreshUsage" type="button" class="btn btn-ghost btn-sm" @click="loadUsage({ showError: true })">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 12a9 9 0 1 1-2.64-6.36" />
            <polyline points="21 3 21 9 15 9" />
          </svg>
          <span>{{ t("usage.refreshUsage") }}</span>
        </button>
      </div>
      <div class="card-body">
        <div class="cu-chart-wrap">
          <span id="cuPeakLabel" class="cu-peak tabular">{{ chartData.peakText }}</span>
          <div class="cu-plot">
            <div class="cu-guides" aria-hidden="true"><span></span><span></span><span></span></div>
            <div id="cuChart" class="cu-bars" role="img" :aria-label="t('usage.chartAria')">
              <div
                v-for="bar in chartData.bars"
                :key="bar.date"
                class="cu-col"
                :title="t('usage.barTooltip', { date: bar.date, val: bar.val.toFixed(2), sessions: bar.sessions })"
              >
                <div class="cu-bar-track">
                  <div
                    class="cu-bar"
                    :class="{ zero: bar.val <= 0 }"
                    :style="{ height: `${bar.pct}%`, '--i': bar.index }"
                  ></div>
                </div>
                <span class="cu-date tabular">{{ bar.label }}</span>
              </div>
            </div>
            <div v-if="!chartData.hasUsage" id="cuEmptyOverlay" class="cu-empty-overlay">
              {{ t("usage.emptyChart") }}
            </div>
          </div>
        </div>
      </div>
      <div class="table-wrapper" tabindex="0" role="region" :aria-label="t('usage.tableAria')">
        <table class="data-table">
          <thead>
            <tr>
              <th>{{ t("usage.colStart") }}</th>
              <th>{{ t("usage.colDuration") }}</th>
              <th>{{ t("usage.colCu") }}</th>
              <th>{{ t("usage.colReason") }}</th>
              <th>{{ t("usage.colRequests") }}</th>
            </tr>
          </thead>
          <tbody id="recentBody">
            <tr v-if="!recentSessions.length">
              <td colspan="5" style="text-align:center;color:var(--muted);padding:20px;">{{ t("usage.emptyTable") }}</td>
            </tr>
            <tr v-for="(s, idx) in recentSessions" :key="`${s.started_at || ''}-${idx}`">
              <td :data-label="t('usage.colStart')" class="mono tabular">{{ (s.started_at || "").replace("T", " ").slice(0, 16) }}</td>
              <td :data-label="t('usage.colDuration')" class="tabular">{{ mmss(s.ran_s) }}</td>
              <td :data-label="t('usage.colCu')" class="tabular" style="font-weight:600;color:var(--text);">
                {{ Number(s.cu_est || 0).toFixed(2) }}
              </td>
              <td :data-label="t('usage.colReason')">{{ formatStopReason(s.reason) }}</td>
              <td :data-label="t('usage.colRequests')" class="tabular">{{ s.served || 0 }}</td>
            </tr>
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <div class="card-head">
        <div>
          <h2>{{ t("usage.logsTitle") }}</h2>
          <p>{{ t("usage.logsSubtitle") }}</p>
        </div>
        <div class="row">
          <button id="btnRefreshLogs" type="button" class="btn btn-sm" @click="loadLogs({ showError: true })">{{ t("common.refresh") }}</button>
          <button
            id="btnCopyLogs"
            type="button"
            class="btn btn-sm"
            :data-copied="copiedLogs ? 'true' : undefined"
            @click="copyLogs"
          >{{ copiedLogs ? t("common.copied") : t("usage.copyLogs") }}</button>
        </div>
      </div>
      <div class="toolbar-bar">
        <search class="input-search-wrap">
          <span class="input-search-ico" aria-hidden="true">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="11" cy="11" r="8" />
              <line x1="21" y1="21" x2="16.65" y2="16.65" />
            </svg>
          </span>
          <input
            id="logSearch"
            v-model="store.logQuery"
            name="log_query"
            class="input input-sm"
            type="search"
            :aria-label="t('usage.searchAria')"
            :placeholder="t('usage.searchPlaceholder')"
            autocorrect="off"
            autocapitalize="none"
            spellcheck="false"
          />
          <button
            v-if="store.logQuery"
            type="button"
            class="input-action-btn"
            :aria-label="t('usage.clearSearch')"
            @click="store.logQuery = ''"
          >
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true">
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        </search>
        <div class="row">
          <div class="seg" role="radiogroup" :aria-label="t('usage.levelAria')">
            <label class="seg-item">
              <input
                type="radio"
                name="logLevel"
                value="all"
                :checked="store.logLevel === 'all'"
                @change="setLogLevel('all')"
              />
              <span>{{ t("usage.levelAll") }}</span>
            </label>
            <label class="seg-item">
              <input
                type="radio"
                name="logLevel"
                value="warn"
                :checked="store.logLevel === 'warn'"
                @change="setLogLevel('warn')"
              />
              <span>{{ t("usage.levelWarn") }}</span>
            </label>
            <label class="seg-item">
              <input
                type="radio"
                name="logLevel"
                value="steps"
                :checked="store.logLevel === 'steps'"
                @change="setLogLevel('steps')"
              />
              <span>{{ t("usage.levelSteps") }}</span>
            </label>
          </div>
          <label class="switch-label">
            <input
              id="chkVmLogs"
              type="checkbox"
              role="switch"
              switch
              :checked="store.includeVmLogs"
              @change="onVmToggle"
            />
            <span>{{ t("usage.includeVmLogs") }}</span>
          </label>
        </div>
      </div>
      <div class="card-body">
        <pre id="logOut" ref="logBoxRef" class="code-box log-box">{{ filteredLogText }}</pre>
      </div>
    </section>
  </div>
</template>
