<script setup lang="ts">
import { computed, ref, watch } from "vue";
import { baseState, loadedPacks, openLogsView, runGpuAction, store } from "../composables/useConsoleStore";
import { locale, t } from "../i18n";
import {
  findScenarioMeta,
  formatStage,
  formatStepLabel,
  isMistralModel,
  isPreAlloc,
  mmss,
  parseAllocStage,
  shortNodeName,
} from "../utils/format";

const detailsOpen = ref(true);

watch(baseState, (next, prev) => {
  if (prev !== next) detailsOpen.value = next === "starting";
});

const steps = computed(() => store.status?.steps || []);

const visible = computed(() => {
  if (!store.status) return false;
  return baseState.value === "starting" || (steps.value.length > 0 && baseState.value === "ready" && store.page === "overview");
});

const preAlloc = computed(() => isPreAlloc(store.status));
const allocInfo = computed(() => (baseState.value === "starting" ? parseAllocStage(store.status?.stage) : null));
const failedCount = computed(() => (allocInfo.value ? Math.max(0, allocInfo.value.attempt - 1) : 0));
const effectiveStopping = computed(() => baseState.value === "stopping" || store.controlAction === "stop");

const modelFamily = computed(() => {
  const st = store.status;
  return st?.model_family || (String(st?.model || "").toLowerCase().includes("mistral") ? "mistral5-flash" : "deepseek41");
});

const bootView = computed(() => {
  const st = store.status || {};
  const list = steps.value;
  const lastStep = list[list.length - 1];
  const stageText = formatStage(st.stage, list);

  if (baseState.value === "ready") {
    return {
      title: t("boot.readyTitle"),
      pillText: t("boot.billingPill"),
      pillCls: "boot-pill billing",
      stageText: t("boot.readyStage", {
        count: list.length,
        elapsed: lastStep ? mmss(lastStep.elapsed_s) : "—",
      }),
      pctText: "100%",
      pctColor: "var(--success)",
      barVal: 100 as number | undefined,
      barCls: "boot-progress done",
      subHint: t("boot.readyHint"),
      showRetryAlert: false,
      retrySevere: false,
      retryTitle: "",
      retryDesc: "",
      showStepsEmpty: false,
    };
  }

  if (preAlloc.value) {
    const warnTone = failedCount.value >= 2;
    const severe = failedCount.value >= 5;
    const diag = st.alloc_diag;
    const nodeName = shortNodeName(diag?.exit_node);
    const avgS = typeof diag?.avg_attempt_s === "number" ? Math.round(diag.avg_attempt_s) : null;
    const lastS = typeof diag?.last_attempt_s === "number" ? diag.last_attempt_s : null;
    let retryTitle = severe
      ? t("boot.retrySevereTitle", { n: failedCount.value })
      : t("boot.retryWarnTitle", { n: failedCount.value });
    let retryDesc = severe
      ? t("boot.retrySevereDesc", { node: nodeName })
      : t("boot.retryWarnDesc", { node: nodeName });

    if (diag?.last_kind === "regional_stockout") {
      const waitDisplayS = lastS !== null ? Math.round(lastS) : avgS;
      retryTitle = severe
        ? t("boot.stockoutSevereTitle", { node: nodeName, n: failedCount.value })
        : t("boot.stockoutWarnTitle", { node: nodeName, n: failedCount.value });
      const waitPrefix = waitDisplayS !== null ? t("boot.stockoutWaitPrefix", { sec: waitDisplayS }) : "";
      retryDesc = t("boot.stockoutDesc", { waitPrefix });
    } else if (diag?.last_kind === "concurrency_conflict") {
      const sep = locale.value === "zh-CN" ? "\u3001" : ", ";
      const sessList = (diag.active_sessions || []).slice(0, 3).join(sep);
      retryTitle = t("boot.concTitle");
      retryDesc = t("boot.concDesc", { list: sessList ? ` (${sessList})` : "" });
    } else if (diag?.last_kind === "precondition_fast_reject") {
      retryTitle = t("boot.fastRejectTitle", { node: nodeName });
      retryDesc = t("boot.fastRejectDesc", { sec: lastS ?? "<10" });
    } else if (diag?.last_kind === "rate_limit" || allocInfo.value?.cooldown) {
      retryTitle = t("boot.rateLimitTitle");
      retryDesc = t("boot.rateLimitDesc");
    } else if (diag?.last_kind === "deadline") {
      retryTitle = t("boot.deadlineTitle");
      retryDesc = t("boot.deadlineDesc");
    }

    return {
      title: allocInfo.value ? t("boot.queueTitle") : t("boot.allocTitle"),
      pillText: t("boot.freePill"),
      pillCls: "boot-pill free",
      stageText,
      pctText: allocInfo.value ? t("boot.attemptN", { n: allocInfo.value.attempt }) : t("boot.waitingAlloc"),
      pctColor: warnTone ? "var(--warn)" : "var(--primary)",
      barVal: undefined as number | undefined,
      barCls: warnTone ? "boot-progress warn" : "boot-progress",
      subHint: allocInfo.value
        ? t("boot.queueSubHint", {
            elapsed: allocInfo.value.elapsed,
            capPart: allocInfo.value.cap ? t("boot.queueCapPart", { cap: allocInfo.value.cap }) : "",
            retryIn: allocInfo.value.retryIn,
          })
        : t("boot.allocSubHint"),
      showRetryAlert: Boolean(allocInfo.value && failedCount.value >= 2),
      retrySevere: severe,
      retryTitle,
      retryDesc,
      showStepsEmpty: true,
    };
  }

  const expectedSteps = isMistralModel(modelFamily.value) ? 5 : st.uncensor === "original" ? 10 : 12;
  const pct = Math.min(95, Math.max(10, Math.round((Math.max(1, list.length) / expectedSteps) * 100)));
  const sc = findScenarioMeta(loadedPacks.value, modelFamily.value, st.quant || "");
  return {
    title: t("boot.loadingTitle"),
    pillText: t("boot.allocatedPill"),
    pillCls: "boot-pill billing",
    stageText,
    pctText: list.length > 0 ? t("boot.stepProgress", { pct, n: list.length }) : t("boot.allocatedShort"),
    pctColor: "var(--primary)",
    barVal: pct as number | undefined,
    barCls: "boot-progress",
    subHint: sc
      ? t("boot.loadingSubHintPreset", { title: sc.title, code: sc.code, eta: sc.eta })
      : t("boot.loadingSubHintDefault"),
    showRetryAlert: false,
    retrySevere: false,
    retryTitle: "",
    retryDesc: "",
    showStepsEmpty: false,
  };
});

const renderedSteps = computed(() =>
  steps.value.map((x) => ({
    key: `${x.key}-${x.elapsed_s}`,
    label: formatStepLabel(x),
    time: mmss(x.elapsed_s),
  }))
);
</script>

<template>
  <section v-show="visible" id="bootCard" class="card" :aria-label="t('boot.aria')">
    <details id="bootDetails" :open="detailsOpen" @toggle="detailsOpen = ($event.target as HTMLDetailsElement).open">
      <summary class="boot-compact-summary">
        <span class="row" style="gap:8px;min-width:0;">
          <strong id="bootTitle" style="color:var(--text);">{{ bootView.title }}</strong>
          <span id="bootBillingPill" :class="bootView.pillCls">{{ bootView.pillText }}</span>
          <span id="bootStageText" class="ctrl-hint">{{ bootView.stageText }}</span>
        </span>
        <span
          id="bootPct"
          class="mono tabular"
          style="font-size:13px;font-weight:600;flex-shrink:0;"
          :style="{ color: bootView.pctColor }"
        >{{ bootView.pctText }}</span>
      </summary>
      <div class="card-body" style="padding-top:10px;border-top:1px solid var(--border);">
        <progress
          id="bootBar"
          :class="bootView.barCls"
          max="100"
          :value="bootView.barVal"
          aria-labelledby="bootTitle"
        ></progress>
        <div class="boot-meta-bar">
          <span id="bootSubHint">{{ bootView.subHint }}</span>
          <button id="btnBootLogs" type="button" class="btn btn-ghost btn-sm" @click="openLogsView(false)">
            {{ t("boot.viewLiveLogs") }}
          </button>
        </div>

        <div
          v-if="bootView.showRetryAlert"
          id="bootRetryAlert"
          class="boot-alert"
          :class="{ severe: bootView.retrySevere }"
          role="status"
        >
          <div class="alert-body">
            <div id="bootRetryTitle" class="boot-alert-title">{{ bootView.retryTitle }}</div>
            <div id="bootRetryDesc">{{ bootView.retryDesc }}</div>
          </div>
          <div class="alert-actions">
            <button id="btnBootAlertLogs" type="button" class="btn btn-sm" @click="openLogsView(true)">
              {{ t("boot.viewFailLogs") }}
            </button>
            <button
              id="btnBootAlertCancel"
              type="button"
              class="btn btn-soft-danger btn-sm"
              :disabled="effectiveStopping"
              @click="runGpuAction('stop')"
            >
              {{ t("boot.cancelQueue") }}
            </button>
          </div>
        </div>

        <p v-if="bootView.showStepsEmpty" id="bootStepsEmpty" class="boot-empty-hint">
          {{ t("boot.freeCancelHint") }}
        </p>

        <ul id="bootSteps" class="step-list">
          <li v-for="item in renderedSteps" :key="item.key" class="step-item">
            <span class="step-icon" aria-hidden="true">✓</span>
            <span>{{ item.label }}</span>
            <span class="step-time tabular">{{ item.time }}</span>
          </li>
        </ul>
      </div>
    </details>
  </section>
</template>
