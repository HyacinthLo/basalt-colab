<script setup lang="ts">
import { computed } from "vue";
import { baseState, currentG4Rate, store } from "../composables/useConsoleStore";
import { t } from "../i18n";
import { formatAllocBackend, formatStage, isPreAlloc, mmss, parseAllocStage } from "../utils/format";

const speedText = computed(() => {
  const b = store.status?.basalt;
  const spd = b?.busy && b.live_tok_s != null ? b.live_tok_s : b?.last_tok_s;
  return spd != null ? `${spd.toFixed(1)} tok/s` : "—";
});

const hitText = computed(() => {
  const b = store.status?.basalt || {};
  if (baseState.value === "ready" && (b.hit_rate != null || b.pcie_share != null)) {
    const hit = b.hit_rate != null ? `${(b.hit_rate * 100).toFixed(1)}%` : "—";
    const pcie = b.pcie_share != null ? `${(b.pcie_share * 100).toFixed(1)}%` : "—";
    return t("kpi.vramHit", { hit, pcie });
  }
  if (baseState.value === "ready") return t("kpi.readyNoReq");
  if (baseState.value === "starting") return t("kpi.startingWait");
  return t("kpi.offSpeed");
});

const activityInfo = computed(() => {
  const st = store.status || {};
  if (baseState.value === "ready") {
    const left = Math.min(
      (st.idle_stop_min || 30) * 60 - (st.idle_s || 0),
      (st.max_hours || 6) * 3600 - (st.ran || 0)
    );
    return {
      val: st.active ? t("kpi.activeReqs", { n: st.active }) : t("kpi.idleFor", { time: mmss(st.idle_s) }),
      sub: t("kpi.autoStopIn", { left: mmss(left), served: st.served || 0 }),
    };
  }
  if (baseState.value === "starting") {
    const pre = isPreAlloc(st);
    const alloc = parseAllocStage(st.stage);
    if (pre) {
      return {
        val: alloc ? t("kpi.queueWaiting") : t("kpi.allocating"),
        sub: alloc
          ? t("kpi.allocAttempt", { attempt: alloc.attempt, elapsed: alloc.elapsed })
          : t("kpi.allocatingVia", { via: formatAllocBackend(st.alloc_backend, "") }),
      };
    }
    return { val: t("kpi.loadingModel"), sub: formatStage(st.stage, st.steps) };
  }
  if (baseState.value === "stopping") {
    return { val: t("kpi.stopping"), sub: t("kpi.freeingInstance") };
  }
  return { val: t("kpi.off"), sub: t("kpi.offBilling") };
});

const sessionCuText = computed(() => (store.status?.cu != null ? `${store.status.cu.toFixed(2)} CU` : "0.00 CU"));

const ranText = computed(() => {
  const st = store.status || {};
  if (baseState.value === "ready") {
    const via = st.mcp_runtime_name ? "MCP" : "CLI";
    return t("kpi.ranVia", { time: mmss(st.ran), via, rate: currentG4Rate.value });
  }
  if (baseState.value === "starting" && !isPreAlloc(st)) {
    return st.ran != null
      ? t("kpi.allocatedLoading", { time: mmss(st.ran) })
      : t("kpi.allocatedLoadingNoTime");
  }
  if (baseState.value === "starting") return t("kpi.notAllocatedYet");
  if (baseState.value === "stopping") return t("kpi.stoppingBilling");
  return t("kpi.notRunningFree");
});

const monthCuText = computed(() =>
  store.usageData ? `${Number(store.usageData.month_cu || 0).toFixed(2)} CU` : "—"
);

const totalsText = computed(() => {
  const u = store.usageData;
  if (!u) return t("kpi.loadingUsage");
  return t("kpi.totalsSummary", {
    today: Number(u.today_cu || 0).toFixed(2),
    total: Number(u.total_cu || 0).toFixed(1),
    hours: Number(u.total_hours || 0).toFixed(1),
  });
});
</script>

<template>
  <section class="kpi-grid" :aria-label="t('kpi.aria')">
    <div class="kpi-card">
      <p class="kpi-label">{{ t("kpi.throughput") }}</p>
      <p id="kpiSpeed" class="kpi-value tabular">{{ speedText }}</p>
      <p id="kpiHit" class="kpi-sub tabular">{{ hitText }}</p>
    </div>
    <div class="kpi-card">
      <p class="kpi-label">{{ t("kpi.status") }}</p>
      <p id="kpiActivity" class="kpi-value tabular">{{ activityInfo.val }}</p>
      <p id="kpiIdle" class="kpi-sub tabular">{{ activityInfo.sub }}</p>
    </div>
    <div class="kpi-card">
      <p class="kpi-label">{{ t("kpi.sessionCost") }}</p>
      <p id="kpiSessionCu" class="kpi-value tabular">{{ sessionCuText }}</p>
      <p id="kpiRan" class="kpi-sub tabular">{{ ranText }}</p>
    </div>
    <div class="kpi-card">
      <p class="kpi-label">{{ t("kpi.monthCu") }}</p>
      <p id="kpiMonthCu" class="kpi-value tabular">{{ monthCuText }}</p>
      <p id="kpiTotals" class="kpi-sub tabular">{{ totalsText }}</p>
    </div>
  </section>
</template>
