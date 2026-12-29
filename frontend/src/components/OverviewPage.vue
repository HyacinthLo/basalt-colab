<script setup lang="ts">
import { computed, ref } from "vue";
import {
  activeProxyNode,
  baseState,
  buildQuickFill,
  copyWithToast,
  currentG4Rate,
  dirtySummary,
  discardDraft,
  loadedPacks,
  openNodeDialog,
  saveDraftConfig,
  selectProxyNode,
  setFieldValidity,
  setPage,
  store,
  switchDraftModelFamily,
  testProxyNode,
} from "../composables/useConsoleStore";
import { t } from "../i18n";
import { isValidHttpUrl } from "../utils/dom";
import { getFamilyExtraQuants, getFamilyScenarios, isMistralModel } from "../utils/format";
import QuickFillList from "./QuickFillList.vue";
import SelectTrigger from "./SelectTrigger.vue";

const customUrlTouched = ref(false);
const copiedAll = ref(false);
let copyAllTimer: ReturnType<typeof setTimeout> | null = null;

const basalt = computed(() => store.draftConfig?.basalt);
const colab = computed(() => store.draftConfig?.colab);
const modelFamily = computed(() => basalt.value?.model || "deepseek41");
const isM5 = computed(() => isMistralModel(modelFamily.value));
const currentQuant = computed(() => basalt.value?.quant || (isM5.value ? "mxfp4" : "stq-1.75"));

const scenarios = computed(() => getFamilyScenarios(loadedPacks.value, modelFamily.value));
const extraQuants = computed(() => getFamilyExtraQuants(loadedPacks.value, modelFamily.value));

const showExtraSelect = computed(() => !isM5.value);
const showCustomUrl = computed(() => currentQuant.value === "custom");
const showExtraRow = computed(() => showExtraSelect.value || showCustomUrl.value);
const extraSelectVal = computed(() =>
  extraQuants.value.some((x) => x.quant === currentQuant.value) ? currentQuant.value : ""
);

const uncensorEffective = computed(
  () => Boolean(basalt.value?.uncensor) && Number(basalt.value?.uncensor_scale ?? 1) > 0
);
const scaleValue = computed(() => {
  const raw = Number(basalt.value?.uncensor_scale ?? 1.0);
  return Math.min(1.5, Math.max(0.5, raw > 0 ? raw : 1.0));
});
const scaleProgress = computed(() => {
  const pct = ((scaleValue.value - 0.5) / (1.5 - 0.5)) * 100;
  return `${Math.min(100, Math.max(0, pct)).toFixed(1)}%`;
});
const scaleLabel = computed(() => {
  if (!uncensorEffective.value) return t("overview.offLabel");
  const raw = Number(basalt.value?.uncensor_scale ?? 1.0);
  return `×${raw.toFixed(2).replace(/\.00$/, ".0")}`;
});

const effortStr = computed(() => String(basalt.value?.effort || "high").toLowerCase());
const effortHint = computed(() =>
  ["low", "high", "max"].includes(effortStr.value)
    ? t("overview.effortDefaultHint")
    : t("overview.effortCustomHint", { val: effortStr.value })
);

const SLOT_PRESETS = [1, 2, 4, 8] as const;
const rawMaxRunning = computed(() => {
  const n = Number(basalt.value?.max_running ?? 0);
  return Number.isInteger(n) && n >= 0 ? n : 0;
});
const effectiveMaxRunning = computed(() => (rawMaxRunning.value === 0 ? 1 : rawMaxRunning.value));
const maxRunningTag = computed(() => {
  if (rawMaxRunning.value === 0) return t("overview.slotsDefaultTag");
  if (rawMaxRunning.value === 1) return t("overview.slotsSingleTag");
  if ((SLOT_PRESETS as readonly number[]).includes(rawMaxRunning.value)) {
    return t("overview.slotsMultiTag", { n: rawMaxRunning.value });
  }
  return t("overview.slotsCustomTag", { n: rawMaxRunning.value });
});
const maxRunningHint = computed(() => {
  if (rawMaxRunning.value === 0) return t("overview.slotsDefaultHint");
  if (rawMaxRunning.value === 1) return t("overview.slotsSingleHint");
  return t("overview.slotsMultiHint", { n: rawMaxRunning.value });
});

const allocBackend = computed(() => colab.value?.alloc_backend || "auto");
const allocHint = computed(() =>
  allocBackend.value === "mcp"
    ? t("overview.allocMcpHint")
    : allocBackend.value === "cli"
      ? t("overview.allocCliHint")
      : t("overview.allocAutoHint")
);

const proxyNodesList = computed(() => store.proxyNodes?.nodes || []);
const activeNodeId = computed(() => store.proxyNodes?.active_id ?? activeProxyNode.value?.id ?? "");
const activeNodeSummary = computed(() => activeProxyNode.value);
const activeNodeBadge = computed(() => {
  const pn = activeNodeSummary.value;
  if (!pn || !pn.id) {
    const dt = store.proxyNodes?.direct_last_test;
    if (dt?.ok) {
      const loc = [dt.country, dt.city || dt.region].filter(Boolean).join(" ");
      const ms = typeof dt.latency_ms === "number" ? `${dt.latency_ms}ms` : "";
      return { text: [loc || t("common.direct"), ms].filter(Boolean).join(" · "), cls: dt.colab_ok ? "ok" : "warn" };
    }
    return { text: t("common.direct"), cls: "" };
  }
  if (pn.error) return { text: t("overview.proxyErrPrefix", { err: pn.error.slice(0, 28) }), cls: "err" };
  if (pn.kind === "vless" && !pn.running) {
    return {
      text: pn.core_installing ? t("overview.proxyCoreInstalling") : t("overview.proxyVlessStopped"),
      cls: "warn",
    };
  }
  const res = pn.last_test;
  if (res?.ok) {
    const loc = [res.country, res.city || res.region].filter(Boolean).join(" ");
    const ms = typeof res.latency_ms === "number" ? `${res.latency_ms}ms` : "";
    return {
      text: [loc || pn.protocol_summary || pn.kind.toUpperCase(), ms].filter(Boolean).join(" · "),
      cls: res.colab_ok ? "ok" : "warn",
    };
  }
  return { text: pn.protocol_summary || pn.kind.toUpperCase(), cls: "primary" };
});

async function onProxyNodeChange(e: Event): Promise<void> {
  const sel = e.target as HTMLSelectElement;
  const targetId = sel.value;
  const ok = await selectProxyNode(targetId);
  if (!ok) {
    sel.value = activeNodeId.value;
  }
}

const customUrlInvalid = computed(() => store.invalidFields.has("ovCustomUrl"));

const running = computed(() => baseState.value === "ready");
const busyStartStop = computed(
  () =>
    store.controlAction !== null ||
    Boolean(store.status?.restarting) ||
    baseState.value === "starting" ||
    baseState.value === "stopping"
);

const dirtyText = computed(() => {
  const { hot, cold, hasChanges, hasInvalid } = dirtySummary.value;
  if (hasInvalid) return t("overview.dirtyInvalid", { n: store.invalidFields.size });
  if (!hasChanges) return t("overview.dirtyClean");
  if (cold.length > 0 && running.value) {
    return hot.length
      ? t("overview.dirtyColdHot", { cold: cold.length, hot: hot.length })
      : t("overview.dirtyColdOnly", { cold: cold.length });
  }
  if (!running.value) return t("overview.dirtyOff", { n: hot.length + cold.length });
  return t("overview.dirtyHot", { n: hot.length });
});

const qfSummaryHint = computed(() =>
  store.status?.model ? t("overview.qfHintModel", { model: store.status.model }) : t("overview.qfHintDefault")
);

function selectQuant(q: string): void {
  if (!store.draftConfig || !q) return;
  store.draftConfig.basalt.quant = q;
  if (q !== "custom") {
    store.draftConfig.basalt.pack_url = "";
    customUrlTouched.value = false;
    setFieldValidity("ovCustomUrl", true);
  }
}

function setUncensor(on: boolean): void {
  if (!store.draftConfig) return;
  store.draftConfig.basalt.uncensor = on;
  if (on && Number(store.draftConfig.basalt.uncensor_scale) <= 0) {
    store.draftConfig.basalt.uncensor_scale = 1.0;
  }
}

function onScaleInput(e: Event): void {
  if (!store.draftConfig) return;
  const v = Number((e.target as HTMLInputElement).value);
  store.draftConfig.basalt.uncensor_scale = v;
  store.draftConfig.basalt.uncensor = v > 0;
}

function setEffort(val: string): void {
  if (!store.draftConfig) return;
  store.draftConfig.basalt.effort = val;
}

function setMaxRunning(slots: number): void {
  if (!store.draftConfig) return;
  if (slots === 1 && store.savedConfig?.basalt.max_running === 0) {
    store.draftConfig.basalt.max_running = 0;
  } else {
    store.draftConfig.basalt.max_running = slots;
  }
}

function setAllocBackend(val: string): void {
  if (!store.draftConfig) return;
  store.draftConfig.colab.alloc_backend = val;
}

function onCustomUrlInput(e: Event): void {
  if (!store.draftConfig) return;
  const val = (e.target as HTMLInputElement).value.trim();
  store.draftConfig.basalt.pack_url = val;
  if (customUrlTouched.value || store.invalidFields.has("ovCustomUrl")) {
    setFieldValidity("ovCustomUrl", isValidHttpUrl(val));
  }
}

function onCustomUrlBlur(): void {
  if (!store.draftConfig || store.draftConfig.basalt.quant !== "custom") return;
  customUrlTouched.value = true;
  setFieldValidity("ovCustomUrl", isValidHttpUrl(store.draftConfig.basalt.pack_url || ""));
}

async function copyAllQuickFill(): Promise<void> {
  const ok = await copyWithToast(buildQuickFill("dsh").fullText, t("store.copiedAll"));
  if (!ok) return;
  copiedAll.value = true;
  if (copyAllTimer) clearTimeout(copyAllTimer);
  copyAllTimer = setTimeout(() => {
    copiedAll.value = false;
    copyAllTimer = null;
  }, 1400);
}
</script>

<template>
  <div id="page-overview" class="page-stack view-enter">
    <section class="card">
      <div class="card-head">
        <div>
          <h2>{{ t("overview.title") }}</h2>
          <p>{{ t("overview.subtitle") }}</p>
        </div>
      </div>

      <div class="card-body">
        <div class="family-bar">
          <div class="seg" role="radiogroup" :aria-label="t('overview.familyAria')">
            <label class="seg-item">
              <input
                type="radio"
                name="ovModelFamily"
                value="deepseek41"
                :checked="modelFamily === 'deepseek41'"
                @change="switchDraftModelFamily('deepseek41')"
              />
              <span>DeepSeek-V4.1-Flash</span>
            </label>
            <label class="seg-item">
              <input
                type="radio"
                name="ovModelFamily"
                value="mistral5-flash"
                :checked="modelFamily === 'mistral5-flash'"
                @change="switchDraftModelFamily('mistral5-flash')"
              />
              <span>{{ t("overview.mistralExperimental") }}</span>
            </label>
          </div>
          <span id="ovFamilyMeta" class="ctrl-hint tabular">{{ t("overview.g4RateRef", { rate: currentG4Rate }) }}</span>
        </div>

        <div id="scenarioGrid" class="scenario-grid" role="radiogroup" :aria-label="t('overview.scenariosAria')">
          <label
            v-for="sc in scenarios"
            :key="sc.quant"
            class="sc-card"
            :class="{ selected: sc.quant === currentQuant }"
            :data-quant="sc.quant"
          >
            <input
              type="radio"
              name="primaryScenario"
              :value="sc.quant"
              :checked="sc.quant === currentQuant"
              @change="selectQuant(sc.quant)"
            />
            <div class="sc-top">
              <div class="sc-title-row">
                <span class="sc-title">{{ sc.title }}</span>
                <span class="sc-code">{{ sc.code }}</span>
              </div>
              <span class="sc-radio-dot" aria-hidden="true"></span>
            </div>
            <p class="sc-desc">{{ sc.desc }}</p>
            <div class="sc-meta tabular">
              <span>{{ t("overview.bootEtaPrefix", { eta: sc.eta }) }}</span>
              <span>{{ t("overview.speedPrefix", { speed: sc.speed }) }}</span>
              <span>{{ sc.metric }}</span>
            </div>
          </label>
        </div>

        <div v-if="isM5" id="ovMistralNote" class="model-note" style="margin-top:14px;">
          {{ t("overview.mistralNotePrefix") }}<code>fp8</code>{{ t("overview.mistralNoteOr") }}<code>int8</code>{{ t("overview.mistralNoteSuffix") }}
        </div>

        <div class="control-strip">
          <div id="ovUncensorBlock" class="ctrl-block">
            <div class="ctrl-label">
              <span>{{ t("overview.uncensorTitle") }}</span>
              <span id="ovScaleLabel" class="mono tabular" style="color:var(--primary);">{{ scaleLabel }}</span>
            </div>
            <div class="seg" role="radiogroup" :aria-label="t('overview.ablitAria')">
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovUncensor"
                  value="true"
                  :checked="uncensorEffective"
                  @change="setUncensor(true)"
                />
                <span>{{ t("common.enabled") }}</span>
              </label>
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovUncensor"
                  value="false"
                  :checked="!uncensorEffective"
                  @change="setUncensor(false)"
                />
                <span>{{ t("common.original") }}</span>
              </label>
            </div>
            <div v-if="uncensorEffective" id="ovScaleWrap" class="row" style="gap:10px;margin-top:2px;">
              <span class="ctrl-hint" style="flex-shrink:0;">{{ t("overview.strength") }}</span>
              <input
                id="ovScaleRange"
                type="range"
                min="0.5"
                max="1.5"
                step="0.05"
                :value="scaleValue"
                :aria-valuetext="scaleLabel"
                :style="{ '--slider-progress': scaleProgress }"
                :aria-label="t('overview.strengthAria')"
                @input="onScaleInput"
              />
            </div>
          </div>

          <div class="ctrl-block">
            <div class="ctrl-label">
              <span>{{ t("overview.effortTitle") }}</span>
              <span class="ctrl-hint">{{ t("overview.instantTag") }}</span>
            </div>
            <div class="seg" role="radiogroup" :aria-label="t('overview.effortAria')">
              <label v-for="lv in ['low', 'high', 'max']" :key="lv" class="seg-item">
                <input
                  type="radio"
                  name="ovEffort"
                  :value="lv"
                  :checked="effortStr === lv"
                  @change="setEffort(lv)"
                />
                <span>{{ lv }}</span>
              </label>
            </div>
            <span id="ovEffortHint" class="ctrl-hint">{{ effortHint }}</span>
          </div>

          <div id="ovMaxRunningBlock" class="ctrl-block">
            <div class="ctrl-label">
              <span>{{ t("overview.slotsTitle") }}</span>
              <span
                id="ovMaxRunningTag"
                class="ctrl-hint tabular"
                :style="effectiveMaxRunning >= 2 ? 'color:var(--primary);' : undefined"
              >{{ maxRunningTag }}</span>
            </div>
            <div
              class="seg"
              role="radiogroup"
              :aria-label="t('overview.slotsAria')"
              aria-describedby="ovMaxRunningHint"
            >
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovMaxRunning"
                  value="1"
                  :checked="effectiveMaxRunning === 1"
                  @change="setMaxRunning(1)"
                />
                <span>{{ t("overview.slotsOpt1") }}</span>
              </label>
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovMaxRunning"
                  value="2"
                  :checked="effectiveMaxRunning === 2"
                  @change="setMaxRunning(2)"
                />
                <span>2</span>
              </label>
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovMaxRunning"
                  value="4"
                  :checked="effectiveMaxRunning === 4"
                  @change="setMaxRunning(4)"
                />
                <span>{{ t("overview.slotsOpt4") }}</span>
              </label>
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovMaxRunning"
                  value="8"
                  :checked="effectiveMaxRunning === 8"
                  @change="setMaxRunning(8)"
                />
                <span>8</span>
              </label>
            </div>
            <span id="ovMaxRunningHint" class="ctrl-hint">{{ maxRunningHint }}</span>
          </div>

          <div class="ctrl-block">
            <div class="ctrl-label">
              <span>{{ t("overview.allocTitle") }}</span>
              <span class="ctrl-hint">{{ t("overview.nextAllocTag") }}</span>
            </div>
            <div class="seg" role="radiogroup" :aria-label="t('overview.allocAria')">
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovAllocBackend"
                  value="auto"
                  :checked="allocBackend === 'auto'"
                  @change="setAllocBackend('auto')"
                />
                <span>{{ t("overview.allocAuto") }}</span>
              </label>
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovAllocBackend"
                  value="mcp"
                  :checked="allocBackend === 'mcp'"
                  @change="setAllocBackend('mcp')"
                />
                <span>{{ t("overview.allocMcp") }}</span>
              </label>
              <label class="seg-item">
                <input
                  type="radio"
                  name="ovAllocBackend"
                  value="cli"
                  :checked="allocBackend === 'cli'"
                  @change="setAllocBackend('cli')"
                />
                <span>{{ t("overview.allocCli") }}</span>
              </label>
            </div>
            <span id="ovAllocHint" class="ctrl-hint">{{ allocHint }}</span>
          </div>
        </div>

        <div v-if="store.proxyNodesSupported" id="ovProxyNodeBar" class="node-strip">
          <div class="node-strip-info">
            <div class="node-strip-head">
              <label for="ovProxyNodeSelect" style="margin:0;cursor:pointer;">{{ t("overview.proxyTitle") }}</label>
              <span id="ovProxyNodeBadge" class="node-pill tabular" :class="activeNodeBadge.cls">
                {{ activeNodeBadge.text }}
              </span>
            </div>
            <span class="ctrl-hint">{{ t("overview.proxyDesc") }}</span>
          </div>
          <div class="node-strip-controls">
            <select
              id="ovProxyNodeSelect"
              name="proxy_node"
              class="select input-sm node-strip-select"
              :aria-label="t('overview.proxyAria')"
              :value="activeNodeId"
              :disabled="store.nodeBusy"
              @change="onProxyNodeChange"
            >
              <SelectTrigger />
              <option value="">{{ t("overview.proxyDirectOpt") }}</option>
              <option v-for="node in proxyNodesList" :key="node.id" :value="node.id">
                {{ node.name }} ({{ node.protocol_summary }})
              </option>
            </select>
            <button
              id="btnOvTestNode"
              type="button"
              class="btn btn-sm"
              :disabled="store.testingNodeId !== null || store.nodeBusy"
              @click="testProxyNode(activeNodeId)"
            >{{ store.testingNodeId === activeNodeId ? t("overview.testing") : t("overview.test") }}</button>
            <button
              id="btnOvManageNodes"
              type="button"
              class="btn btn-soft-primary btn-sm"
              @click="openNodeDialog(proxyNodesList.length ? 'list' : 'add')"
            >{{ proxyNodesList.length ? t("overview.manageNodes") : t("overview.addNode") }}</button>
          </div>
        </div>

        <div
          v-if="showExtraRow"
          id="ovExtraPackRow"
          class="between"
          style="margin-top:14px;padding-top:14px;border-top:1px solid var(--border);align-items:flex-start;"
        >
          <div v-if="showExtraSelect" id="ovExtraQuantField" class="field" style="min-width:240px;flex:1;">
            <label for="ovExtraQuant">{{ t("overview.extraQuantLabel") }}</label>
            <select
              id="ovExtraQuant"
              name="extra_quant"
              class="select input-sm"
              :aria-label="t('overview.extraQuantAria')"
              :value="extraSelectVal"
              @change="selectQuant(($event.target as HTMLSelectElement).value)"
            >
              <SelectTrigger />
              <option value="" disabled>{{ t("overview.extraQuantPlaceholder") }}</option>
              <option v-for="opt in extraQuants" :key="opt.quant" :value="opt.quant">{{ opt.label }}</option>
            </select>
          </div>
          <div v-if="showCustomUrl" id="ovCustomUrlWrap" class="field" style="min-width:280px;flex:2;">
            <label for="ovCustomUrl">{{ t("overview.customUrlLabel") }}</label>
            <input
              id="ovCustomUrl"
              class="input input-sm mono"
              type="url"
              placeholder="https://huggingface.co/.../model.basalt"
              :value="basalt?.pack_url || ''"
              :aria-invalid="customUrlInvalid ? 'true' : undefined"
              :aria-describedby="customUrlInvalid ? 'ovCustomUrlErr' : undefined"
              @input="onCustomUrlInput"
              @blur="onCustomUrlBlur"
            />
            <span v-if="customUrlInvalid" id="ovCustomUrlErr" class="field-error">
              {{ t("overview.customUrlErr") }}
            </span>
          </div>
        </div>
      </div>

      <div class="card-foot">
        <span
          id="ovDirtyStatus"
          :class="dirtySummary.hasChanges || dirtySummary.hasInvalid ? 'dirty-note' : 'clean-note'"
        >{{ dirtyText }}</span>
        <div class="row">
          <button
            v-if="dirtySummary.hasChanges || dirtySummary.hasInvalid"
            id="btnOvDiscard"
            type="button"
            class="btn btn-ghost btn-sm"
            @click="discardDraft"
          >{{ t("overview.discard") }}</button>
          <button
            id="btnOvSave"
            type="button"
            class="btn btn-primary btn-sm"
            :disabled="!dirtySummary.hasChanges || dirtySummary.hasInvalid || store.savingConfig"
            @click="saveDraftConfig('save')"
          >{{ t("overview.saveConfig") }}</button>
          <button
            v-if="dirtySummary.hasChanges"
            id="btnOvSaveApply"
            type="button"
            :class="running ? 'btn btn-warn btn-sm' : 'btn btn-soft-primary btn-sm'"
            :disabled="dirtySummary.hasInvalid || !store.draftConfig || store.savingConfig || busyStartStop"
            @click="saveDraftConfig('apply')"
          >{{ running ? t("overview.saveAndRestart") : t("overview.saveAndStart") }}</button>
        </div>
      </div>
    </section>

    <details id="ovQuickFillAcc" class="card qf-acc">
      <summary :aria-label="t('overview.qfSummaryAria')">
        <div class="qf-summary-main">
          <span class="qf-summary-title">{{ t("overview.qfTitle") }}</span>
          <span id="ovQfSummaryHint" class="qf-summary-sub">{{ qfSummaryHint }}</span>
        </div>
        <div class="row">
          <button
            id="btnOvCopyAll"
            type="button"
            class="btn btn-soft-primary btn-sm"
            :data-copied="copiedAll ? 'true' : undefined"
            @click.prevent.stop="copyAllQuickFill"
          >{{ copiedAll ? t("common.copied") : t("overview.copyAll") }}</button>
          <button
            id="btnGoClients"
            type="button"
            class="btn btn-ghost btn-sm"
            @click.prevent.stop="setPage('clients')"
          >{{ t("overview.allClients") }}</button>
        </div>
      </summary>
      <QuickFillList client-id="dsh" list-id="ovQuickFill" />
    </details>
  </div>
</template>
