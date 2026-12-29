<script setup lang="ts">
import { computed } from "vue";
import {
  baseState,
  dirtySummary,
  discardDraft,
  loadConfig,
  saveDraftConfig,
  saveRawToml,
  setFieldValidity,
  store,
  switchDraftModelFamily,
  toast,
} from "../composables/useConsoleStore";
import { t } from "../i18n";
import { DEFAULT_CONFIG_META, formatCtx, isMistralModel } from "../utils/format";
import SelectTrigger from "./SelectTrigger.vue";

const basalt = computed(() => store.draftConfig?.basalt);
const colab = computed(() => store.draftConfig?.colab);
const proxyCfg = computed(() => store.draftConfig?.proxy);
const sampling = computed(() => store.draftConfig?.basalt.sampling);

const modelFamily = computed(() => basalt.value?.model || "deepseek41");
const isM5 = computed(() => isMistralModel(modelFamily.value));
const running = computed(() => baseState.value === "ready");
const busyStartStop = computed(
  () =>
    store.controlAction !== null ||
    Boolean(store.status?.restarting) ||
    baseState.value === "starting" ||
    baseState.value === "stopping"
);

const currentProfile = computed(() => {
  if (!basalt.value) return "";
  const profs = store.configMeta.profiles || DEFAULT_CONFIG_META.profiles;
  for (const [name, fields] of Object.entries(profs)) {
    const rec = basalt.value as unknown as Record<string, unknown>;
    if (Object.entries(fields).every(([k, v]) => Number(rec[k]) === Number(v) || String(rec[k]) === String(v))) {
      return name;
    }
  }
  return "";
});

const contextOptions = computed(() => {
  const base = [
    { value: 131072, label: "128K (131,072)" },
    { value: 262144, label: "262K (262,144)" },
    { value: 524288, label: "512K (524,288)" },
    { value: 1048576, label: "1M (1,048,576)" },
  ];
  const cur = Number(basalt.value?.max_context || 262144);
  if (!base.some((o) => o.value === cur)) {
    base.push({ value: cur, label: `${formatCtx(cur)} (${cur.toLocaleString()})` });
  }
  return base;
});

const uncensorHint = computed(() => {
  const scale = Number(basalt.value?.uncensor_scale ?? 1.0);
  const eff = Boolean(basalt.value?.uncensor) && scale > 0;
  return eff
    ? t("config.uncensorOnHint", { scale: scale.toFixed(2).replace(/\.00$/, ".0") })
    : t("config.uncensorOffHint");
});

const maxRunningHint = computed(() => {
  if (store.invalidFields.has("fMaxRunning")) return t("config.maxRunningHelp");
  const n = Number(basalt.value?.max_running ?? 0);
  if (n === 0) return t("config.maxRunningDefaultHint");
  if (n === 1) return t("config.maxRunningSingleHint");
  return t("config.maxRunningMultiHint", { n });
});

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

function applyProfile(name: string): void {
  if (!store.draftConfig) return;
  const p = (store.configMeta.profiles || DEFAULT_CONFIG_META.profiles)[name];
  if (!p) return;
  Object.assign(store.draftConfig.basalt, p);
}

async function onReloadConfig(): Promise<void> {
  const ok = await loadConfig({ showError: true, syncTopWait: true });
  if (ok) toast(t("store.reloadedServer"), "info", 2200);
}

function updateNum(
  id: string,
  raw: string,
  opts: { isInt?: boolean; min: number; max: number },
  setter: (n: number) => void
): void {
  const s = raw.trim();
  const n = s === "" ? NaN : Number(s);
  const valid = Number.isFinite(n) && (!opts.isInt || Number.isInteger(n)) && n >= opts.min && n <= opts.max;
  setFieldValidity(id, valid);
  if (valid) setter(n);
}

function updateOptNum(
  id: string,
  raw: string,
  opts: { isInt?: boolean; min: number; max: number },
  setter: (n: number | null) => void
): void {
  const s = raw.trim();
  if (s === "") {
    setFieldValidity(id, true);
    setter(null);
    return;
  }
  const n = Number(s);
  const valid = Number.isFinite(n) && (!opts.isInt || Number.isInteger(n)) && n >= opts.min && n <= opts.max;
  setFieldValidity(id, valid);
  if (valid) setter(n);
}

function onAnswerRoomInput(raw: string): void {
  if (!store.draftConfig) return;
  const v = raw.trim().toLowerCase();
  const valid = v === "auto" || (/^\d+$/.test(v) && Number(v) >= 0 && Number(v) <= 65536);
  setFieldValidity("fAnswerRoom", valid);
  if (valid) store.draftConfig.basalt.answer_room = v;
}

function onBasaltRefInput(raw: string): void {
  if (!store.draftConfig) return;
  const v = raw.trim();
  const valid = v === "" || /^[A-Za-z0-9._/@-]+$/.test(v);
  setFieldValidity("fBasaltRef", valid);
  if (valid) store.draftConfig.basalt.ref = v;
}

function onMcpQuotaInput(raw: string): void {
  if (!store.draftConfig) return;
  const v = raw.trim();
  const valid = v === "" || /^[A-Za-z0-9._:/-]+$/.test(v);
  setFieldValidity("fMcpQuotaProject", valid);
  if (valid) store.draftConfig.colab.mcp_quota_project = v;
}

function onModelAliasInput(raw: string): void {
  if (!store.draftConfig) return;
  const v = raw.trim();
  const valid = !v.includes("'");
  setFieldValidity("fModelAlias", valid);
  if (valid) store.draftConfig.basalt.model_alias = v;
}
</script>

<template>
  <section id="page-config" class="card view-enter">
    <div class="card-head">
      <div>
        <h2>{{ t("config.title") }}</h2>
        <p id="cfgPathHint">
          {{ store.configPath ? t("config.pathPrefix", { path: store.configPath }) : t("config.defaultSubtitle") }}
        </p>
      </div>
      <div class="row">
        <div class="seg" role="radiogroup" :aria-label="t('config.profileAria')">
          <label v-for="p in ['exact', 'solo', 'balanced']" :key="p" class="seg-item">
            <input
              type="radio"
              name="cfgProfile"
              :value="p"
              :checked="currentProfile === p"
              @change="applyProfile(p)"
            />
            <span>{{ p.charAt(0).toUpperCase() + p.slice(1) }}</span>
          </label>
        </div>
        <button
          id="btnReloadOverview"
          type="button"
          class="btn btn-ghost btn-sm"
          :title="t('config.reloadTitle')"
          @click="onReloadConfig"
        >
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M21 12a9 9 0 1 1-2.64-6.36" />
            <polyline points="21 3 21 9 15 9" />
          </svg>
          <span>{{ t("config.reloadBtn") }}</span>
        </button>
      </div>
    </div>

    <template v-if="basalt && colab && proxyCfg && sampling">
      <div class="form-section">
        <h3>{{ t("config.engineSection") }}</h3>
        <div class="form-grid">
          <div class="field">
            <label for="fModelFamily">{{ t("config.modelFamily") }}</label>
            <select
              id="fModelFamily"
              name="model"
              class="select"
              :value="modelFamily"
              @change="switchDraftModelFamily(($event.target as HTMLSelectElement).value)"
            >
              <SelectTrigger />
              <option value="deepseek41">{{ t("config.dsOpt") }}</option>
              <option value="mistral5-flash">{{ t("config.m5Opt") }}</option>
            </select>
          </div>
          <div class="field">
            <label for="fMaxContext">{{ t("config.maxContext") }}</label>
            <select
              id="fMaxContext"
              name="max_context"
              class="select"
              :value="String(basalt.max_context)"
              @change="basalt.max_context = parseInt(($event.target as HTMLSelectElement).value, 10)"
            >
              <SelectTrigger />
              <option v-for="o in contextOptions" :key="o.value" :value="String(o.value)">{{ o.label }}</option>
            </select>
          </div>
          <div class="field">
            <label for="fMaxRunning">{{ t("config.maxRunning") }}</label>
            <input
              id="fMaxRunning"
              class="input tabular"
              type="number"
              min="0"
              max="64"
              step="1"
              :value="basalt.max_running"
              aria-describedby="fMaxRunningHint"
              :aria-invalid="store.invalidFields.has('fMaxRunning') ? 'true' : undefined"
              @input="updateNum('fMaxRunning', ($event.target as HTMLInputElement).value, { isInt: true, min: 0, max: 64 }, (n) => { basalt!.max_running = n; })"
            />
            <span id="fMaxRunningHint" class="field-help">{{ maxRunningHint }}</span>
          </div>
          <div class="field">
            <label for="fKv">{{ t("config.kvPrecision") }}</label>
            <select
              id="fKv"
              name="kv"
              class="select"
              :value="basalt.kv"
              @change="basalt.kv = ($event.target as HTMLSelectElement).value"
            >
              <SelectTrigger />
              <option value="fp8">{{ t("config.kvFp8") }}</option>
              <option v-if="isM5" value="int8">{{ t("config.kvInt8") }}</option>
              <option v-else value="fp16">{{ t("config.kvFp16") }}</option>
            </select>
          </div>
          <div v-if="isM5" class="field">
            <label for="fKvResident">{{ t("config.kvResident") }}</label>
            <select
              id="fKvResident"
              name="kv_resident"
              class="select"
              :value="basalt.kv_resident || 'auto'"
              @change="basalt.kv_resident = ($event.target as HTMLSelectElement).value"
            >
              <SelectTrigger />
              <option value="auto">{{ t("config.kvResidentAuto") }}</option>
              <option value="host">{{ t("config.kvResidentHost") }}</option>
              <option value="0">{{ t("config.kvResidentVram") }}</option>
            </select>
          </div>
          <div class="field">
            <label for="fRoutingMode">{{ t("config.routingMode") }}</label>
            <select
              id="fRoutingMode"
              name="routing_mode"
              class="select"
              :value="basalt.routing_mode"
              @change="basalt.routing_mode = ($event.target as HTMLSelectElement).value"
            >
              <SelectTrigger />
              <option value="exact">{{ t("config.routingExact") }}</option>
              <option value="balanced">{{ t("config.routingBalanced") }}</option>
            </select>
          </div>
          <div class="field">
            <label for="fVision">{{ t("config.vision") }}</label>
            <select
              id="fVision"
              name="vision"
              class="select"
              :value="basalt.vision"
              @change="basalt.vision = ($event.target as HTMLSelectElement).value"
            >
              <SelectTrigger />
              <option value="dynamic">{{ t("config.visionDynamic") }}</option>
              <option value="off">{{ t("config.visionOff") }}</option>
            </select>
          </div>
          <div class="field">
            <label for="fSpec">{{ t("config.spec") }}</label>
            <input
              id="fSpec"
              class="input tabular"
              type="number"
              min="0"
              max="8"
              step="1"
              :value="basalt.spec"
              :aria-invalid="store.invalidFields.has('fSpec') ? 'true' : undefined"
              @input="updateNum('fSpec', ($event.target as HTMLInputElement).value, { isInt: true, min: 0, max: 8 }, (n) => { basalt!.spec = n; })"
            />
            <span id="fSpecHint" class="field-help">{{ t("config.specHelp") }}</span>
          </div>
          <div class="field">
            <label for="fUncensorScale">{{ t("config.uncensorScale") }}</label>
            <input
              id="fUncensorScale"
              class="input tabular"
              type="number"
              min="0"
              max="2"
              step="0.05"
              :value="basalt.uncensor_scale"
              :aria-invalid="store.invalidFields.has('fUncensorScale') ? 'true' : undefined"
              @input="updateNum('fUncensorScale', ($event.target as HTMLInputElement).value, { min: 0, max: 2 }, (n) => { basalt!.uncensor_scale = n; basalt!.uncensor = n > 0; })"
            />
            <span id="fUncensorHint" class="field-help">{{ uncensorHint }}</span>
          </div>
        </div>
      </div>

      <div class="form-section">
        <h3>{{ t("config.samplingSection") }}</h3>
        <div class="form-grid">
          <div class="field">
            <label for="fTemp">temperature</label>
            <input
              id="fTemp"
              class="input tabular"
              type="number"
              min="0"
              max="2"
              step="0.05"
              :placeholder="t('config.leaveEmptyDefault')"
              :value="sampling.temperature ?? ''"
              :aria-invalid="store.invalidFields.has('fTemp') ? 'true' : undefined"
              @input="updateOptNum('fTemp', ($event.target as HTMLInputElement).value, { min: 0, max: 2 }, (n) => { sampling!.temperature = n; })"
            />
          </div>
          <div class="field">
            <label for="fTopP">top_p</label>
            <input
              id="fTopP"
              class="input tabular"
              type="number"
              min="0"
              max="1"
              step="0.01"
              :placeholder="t('config.leaveEmptyDefault')"
              :value="sampling.top_p ?? ''"
              :aria-invalid="store.invalidFields.has('fTopP') ? 'true' : undefined"
              @input="updateOptNum('fTopP', ($event.target as HTMLInputElement).value, { min: 0, max: 1 }, (n) => { sampling!.top_p = n; })"
            />
          </div>
          <div class="field">
            <label for="fTopK">top_k</label>
            <input
              id="fTopK"
              class="input tabular"
              type="number"
              min="0"
              max="1000"
              step="1"
              :placeholder="t('config.leaveEmptyDefault')"
              :value="sampling.top_k ?? ''"
              :aria-invalid="store.invalidFields.has('fTopK') ? 'true' : undefined"
              @input="updateOptNum('fTopK', ($event.target as HTMLInputElement).value, { isInt: true, min: 0, max: 1000 }, (n) => { sampling!.top_k = n; })"
            />
          </div>
          <div class="field">
            <label for="fMinP">min_p</label>
            <input
              id="fMinP"
              class="input tabular"
              type="number"
              min="0"
              max="1"
              step="0.01"
              :placeholder="t('config.leaveEmptyDefault')"
              :value="sampling.min_p ?? ''"
              :aria-invalid="store.invalidFields.has('fMinP') ? 'true' : undefined"
              @input="updateOptNum('fMinP', ($event.target as HTMLInputElement).value, { min: 0, max: 1 }, (n) => { sampling!.min_p = n; })"
            />
          </div>
          <div class="field">
            <label for="fPresPen">presence_penalty</label>
            <input
              id="fPresPen"
              class="input tabular"
              type="number"
              min="-2"
              max="2"
              step="0.05"
              :placeholder="t('config.leaveEmptyDefault')"
              :value="sampling.presence_penalty ?? ''"
              :aria-invalid="store.invalidFields.has('fPresPen') ? 'true' : undefined"
              @input="updateOptNum('fPresPen', ($event.target as HTMLInputElement).value, { min: -2, max: 2 }, (n) => { sampling!.presence_penalty = n; })"
            />
          </div>
        </div>
      </div>

      <div class="form-section">
        <h3>{{ t("config.colabSection") }}</h3>
        <div class="form-grid">
          <div class="field">
            <label for="fAllocBackend">{{ t("config.allocBackend") }}</label>
            <select
              id="fAllocBackend"
              name="alloc_backend"
              class="select"
              :value="colab.alloc_backend"
              @change="colab.alloc_backend = ($event.target as HTMLSelectElement).value"
            >
              <SelectTrigger />
              <option value="auto">{{ t("config.allocAutoOpt") }}</option>
              <option value="mcp">{{ t("config.allocMcpOpt") }}</option>
              <option value="cli">{{ t("config.allocCliOpt") }}</option>
            </select>
          </div>
          <div class="field">
            <label for="fIdleMin">{{ t("config.idleMin") }}</label>
            <input
              id="fIdleMin"
              class="input tabular"
              type="number"
              min="0.01"
              max="120"
              step="1"
              :value="colab.idle_min"
              :aria-invalid="store.invalidFields.has('fIdleMin') ? 'true' : undefined"
              @input="updateNum('fIdleMin', ($event.target as HTMLInputElement).value, { min: 0.01, max: 120 }, (n) => { colab!.idle_min = n; })"
            />
          </div>
          <div class="field">
            <label for="fMaxHours">{{ t("config.maxHours") }}</label>
            <input
              id="fMaxHours"
              class="input tabular"
              type="number"
              min="0.001"
              max="24"
              step="0.5"
              :value="colab.max_hours"
              :aria-invalid="store.invalidFields.has('fMaxHours') ? 'true' : undefined"
              @input="updateNum('fMaxHours', ($event.target as HTMLInputElement).value, { min: 0.001, max: 24 }, (n) => { colab!.max_hours = n; })"
            />
          </div>
          <div class="field">
            <label for="fMinBal">{{ t("config.minBal") }}</label>
            <input
              id="fMinBal"
              class="input tabular"
              type="number"
              min="0"
              max="100000"
              step="1"
              :value="colab.min_balance"
              :aria-invalid="store.invalidFields.has('fMinBal') ? 'true' : undefined"
              @input="updateNum('fMinBal', ($event.target as HTMLInputElement).value, { min: 0, max: 100000 }, (n) => { colab!.min_balance = n; })"
            />
          </div>
          <div class="field">
            <label for="fWaitGpuMin">{{ t("config.waitGpuMin") }}</label>
            <input
              id="fWaitGpuMin"
              class="input tabular"
              type="number"
              min="0"
              max="1440"
              step="5"
              :value="colab.wait_gpu_min"
              :aria-invalid="store.invalidFields.has('fWaitGpuMin') ? 'true' : undefined"
              @input="updateNum('fWaitGpuMin', ($event.target as HTMLInputElement).value, { min: 0, max: 1440 }, (n) => { colab!.wait_gpu_min = n; })"
            />
            <span class="field-help">{{ t("config.waitGpuMinHelp") }}</span>
          </div>
          <div class="field" style="justify-content:center;">
            <label class="switch-label" style="margin-top:18px;">
              <input
                id="fWaitGpu"
                type="checkbox"
                role="switch"
                switch
                :checked="colab.wait_gpu"
                @change="colab.wait_gpu = ($event.target as HTMLInputElement).checked"
              />
              <span>{{ t("config.defaultWaitGpu") }}</span>
            </label>
            <span class="field-help">{{ t("config.defaultWaitGpuHelp") }}</span>
          </div>
        </div>
      </div>

      <details id="cfgAdvAcc" class="preline-acc">
        <summary>{{ t("config.advSummary") }}</summary>
        <div class="acc-body">
          <div class="form-grid">
            <div class="field">
              <label for="fDraftExperts">{{ t("config.draftExperts") }}</label>
              <select
                id="fDraftExperts"
                name="draft_experts"
                class="select"
                :disabled="isM5"
                :value="String(basalt.draft_experts)"
                @change="basalt.draft_experts = parseInt(($event.target as HTMLSelectElement).value, 10)"
              >
                <SelectTrigger />
                <option value="0">{{ t("config.draftOff") }}</option>
                <option value="32">{{ t("config.draftDefault") }}</option>
                <option value="64">64</option>
                <option value="96">96</option>
                <option value="128">128</option>
              </select>
            </div>
            <div class="field">
              <label for="fAnswerRoom">Answer Room</label>
              <input
                id="fAnswerRoom"
                class="input mono"
                type="text"
                :placeholder="t('config.answerRoomPlaceholder')"
                :value="basalt.answer_room"
                :aria-invalid="store.invalidFields.has('fAnswerRoom') ? 'true' : undefined"
                @input="onAnswerRoomInput(($event.target as HTMLInputElement).value)"
              />
            </div>
            <div class="field">
              <label for="fVramRes">{{ t("config.vramReserve") }}</label>
              <input
                id="fVramRes"
                class="input tabular"
                type="number"
                min="256"
                max="16384"
                step="50"
                :value="basalt.vram_reserve_mib"
                :aria-invalid="store.invalidFields.has('fVramRes') ? 'true' : undefined"
                @input="updateNum('fVramRes', ($event.target as HTMLInputElement).value, { isInt: true, min: 256, max: 16384 }, (n) => { basalt!.vram_reserve_mib = n; })"
              />
              <span class="field-help">{{ t("config.vramReserveHelp") }}</span>
            </div>
            <div class="field">
              <label for="fEngramCache">{{ t("config.engramCache") }}</label>
              <input
                id="fEngramCache"
                class="input tabular"
                type="number"
                min="0"
                max="4096"
                step="256"
                :disabled="isM5"
                :value="basalt.engram_cache_mib"
                :aria-invalid="store.invalidFields.has('fEngramCache') ? 'true' : undefined"
                @input="updateNum('fEngramCache', ($event.target as HTMLInputElement).value, { isInt: true, min: 0, max: 4096 }, (n) => { basalt!.engram_cache_mib = n; })"
              />
              <span class="field-help">{{ t("config.engramCacheHelp") }}</span>
            </div>
            <div class="field">
              <label for="fConvCache">{{ t("config.convCache") }}</label>
              <input
                id="fConvCache"
                class="input tabular"
                type="number"
                min="0"
                max="131072"
                step="1024"
                :value="basalt.conv_cache_mib"
                :aria-invalid="store.invalidFields.has('fConvCache') ? 'true' : undefined"
                @input="updateNum('fConvCache', ($event.target as HTMLInputElement).value, { isInt: true, min: 0, max: 131072 }, (n) => { basalt!.conv_cache_mib = n; })"
              />
            </div>
            <div class="field">
              <label for="fModelAlias">{{ t("config.modelAlias") }}</label>
              <input
                id="fModelAlias"
                class="input mono"
                type="text"
                :placeholder="t('config.modelAliasPlaceholder')"
                :value="basalt.model_alias"
                :aria-invalid="store.invalidFields.has('fModelAlias') ? 'true' : undefined"
                @input="onModelAliasInput(($event.target as HTMLInputElement).value)"
              />
            </div>
            <div class="field">
              <label for="fBasaltRef">{{ t("config.basaltRef") }}</label>
              <input
                id="fBasaltRef"
                class="input mono"
                type="text"
                :placeholder="t('config.basaltRefPlaceholder')"
                :value="basalt.ref"
                :aria-invalid="store.invalidFields.has('fBasaltRef') ? 'true' : undefined"
                @input="onBasaltRefInput(($event.target as HTMLInputElement).value)"
              />
            </div>
            <div class="field">
              <label for="fMcpQuotaProject">{{ t("config.mcpQuota") }}</label>
              <input
                id="fMcpQuotaProject"
                class="input mono"
                type="text"
                :placeholder="t('config.mcpQuotaPlaceholder')"
                :value="colab.mcp_quota_project"
                :aria-invalid="store.invalidFields.has('fMcpQuotaProject') ? 'true' : undefined"
                @input="onMcpQuotaInput(($event.target as HTMLInputElement).value)"
              />
              <span class="field-help">{{ t("config.mcpQuotaHelp") }}</span>
            </div>
            <div class="field">
              <label for="fOrphanBoot">{{ t("config.orphanBoot") }}</label>
              <input
                id="fOrphanBoot"
                class="input tabular"
                type="number"
                min="0.5"
                max="600"
                step="0.5"
                :value="colab.orphan_boot_s"
                :aria-invalid="store.invalidFields.has('fOrphanBoot') ? 'true' : undefined"
                @input="updateNum('fOrphanBoot', ($event.target as HTMLInputElement).value, { min: 0.5, max: 600 }, (n) => { colab!.orphan_boot_s = n; })"
              />
              <span class="field-help">{{ t("config.orphanBootHelp") }}</span>
            </div>
            <div class="field" style="justify-content:center;">
              <label class="switch-label" style="margin-top:18px;">
                <input
                  id="fStrictModel"
                  type="checkbox"
                  role="switch"
                  switch
                  :checked="proxyCfg.strict_model"
                  @change="proxyCfg.strict_model = ($event.target as HTMLInputElement).checked"
                />
                <span>{{ t("config.strictModel") }}</span>
              </label>
            </div>
          </div>
        </div>
      </details>
    </template>

    <div class="card-foot">
      <span
        id="cfgDirtyStatus"
        :class="dirtySummary.hasChanges || dirtySummary.hasInvalid ? 'dirty-note' : 'clean-note'"
      >{{ dirtyText }}</span>
      <div class="row">
        <button
          v-if="dirtySummary.hasChanges || dirtySummary.hasInvalid"
          id="btnCfgDiscard"
          type="button"
          class="btn btn-ghost btn-sm"
          @click="discardDraft"
        >{{ t("overview.discard") }}</button>
        <button
          id="btnCfgSave"
          type="button"
          class="btn btn-primary btn-sm"
          :disabled="!dirtySummary.hasChanges || dirtySummary.hasInvalid || store.savingConfig"
          @click="saveDraftConfig('save')"
        >{{ t("overview.saveConfig") }}</button>
        <button
          v-if="dirtySummary.hasChanges"
          id="btnCfgSaveRestart"
          type="button"
          :class="running ? 'btn btn-warn btn-sm' : 'btn btn-soft-primary btn-sm'"
          :disabled="dirtySummary.hasInvalid || !store.draftConfig || store.savingConfig || busyStartStop"
          @click="saveDraftConfig('apply')"
        >{{ running ? t("overview.saveAndRestart") : t("overview.saveAndStart") }}</button>
      </div>
    </div>

    <details id="rawTomlAcc" class="preline-acc" :open="!basalt || undefined">
      <summary>{{ t("config.rawTomlSummary") }}</summary>
      <div class="acc-body">
        <textarea
          id="rawTomlText"
          v-model="store.rawTomlText"
          class="textarea"
          spellcheck="false"
          :aria-label="t('config.rawTomlAria')"
        ></textarea>
        <div class="between" style="margin-top:10px;">
          <span class="ctrl-hint">{{ t("config.rawTomlHint") }}</span>
          <div class="row">
            <button
              id="btnSaveRawToml"
              type="button"
              class="btn btn-sm"
              :disabled="store.savingConfig"
              @click="saveRawToml"
            >{{ t("config.saveRawToml") }}</button>
          </div>
        </div>
      </div>
    </details>
  </section>
</template>
