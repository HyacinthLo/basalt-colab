<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, reactive, ref, watch } from "vue";
import {
  apiFetch,
  installProxyCore,
  loadProxyNodes,
  readJsonSafe,
  selectProxyNode,
  store,
  testProxyNode,
} from "../composables/useConsoleStore";
import { t } from "../i18n";
import type { ProxyNodeItem, ProxyNodesResponse, ProxyNodeTab, ProxyNodeTestResult } from "../types/console";
import { attachBackdropFallback, closeTopLayer } from "../utils/dom";

const SUPPORTED_VLESS_TRANSPORTS = new Set([
  "tcp",
  "raw",
  "ws",
  "grpc",
  "httpupgrade",
  "xhttp",
  "splithttp",
  "http",
  "h2",
]);
const SUPPORTED_VLESS_SECURITY = new Set(["", "none", "tls", "reality"]);

const dlgRef = ref<HTMLDialogElement | null>(null);
const formRef = ref<HTMLFormElement | null>(null);
const uriInputRef = ref<HTMLTextAreaElement | null>(null);

const msgText = ref("");
const msgKind = ref<"" | "ok" | "err" | "warn">("");
const armedDeleteId = ref<string | null>(null);
let armedTimer: ReturnType<typeof setTimeout> | null = null;
let installPollTimer: ReturnType<typeof setInterval> | null = null;
let detachBackdrop: (() => void) | null = null;

const addForm = reactive({
  uri: "",
  name: "",
  activate: true,
});

const nodesData = computed(() => store.proxyNodes);
const nodesList = computed<ProxyNodeItem[]>(() => nodesData.value?.nodes || []);
const activeId = computed(() => nodesData.value?.active_id || "");
const coreInfo = computed(() => nodesData.value?.core || null);
const directTest = computed<ProxyNodeTestResult | null>(() => nodesData.value?.direct_last_test || null);

interface UriPreview {
  valid: boolean;
  error?: string;
  kind?: string;
  hostPort?: string;
  summary?: string;
  suggestedName?: string;
  isVless?: boolean;
  needsXrayOnly?: boolean;
}

const uriPreview = computed<UriPreview | null>(() => {
  const raw = addForm.uri.trim();
  if (!raw) return null;
  if (/[\x00-\x1f\x7f]/.test(raw)) {
    return { valid: false, error: t("nodes.errCtrlChars") };
  }
  const hashIdx = raw.indexOf("#");
  const head = hashIdx >= 0 ? raw.slice(0, hashIdx) : raw;
  const remarkRaw = hashIdx >= 0 ? raw.slice(hashIdx + 1).trim() : "";
  if (/\s/.test(head)) {
    return { valid: false, error: t("nodes.errSpaces") };
  }
  let remark = "";
  try {
    remark = remarkRaw ? decodeURIComponent(remarkRaw).trim() : "";
  } catch {
    remark = remarkRaw;
  }

  let u: URL;
  try {
    u = new URL(head);
  } catch {
    return { valid: false, error: t("nodes.errInvalidFormat") };
  }
  const scheme = u.protocol.replace(":", "").toLowerCase();
  if (scheme === "http" || scheme === "https") {
    if (!u.hostname) return { valid: false, error: t("nodes.errHttpHost") };
    const port = u.port || (scheme === "https" ? "443" : "80");
    const hp = `${u.hostname}:${port}`;
    return {
      valid: true,
      kind: scheme,
      hostPort: hp,
      summary: scheme === "https" ? t("nodes.protoHttpsNoCore") : t("nodes.protoHttpNoCore"),
      suggestedName: remark || `${scheme.toUpperCase()} ${hp}`,
      isVless: false,
    };
  }
  if (scheme === "vless") {
    if (!u.username) return { valid: false, error: t("nodes.errVlessUuid") };
    if (!u.hostname) return { valid: false, error: t("nodes.errVlessHost") };
    const portNum = Number(u.port);
    if (!u.port || !Number.isInteger(portNum) || portNum < 1 || portNum > 65535) {
      return { valid: false, error: t("nodes.errVlessPort") };
    }
    const params = u.searchParams;
    const tr = (params.get("type") || "tcp").toLowerCase();
    const sec = (params.get("security") || "none").toLowerCase();
    if (!SUPPORTED_VLESS_TRANSPORTS.has(tr)) {
      return { valid: false, error: t("nodes.errUnsupportedTransport", { tr }) };
    }
    if (!SUPPORTED_VLESS_SECURITY.has(sec)) {
      return { valid: false, error: t("nodes.errUnsupportedSecurity", { sec }) };
    }
    if (sec === "reality") {
      if (!params.get("pbk")) return { valid: false, error: t("nodes.errRealityPbk") };
      if (!params.get("sni") && !params.get("peer")) return { valid: false, error: t("nodes.errRealitySni") };
    }
    const hp = `${u.hostname}:${u.port}`;
    return {
      valid: true,
      kind: "vless",
      hostPort: hp,
      summary: `VLESS · ${sec.toUpperCase()} · ${tr.toUpperCase()}`,
      suggestedName: remark || `VLESS ${hp}`,
      isVless: true,
      needsXrayOnly: tr === "xhttp" || tr === "splithttp",
    };
  }
  return { valid: false, error: t("nodes.errUnsupportedProto", { scheme }) };
});

function setMsg(text: string, kind: "" | "ok" | "err" | "warn" = ""): void {
  msgText.value = text;
  msgKind.value = kind;
}

function linkFieldError(el: HTMLElement | null, shown: boolean): void {
  const errId = el?.dataset?.error;
  if (!errId || !el) return;
  const ids = (el.getAttribute("aria-describedby") || "")
    .split(/\s+/)
    .filter((id) => id && id !== errId);
  if (shown) ids.push(errId);
  if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
  else el.removeAttribute("aria-describedby");
}

function syncUriValidity(forceCheck = false): boolean {
  const el = uriInputRef.value;
  if (!el) return true;
  const raw = addForm.uri.trim();
  if (!raw) {
    el.setCustomValidity(t("nodes.errPasteUri"));
  } else if (uriPreview.value && !uriPreview.value.valid) {
    el.setCustomValidity(uriPreview.value.error || t("nodes.errInvalidFormat"));
  } else {
    el.setCustomValidity("");
  }
  const invalid = forceCheck ? !el.validity.valid : el.matches(":user-invalid");
  el.setAttribute("aria-invalid", invalid ? "true" : "false");
  linkFieldError(el, invalid);
  return !invalid;
}

function resetAddForm(): void {
  addForm.uri = "";
  addForm.name = "";
  addForm.activate = true;
  const el = uriInputRef.value;
  if (el) {
    el.setCustomValidity("");
    el.setAttribute("aria-invalid", "false");
    linkFieldError(el, false);
  }
}

function setTab(tab: ProxyNodeTab): void {
  store.nodeTab = tab;
  setMsg("");
  if (tab === "add") {
    void nextTick(() => uriInputRef.value?.focus());
  }
}

function formatTestBadge(res: ProxyNodeTestResult | null | undefined): { text: string; cls: string } | null {
  if (!res) return null;
  if (!res.ok) {
    return {
      text: t("nodes.testFailBadge", { err: res.error ? `: ${res.error.slice(0, 60)}` : "" }),
      cls: "err",
    };
  }
  const parts: string[] = [];
  const loc = [res.country, res.city || res.region].filter(Boolean).join(" ");
  if (loc) parts.push(loc);
  else if (res.ip) parts.push(res.ip);
  if (typeof res.latency_ms === "number") parts.push(`${res.latency_ms}ms`);
  parts.push(res.colab_ok ? t("nodes.testColabOk") : t("nodes.testColabTimeout"));
  return { text: parts.join(" · "), cls: res.colab_ok ? "ok" : "warn" };
}

function onUriInput(): void {
  const el = uriInputRef.value;
  if (!el) return;
  el.setCustomValidity("");
  if (el.getAttribute("aria-invalid") === "true") {
    syncUriValidity(true);
  }
}

function onUriBlur(): void {
  if (addForm.uri.trim()) syncUriValidity(true);
}

async function onInstallCore(): Promise<void> {
  if (store.nodeBusy || coreInfo.value?.installing || coreInfo.value?.available) return;
  setMsg(t("nodes.installCoreStarted"), "warn");
  const res = await installProxyCore();
  if (!res) {
    const errMsg = store.nodeLastError || "request failed";
    setMsg(t("nodes.installCoreFail", { msg: errMsg }), "err");
    return;
  }
  if (res.already_installed) {
    setMsg(t("nodes.installCoreAlready"), "ok");
  } else {
    setMsg(t("nodes.installCoreStarted"), "warn");
    syncInstallPoll();
  }
}

async function onAddSubmit(): Promise<void> {
  if (store.nodeBusy) return;
  if (!syncUriValidity(true)) {
    setMsg(uriPreview.value?.error || t("nodes.uriErrDefault"), "err");
    uriInputRef.value?.focus();
    return;
  }
  store.nodeBusy = true;
  setMsg(t("nodes.savingAndVerifying"), "warn");
  try {
    const r = await apiFetch("/_control/nodes", {
      method: "POST",
      body: JSON.stringify({
        action: "add",
        uri: addForm.uri.trim(),
        name: addForm.name.trim(),
        activate: addForm.activate,
      }),
    });
    const parsed = await readJsonSafe<ProxyNodesResponse & { error?: { message?: string } }>(r);
    if (!parsed.ok || !parsed.data) {
      const errMsg = parsed.data?.error?.message || `HTTP ${parsed.status}`;
      setMsg(t("nodes.addFail", { msg: errMsg }), "err");
      return;
    }
    const didActivate = addForm.activate;
    store.proxyNodes = parsed.data;
    resetAddForm();
    store.nodeTab = "list";
    if (parsed.data.warning) {
      setMsg(t("nodes.addedWarning", { warn: parsed.data.warning }), "warn");
    } else {
      const activeName = parsed.data.active?.name || "node";
      const suffix = didActivate ? t("nodes.addedAndActivated", { name: activeName }) : "";
      setMsg(t("nodes.addedOk", { suffix }), "ok");
    }
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (msg !== "unauthorized") {
      setMsg(t("nodes.addFail", { msg }), "err");
    }
  } finally {
    store.nodeBusy = false;
  }
}

async function onSelect(id: string): Promise<void> {
  setMsg("");
  const ok = await selectProxyNode(id);
  if (ok) {
    const label = store.proxyNodes?.active?.id ? store.proxyNodes.active.name : t("common.directDefault");
    setMsg(t("nodes.switchedMsg", { label }), "ok");
  } else if (store.nodeLastError && store.nodeLastError !== "unauthorized") {
    setMsg(t("store.selectNodeFail", { msg: store.nodeLastError }), "err");
  }
}

async function onTest(id: string): Promise<void> {
  setMsg(t("nodes.testingMsg"), "warn");
  const res = await testProxyNode(id);
  if (res?.test) {
    const badge = formatTestBadge(res.test);
    if (badge) {
      setMsg(
        t("nodes.testResultMsg", { text: badge.text }),
        badge.cls === "ok" ? "ok" : badge.cls === "warn" ? "warn" : "err"
      );
    }
  } else if (store.nodeLastError && store.nodeLastError !== "unauthorized") {
    setMsg(t("store.testNodeFail", { msg: store.nodeLastError }), "err");
  }
}

async function onDeleteClick(node: ProxyNodeItem): Promise<void> {
  if (store.nodeBusy) return;
  if (armedDeleteId.value !== node.id) {
    armedDeleteId.value = node.id;
    if (armedTimer) clearTimeout(armedTimer);
    armedTimer = setTimeout(() => {
      if (armedDeleteId.value === node.id) armedDeleteId.value = null;
    }, 4000);
    return;
  }
  armedDeleteId.value = null;
  if (armedTimer) {
    clearTimeout(armedTimer);
    armedTimer = null;
  }
  store.nodeBusy = true;
  try {
    const r = await apiFetch("/_control/nodes", {
      method: "POST",
      body: JSON.stringify({ action: "delete", id: node.id }),
    });
    const parsed = await readJsonSafe<ProxyNodesResponse & { error?: { message?: string } }>(r);
    if (!parsed.ok || !parsed.data) {
      const errMsg = parsed.data?.error?.message || `HTTP ${parsed.status}`;
      setMsg(t("nodes.deleteFail", { msg: errMsg }), "err");
      return;
    }
    store.proxyNodes = parsed.data;
    setMsg(t("nodes.deletedMsg", { name: node.name }), "ok");
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (msg !== "unauthorized") {
      setMsg(t("nodes.deleteFail", { msg }), "err");
    }
  } finally {
    store.nodeBusy = false;
  }
}

function stopInstallPoll(): void {
  if (installPollTimer) {
    clearInterval(installPollTimer);
    installPollTimer = null;
  }
}

function syncInstallPoll(): void {
  if (store.nodeDialogOpen && coreInfo.value?.installing && !coreInfo.value?.available) {
    if (!installPollTimer) {
      installPollTimer = setInterval(() => {
        if (!store.nodeDialogOpen || !coreInfo.value?.installing || coreInfo.value?.available) {
          stopInstallPoll();
          return;
        }
        void loadProxyNodes({ showError: false });
      }, 1500);
    }
  } else {
    stopInstallPoll();
  }
}

function closeDialog(): void {
  stopInstallPoll();
  store.nodeDialogOpen = false;
  if (dlgRef.value) closeTopLayer(dlgRef.value);
}

function onNativeClose(): void {
  stopInstallPoll();
  store.nodeDialogOpen = false;
  armedDeleteId.value = null;
  if (armedTimer) {
    clearTimeout(armedTimer);
    armedTimer = null;
  }
}

watch(
  () => store.nodeDialogOpen,
  async (open) => {
    const dlg = dlgRef.value;
    if (!dlg) return;
    if (open) {
      setMsg("");
      armedDeleteId.value = null;
      if (!dlg.open) {
        if (typeof dlg.showModal === "function") dlg.showModal();
        else dlg.setAttribute("open", "");
      }
      await loadProxyNodes({ showError: false });
      syncInstallPoll();
      if (store.nodeTab === "add") {
        await nextTick();
        uriInputRef.value?.focus();
      }
    } else {
      stopInstallPoll();
      if (dlg.open) closeTopLayer(dlg);
    }
  }
);

watch(
  () => [coreInfo.value?.installing, coreInfo.value?.available],
  () => syncInstallPoll()
);

onMounted(() => {
  if (dlgRef.value) {
    detachBackdrop = attachBackdropFallback(dlgRef.value, () => closeDialog());
  }
});

onUnmounted(() => {
  stopInstallPoll();
  detachBackdrop?.();
  if (armedTimer) clearTimeout(armedTimer);
});
</script>

<template>
  <dialog
    id="nodeDlg"
    ref="dlgRef"
    class="dlg preset-dlg node-dlg"
    closedby="any"
    aria-labelledby="nodeDlgTitle"
    @close="onNativeClose"
  >
    <div class="preset-dlg-head">
      <div class="preset-dlg-title-wrap">
        <h1 id="nodeDlgTitle" class="dlg-title">{{ t("nodes.title") }}</h1>
        <p class="preset-dlg-sub">{{ t("nodes.subtitle") }}</p>
      </div>
      <button
        id="btnNodeClose"
        type="button"
        class="btn btn-ghost btn-icon"
        :aria-label="t('nodes.closeAria')"
        @click="closeDialog"
      >
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" aria-hidden="true">
          <line x1="18" y1="6" x2="6" y2="18" />
          <line x1="6" y1="6" x2="18" y2="18" />
        </svg>
      </button>
    </div>

    <div class="preset-dlg-tabs" role="tablist" :aria-label="t('nodes.tabsAria')">
      <button
        id="nodeTabList"
        type="button"
        class="tab-btn"
        role="tab"
        :aria-selected="store.nodeTab === 'list'"
        :tabindex="store.nodeTab === 'list' ? 0 : -1"
        aria-controls="nodePanelList"
        @click="setTab('list')"
      >{{ t("nodes.tabList", { n: nodesList.length + 1 }) }}</button>
      <button
        id="nodeTabAdd"
        type="button"
        class="tab-btn"
        role="tab"
        :aria-selected="store.nodeTab === 'add'"
        :tabindex="store.nodeTab === 'add' ? 0 : -1"
        aria-controls="nodePanelAdd"
        @click="setTab('add')"
      >{{ t("nodes.tabAdd") }}</button>
    </div>

    <div class="preset-dlg-body">
      <div
        v-if="msgText"
        id="nodeDlgMsg"
        class="preset-status"
        :class="msgKind"
        role="status"
        aria-live="polite"
      >{{ msgText }}</div>

      <div class="preset-dir-hint">
        <span v-if="coreInfo?.available">
          {{ t("nodes.coreReady") }} <code class="mono">{{ coreInfo.version || coreInfo.kind }}</code>
        </span>
        <span v-else-if="coreInfo?.installing">
          {{ t("nodes.coreInstalling") }}
        </span>
        <span v-else>
          {{ t("nodes.coreMissing", { err: coreInfo?.install_error ? t("nodes.coreMissingErr", { err: coreInfo.install_error }) : "" }) }}
        </span>
        <div class="row" style="gap:6px;flex-shrink:0;">
          <button
            v-if="!coreInfo?.available"
            id="btnNodeInstallCore"
            type="button"
            class="btn btn-soft-primary btn-sm"
            :disabled="store.nodeBusy || Boolean(coreInfo?.installing)"
            @click="onInstallCore"
          >{{ coreInfo?.installing ? t("nodes.installingCoreBtn") : t("nodes.installCoreBtn") }}</button>
          <button
            id="btnNodeRefresh"
            type="button"
            class="btn btn-ghost btn-sm"
            :disabled="store.nodeBusy || store.testingNodeId !== null"
            @click="loadProxyNodes({ showError: true })"
          >{{ t("nodes.refreshStatus") }}</button>
        </div>
      </div>

      <!-- Tab 1: Node List -->
      <div id="nodePanelList" role="tabpanel" aria-labelledby="nodeTabList" :hidden="store.nodeTab !== 'list'">
        <div id="nodeListWrap" class="preset-list" style="margin-top:12px;">
          <!-- Built-in Direct Row -->
          <div class="preset-row" :class="{ 'node-row-active': !activeId }" data-node-id="direct">
            <div class="preset-row-main">
              <div class="preset-row-title">
                <strong>{{ t("common.directDefault") }}</strong>
                <span class="node-pill">{{ t("nodes.directBadge") }}</span>
                <span v-if="!activeId" class="node-pill primary">{{ t("nodes.activeBadge") }}</span>
              </div>
              <div class="preset-row-meta">{{ t("nodes.directDesc") }}</div>
              <div v-if="formatTestBadge(directTest)" style="margin-top:4px;">
                <span class="node-pill tabular" :class="formatTestBadge(directTest)!.cls">
                  {{ formatTestBadge(directTest)!.text }}
                </span>
              </div>
            </div>
            <div class="preset-row-actions">
              <button
                id="btnTestDirect"
                type="button"
                class="btn btn-ghost btn-sm"
                :disabled="store.testingNodeId !== null || store.nodeBusy"
                @click="onTest('')"
              >{{ store.testingNodeId === '' ? t("overview.testing") : t("overview.test") }}</button>
              <button
                v-if="activeId"
                id="btnSelectDirect"
                type="button"
                class="btn btn-soft-primary btn-sm"
                :disabled="store.nodeBusy"
                @click="onSelect('')"
              >{{ t("common.use") }}</button>
            </div>
          </div>

          <!-- Saved User Nodes -->
          <div
            v-for="node in nodesList"
            :key="node.id"
            class="preset-row"
            :class="{ 'node-row-active': activeId === node.id }"
            :data-node-id="node.id"
          >
            <div class="preset-row-main">
              <div class="preset-row-title">
                <strong>{{ node.name }}</strong>
                <span class="node-pill">{{ node.protocol_summary }}</span>
                <span v-if="activeId === node.id" class="node-pill primary">{{ t("nodes.activeBadge") }}</span>
              </div>
              <div class="preset-row-meta mono">{{ node.masked_uri }}</div>
              <div v-if="formatTestBadge(node.last_test)" style="margin-top:4px;">
                <span class="node-pill tabular" :class="formatTestBadge(node.last_test)!.cls">
                  {{ formatTestBadge(node.last_test)!.text }}
                </span>
              </div>
            </div>
            <div class="preset-row-actions">
              <button
                type="button"
                class="btn btn-ghost btn-sm"
                :disabled="store.testingNodeId !== null || store.nodeBusy"
                @click="onTest(node.id)"
              >{{ store.testingNodeId === node.id ? t("overview.testing") : t("overview.test") }}</button>
              <button
                v-if="activeId !== node.id"
                type="button"
                class="btn btn-soft-primary btn-sm"
                :disabled="store.nodeBusy"
                @click="onSelect(node.id)"
              >{{ t("common.use") }}</button>
              <button
                type="button"
                :class="armedDeleteId === node.id ? 'btn btn-danger btn-sm' : 'btn btn-ghost btn-sm'"
                :disabled="store.nodeBusy"
                @click="onDeleteClick(node)"
              >{{ armedDeleteId === node.id ? t("common.confirmDelete") : t("common.delete") }}</button>
            </div>
          </div>

          <div v-if="!nodesList.length" class="preset-row" style="justify-content:center;text-align:center;">
            <div class="preset-row-main" style="align-items:center;gap:8px;">
              <span class="preset-row-meta">{{ t("nodes.emptyHint") }}</span>
              <button
                id="btnEmptyAddNode"
                type="button"
                class="btn btn-primary btn-sm"
                @click="setTab('add')"
              >{{ t("nodes.addFirstBtn") }}</button>
            </div>
          </div>
        </div>
      </div>

      <!-- Tab 2: Add Node Form -->
      <div id="nodePanelAdd" role="tabpanel" aria-labelledby="nodeTabAdd" :hidden="store.nodeTab !== 'add'">
        <form id="nodeAddForm" ref="formRef" class="preset-form-grid" novalidate @submit.prevent="onAddSubmit">
          <div class="field span-2">
            <label for="nfUri">{{ t("nodes.uriLabel") }} <span style="color:var(--danger);">*</span></label>
            <span id="nfUriHint" class="field-hint">
              {{ t("nodes.uriHintPrefix") }}<code>vless://UUID@host:port?security=reality&amp;...#remark</code>{{ t("nodes.uriHintMid") }}<code>http://host:port</code>{{ t("nodes.uriHintSuffix") }}
            </span>
            <textarea
              id="nfUri"
              ref="uriInputRef"
              v-model="addForm.uri"
              name="uri"
              class="textarea mono"
              style="min-height:110px;resize:vertical;"
              required
              autocorrect="off"
              autocapitalize="none"
              spellcheck="false"
              placeholder="vless://xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx@us.example.com:443?encryption=none&security=reality&sni=www.microsoft.com&fp=chrome&pbk=...&sid=...&type=tcp&flow=xtls-rprx-vision#US-Exit"
              aria-describedby="nfUriHint"
              data-error="nfUriErr"
              @input="onUriInput"
              @blur="onUriBlur"
            ></textarea>
            <span id="nfUriErr" class="preset-field-err">
              {{ uriPreview?.error || t("nodes.uriErrDefault") }}
            </span>
          </div>

          <div v-if="uriPreview" class="span-2">
            <div class="node-preview-box" :class="{ err: !uriPreview.valid }">
              <template v-if="uriPreview.valid">
                <div class="row" style="gap:8px;">
                  <strong>{{ t("nodes.previewTitle", { summary: uriPreview.summary || "" }) }}</strong>
                  <span class="mono" style="color:var(--muted);">{{ uriPreview.hostPort }}</span>
                </div>
                <span style="color:var(--muted);">
                  {{ t("nodes.previewDefaultName", { name: uriPreview.suggestedName || "" }) }}
                  <template v-if="uriPreview.isVless && coreInfo?.installing && !coreInfo?.available">
                    {{ t("nodes.previewCoreInstalling") }}
                  </template>
                  <template v-else-if="uriPreview.isVless && !coreInfo?.available">
                    {{ t("nodes.previewCoreMissing") }}
                  </template>
                  <template v-else-if="uriPreview.needsXrayOnly && coreInfo?.kind === 'sing-box'">
                    {{ t("nodes.previewXhttpSingbox") }}
                  </template>
                </span>
              </template>
              <template v-else>
                <span>{{ uriPreview.error }}</span>
              </template>
            </div>
          </div>

          <div class="field span-2">
            <label for="nfName">{{ t("nodes.nameLabel") }}</label>
            <input
              id="nfName"
              v-model="addForm.name"
              name="name"
              class="input input-sm"
              type="text"
              maxlength="64"
              :placeholder="uriPreview?.suggestedName || t('nodes.namePlaceholder')"
            />
          </div>

          <div class="preset-form-actions span-2">
            <label class="switch-label">
              <input id="nfActivate" v-model="addForm.activate" type="checkbox" role="switch" switch />
              <span>{{ t("nodes.activateAfter") }}</span>
            </label>
            <div class="row">
              <button
                type="button"
                class="btn btn-ghost btn-sm"
                @click="resetAddForm()"
              >{{ t("common.clear") }}</button>
              <button
                id="btnNodeSubmit"
                type="submit"
                class="btn btn-primary btn-sm"
                :disabled="store.nodeBusy"
              >{{ store.nodeBusy ? t("nodes.savingBtn") : t("nodes.addBtn") }}</button>
            </div>
          </div>
        </form>
      </div>
    </div>
  </dialog>
</template>
