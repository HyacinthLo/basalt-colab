import { computed, reactive, ref, watch } from "vue";
import { t } from "../i18n";
import type {
  ClientsResponse,
  ConfigMeta,
  ConfirmRequest,
  ConsoleConfig,
  ErrorRecoveryAction,
  LogLevel,
  NavPage,
  PackMeta,
  ProxyNodeSummary,
  ProxyNodesResponse,
  ProxyNodeTab,
  ServerStatus,
  ToastItem,
  ToastKind,
  UsageResponse,
} from "../types/console";
import {
  announceSR,
  copyTextToClipboard,
  deepClone,
  isValidHttpUrl,
  safeStorageGet,
  safeStorageRemove,
  safeStorageSet,
} from "../utils/dom";
import {
  CLIENT_API_TYPES,
  computeConfigDiff,
  DEFAULT_CONFIG_META,
  DEFAULT_G4_RATE,
  FALLBACK_PACKS,
  findScenarioMeta,
  formatAllocBackend,
  formatError,
  formatModelFamily,
  isMistralModel,
  isPreAlloc,
  maskApiKey,
  mmss,
} from "../utils/format";

const STORAGE_KEY = "basalt_colab_api_key";

// Capture #key=... from URL hash once at boot
(function captureHashKey() {
  const hash = location.hash || "";
  const m = hash.match(/(?:^#|&)key=([^&]+)/);
  if (m) {
    try {
      const decoded = decodeURIComponent(m[1]);
      if (decoded) safeStorageSet(localStorage, STORAGE_KEY, decoded);
    } catch {
      // Ignore malformed URI component
    }
    try {
      history.replaceState(null, "", location.pathname + location.search);
    } catch {
      // Ignore history restrictions
    }
  }
})();

const isRemoteOrigin = location.hostname !== "127.0.0.1" && location.hostname !== "localhost";

export const store = reactive({
  apiKey: safeStorageGet(localStorage, STORAGE_KEY) || "",
  authenticated: false,
  authError: "",
  page: "overview" as NavPage,
  status: null as ServerStatus | null,
  lastBaseState: null as string | null,
  lastEndpointSig: null as string | null,
  configMeta: deepClone(DEFAULT_CONFIG_META) as ConfigMeta,
  savedConfig: null as ConsoleConfig | null,
  draftConfig: null as ConsoleConfig | null,
  rawToml: "",
  rawTomlText: "",
  configPath: "",
  clientsData: null as ClientsResponse | null,
  activeClientId: "dsh",
  envShell: "sh" as "sh" | "ps",
  keyRevealed: false,
  isRemoteOrigin,
  usePublicOrigin: isRemoteOrigin,
  usageData: null as UsageResponse | null,
  logsLocal: "",
  logsVm: "",
  includeVmLogs: false,
  logQuery: "",
  logLevel: "all" as LogLevel,
  savingConfig: false,
  controlAction: null as "start" | "restart" | "stop" | null,
  topWaitGpu: false,
  waitGpuTouched: false,
  dismissedErrorKey: null as string | null,
  invalidFields: new Set<string>(),
  proxyNodesSupported: false,
  proxyNodes: null as ProxyNodesResponse | null,
  nodeDialogOpen: false,
  nodeTab: "list" as ProxyNodeTab,
  nodeBusy: false,
  nodeLastError: "",
  testingNodeId: null as string | null,
  configRev: 0,
  remoteConfigStale: false,
  sseDisconnected: false,
  lastSeenNodesRev: 0,
  toasts: [] as ToastItem[],
});

export const activeConfirm = ref<ConfirmRequest | null>(null);
export const logScrollNonce = ref(0);

let sseAbort: AbortController | null = null;
let controlAbort: AbortController | null = null;
let clientsReqSeq = 0;
let controlSeq = 0;
let confirmSeq = 0;
let toastSeq = 0;
let syncEpoch = 0;
let nodesSyncInFlight = false;

export const baseState = computed(() => {
  const s = store.status?.state;
  if (!s) return "off";
  return s.startsWith("ready") ? "ready" : s;
});

export const currentG4Rate = computed(() => {
  const r = Number(store.status?.g4_cu_per_hour);
  return Number.isFinite(r) && r > 0 ? r : DEFAULT_G4_RATE;
});

export const loadedPacks = computed<PackMeta[]>(() => {
  const p = store.configMeta?.packs;
  return Array.isArray(p) && p.length ? p : FALLBACK_PACKS;
});

export const activeProxyNode = computed<ProxyNodeSummary | null>(() => {
  if (!store.proxyNodesSupported) return null;
  return store.proxyNodes?.active || store.status?.proxy_node || null;
});

export const dirtySummary = computed(() => {
  const hotSet = new Set(store.configMeta.hot_fields || DEFAULT_CONFIG_META.hot_fields);
  const { hot, cold } = computeConfigDiff(store.savedConfig, store.draftConfig, hotSet);
  const hasChanges = hot.length > 0 || cold.length > 0;
  const hasInvalid = store.invalidFields.size > 0;
  return { hot, cold, hasChanges, hasInvalid, total: hot.length + cold.length };
});

export function hasUnsavedChanges(includeRawToml = false): boolean {
  if (!store.apiKey || !store.savedConfig || !store.draftConfig) return false;
  const d = dirtySummary.value;
  const rawDirty = includeRawToml && Boolean(store.rawToml) && store.rawTomlText !== store.rawToml;
  return d.hasChanges || d.hasInvalid || rawDirty;
}

/* ---------- Toast System ---------- */
export function dismissToast(id: number): void {
  const item = store.toasts.find((x) => x.id === id);
  if (!item || item.closing) return;
  if (item.timer) {
    clearTimeout(item.timer);
    item.timer = null;
  }
  item.closing = true;
  setTimeout(() => {
    const idx = store.toasts.findIndex((x) => x.id === id);
    if (idx >= 0) store.toasts.splice(idx, 1);
  }, 220);
}

function scheduleToast(item: ToastItem, delayMs: number): void {
  if (item.timer) clearTimeout(item.timer);
  item.startedAt = performance.now();
  item.timer = setTimeout(() => {
    item.timer = null;
    if (!item.paused) dismissToast(item.id);
    else scheduleToast(item, 800);
  }, Math.max(200, delayMs));
}

export function pauseToast(id: number): void {
  const item = store.toasts.find((x) => x.id === id);
  if (!item || item.closing) return;
  item.paused = true;
  if (item.timer) {
    clearTimeout(item.timer);
    item.timer = null;
    item.remaining = Math.max(200, item.remaining - (performance.now() - item.startedAt));
  }
}

export function resumeToast(id: number): void {
  const item = store.toasts.find((x) => x.id === id);
  if (!item || item.closing || item.duration <= 0) return;
  item.paused = false;
  if (!item.timer) scheduleToast(item, item.remaining);
}

export function toast(msg: string, kind: ToastKind = "info", duration = 4500): void {
  if (activeConfirm.value || store.nodeDialogOpen) return;
  const live = store.toasts.filter((x) => !x.closing);
  while (live.length >= 3) {
    const oldest = live.shift();
    if (oldest) dismissToast(oldest.id);
  }
  const item: ToastItem = {
    id: ++toastSeq,
    msg,
    kind,
    duration,
    closing: false,
    remaining: duration,
    startedAt: performance.now(),
    paused: false,
    timer: null,
  };
  store.toasts.push(item);
  announceSR(msg);
  if (duration > 0) scheduleToast(item, duration);
}

export async function copyWithToast(text: string, toastMsg?: string): Promise<boolean> {
  const ok = await copyTextToClipboard(text);
  if (ok) toast(toastMsg || t("store.copied"), "ok", 2200);
  else toast(t("store.copyFailed"), "err", 3000);
  return ok;
}

/* ---------- Confirm Modal Promise ---------- */
export function askConfirm(
  title: string,
  desc: string,
  okText?: string,
  danger = true,
  cancelText?: string
): Promise<boolean> {
  if (activeConfirm.value) {
    const prev = activeConfirm.value;
    activeConfirm.value = null;
    prev.resolve(false);
  }
  const token = ++confirmSeq;
  return new Promise((resolve) => {
    activeConfirm.value = {
      token,
      title,
      desc,
      okText: okText || t("common.confirm"),
      cancelText: cancelText || t("common.cancel"),
      danger,
      resolve,
    };
  });
}

export function resolveConfirm(token: number, val: boolean): void {
  if (!activeConfirm.value || activeConfirm.value.token !== token) return;
  const req = activeConfirm.value;
  activeConfirm.value = null;
  req.resolve(val);
}

/* ---------- API & SSE ---------- */
export async function apiFetch(path: string, opts: RequestInit = {}): Promise<Response> {
  const headers: Record<string, string> = {
    Authorization: "Bearer " + store.apiKey,
    ...((opts.headers as Record<string, string> | undefined) || {}),
  };
  if (opts.body && !headers["Content-Type"]) headers["Content-Type"] = "application/json";
  const r = await fetch(path, { ...opts, headers });
  if (r.status === 401) {
    logout(t("auth.invalidKey"));
    throw new Error("unauthorized");
  }
  return r;
}

export async function readJsonSafe<T = Record<string, unknown>>(
  r: Response
): Promise<{ ok: boolean; status: number; data: T | null; text: string }> {
  const text = await r.text();
  let data: T | null = null;
  if (text) {
    try {
      data = JSON.parse(text) as T;
    } catch {
      data = null;
    }
  }
  return { ok: r.ok, status: r.status, data, text };
}

export function setPage(name: NavPage): void {
  store.page = name;
  if (name === "usage") {
    void loadUsage();
    void loadLogs();
  }
  if (name === "clients" && !store.clientsData) {
    void loadClients();
  }
}

export function openLogsView(filterWarn = false): void {
  store.logLevel = filterWarn ? "warn" : "all";
  setPage("usage");
  logScrollNonce.value += 1;
}

export function setFieldValidity(id: string, valid: boolean): void {
  if (valid) store.invalidFields.delete(id);
  else store.invalidFields.add(id);
}

export function focusFirstInvalidField(): void {
  const firstId = store.invalidFields.values().next().value;
  if (!firstId) return;
  if (firstId === "ovCustomUrl" && store.page !== "overview") setPage("overview");
  else if (firstId !== "ovCustomUrl" && store.page !== "config") setPage("config");
  requestAnimationFrame(() => {
    const el = document.getElementById(firstId);
    const parentAcc = el?.closest?.("details");
    if (parentAcc && !parentAcc.open) parentAcc.open = true;
    if (el) {
      el.focus({ preventScroll: false });
      el.scrollIntoView?.({ block: "center" });
    }
  });
}

export function switchDraftModelFamily(nextModel: string): void {
  if (!store.draftConfig) return;
  const b = store.draftConfig.basalt;
  const prev = b.model || "deepseek41";
  b.model = nextModel;
  const dsQuants = store.configMeta.deepseek_quants ?? DEFAULT_CONFIG_META.deepseek_quants ?? ["stq-1.75", "ud-iq1_m", "custom"];
  const m5Quants = store.configMeta.mistral5_quants ?? DEFAULT_CONFIG_META.mistral5_quants ?? ["mxfp4", "custom"];
  const famQuants = store.configMeta.model_quants?.[nextModel];
  if (prev !== nextModel && b.quant === "custom") {
    b.pack_url = "";
  }
  if (isMistralModel(nextModel)) {
    const valid = famQuants?.length ? famQuants : m5Quants;
    if (!valid.includes(b.quant)) {
      b.quant = valid[0] || "mxfp4";
      b.pack_url = "";
    }
    if (Number(b.spec) === 6) b.spec = 4;
    if (String(b.kv || "fp8").toLowerCase() === "fp16") b.kv = "fp8";
  } else if (nextModel === "deepseek41") {
    const valid = famQuants?.length ? famQuants : dsQuants;
    if (!valid.includes(b.quant)) {
      b.quant = valid[0] || "stq-1.75";
      b.pack_url = "";
    }
    if (prev !== "deepseek41" && Number(b.spec) === 4) b.spec = 6;
    if (String(b.kv || "fp8").toLowerCase() === "int8") b.kv = "fp8";
    if (String(b.kv_resident || "auto").toLowerCase() === "host") b.kv_resident = "auto";
  } else {
    const valid = famQuants?.length ? famQuants : ["custom"];
    if (!valid.includes(b.quant)) {
      b.quant = valid[0] || "custom";
      b.pack_url = "";
    }
    if (String(b.kv || "fp8").toLowerCase() === "int8") b.kv = "fp8";
    if (String(b.kv_resident || "auto").toLowerCase() === "host") b.kv_resident = "auto";
  }
  if (b.quant !== "custom") setFieldValidity("ovCustomUrl", true);
}

export function applySavedConfigResponse(
  d: { config?: ConsoleConfig; toml?: string; meta?: ConfigMeta; config_rev?: number },
  { syncTopWait = false } = {}
): void {
  if (d.meta) store.configMeta = d.meta;
  if (typeof d.config_rev === "number" && d.config_rev > 0) {
    store.configRev = d.config_rev;
  }
  store.remoteConfigStale = false;
  if (d.config) {
    store.savedConfig = deepClone(d.config);
    store.draftConfig = deepClone(d.config);
    if (syncTopWait || !store.waitGpuTouched) {
      store.topWaitGpu = Boolean(d.config.colab?.wait_gpu);
      store.waitGpuTouched = false;
    }
  }
  if (typeof d.toml === "string") {
    store.rawToml = d.toml;
    store.rawTomlText = d.toml;
  }
  store.invalidFields.clear();
}

export function discardDraft(): void {
  if (!store.savedConfig) return;
  if (store.remoteConfigStale) {
    void loadConfig({ showError: true }).then((ok) => {
      if (ok) toast(t("store.syncedServer"), "info", 2400);
    });
    return;
  }
  store.draftConfig = deepClone(store.savedConfig);
  store.invalidFields.clear();
  toast(t("store.discarded"), "info", 2200);
}

export async function syncRemoteConfig(): Promise<void> {
  const ok = await loadConfig({ showError: true });
  if (ok) {
    await loadClients();
    toast(t("store.syncedLatest"), "ok", 2600);
  }
}

export async function loadConfig({ showError = false, syncTopWait = false } = {}): Promise<boolean> {
  try {
    const r = await apiFetch("/_control/config");
    const parsed = await readJsonSafe<{
      config?: ConsoleConfig;
      toml?: string;
      config_rev?: number;
      path?: string;
      meta?: ConfigMeta;
      error?: { message?: string };
    }>(r);
    if (!parsed.ok || !parsed.data || !parsed.data.config) {
      if (parsed.data) {
        if (parsed.data.path) store.configPath = parsed.data.path;
        if (parsed.data.meta) store.configMeta = parsed.data.meta;
        if (typeof parsed.data.config_rev === "number" && parsed.data.config_rev > 0) {
          store.configRev = parsed.data.config_rev;
        }
        if (typeof parsed.data.toml === "string") {
          store.rawToml = parsed.data.toml;
          store.rawTomlText = parsed.data.toml;
        }
      }
      throw new Error(parsed.data?.error?.message || `HTTP ${parsed.status}`);
    }
    store.configPath = parsed.data.path || "";
    applySavedConfigResponse(parsed.data, { syncTopWait });
    return true;
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (showError && msg !== "unauthorized") toast(t("store.loadConfigFail", { msg }), "err", 5000);
    return false;
  }
}

export async function loadClients({ showError = false } = {}): Promise<void> {
  const reqId = ++clientsReqSeq;
  try {
    const r = await apiFetch("/_control/clients");
    const parsed = await readJsonSafe<ClientsResponse & { error?: { message?: string } }>(r);
    if (reqId !== clientsReqSeq) return;
    if (!parsed.ok || !parsed.data) throw new Error(parsed.data?.error?.message || `HTTP ${parsed.status}`);
    store.clientsData = parsed.data;
    const list = parsed.data.clients || [];
    if (list.length && !list.some((c) => c.id === store.activeClientId)) {
      store.activeClientId = list[0].id;
    }
  } catch (e) {
    if (reqId !== clientsReqSeq) return;
    const msg = e instanceof Error ? e.message : String(e);
    if (showError && msg !== "unauthorized") toast(t("store.loadClientsFail", { msg }), "err", 4000);
  }
}

export async function loadUsage({ showError = false } = {}): Promise<void> {
  try {
    const r = await apiFetch("/_control/usage?days=14");
    const parsed = await readJsonSafe<UsageResponse & { error?: { message?: string } }>(r);
    if (!parsed.ok || !parsed.data) throw new Error(parsed.data?.error?.message || `HTTP ${parsed.status}`);
    store.usageData = parsed.data;
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (showError && msg !== "unauthorized") toast(t("store.loadUsageFail", { msg }), "err", 4000);
  }
}

export async function loadLogs({ showError = false } = {}): Promise<void> {
  try {
    const r = await apiFetch("/_control/logs?vm=" + (store.includeVmLogs ? "1" : "0"));
    const parsed = await readJsonSafe<{ local?: string; vm?: string; error?: { message?: string } }>(r);
    if (!parsed.ok || !parsed.data) throw new Error(parsed.data?.error?.message || `HTTP ${parsed.status}`);
    store.logsLocal = parsed.data.local || "";
    store.logsVm = parsed.data.vm || "";
    logScrollNonce.value += 1;
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (showError && msg !== "unauthorized") toast(t("store.loadLogsFail", { msg }), "err", 4000);
  }
}

export function buildQuickFill(clientId = "dsh") {
  const ep = store.clientsData?.endpoint || {};
  const cid = clientId || "dsh";
  const isClaude = cid === "claude";
  const apiType = CLIENT_API_TYPES[cid] || "chat-completions";
  const internalOrigin = (ep.base_url || (ep.openai_base_url || "").replace(/\/v1\/?$/, "") || location.origin).replace(/\/$/, "");
  const origin = store.usePublicOrigin ? location.origin : internalOrigin;
  const baseUrl = origin ? (isClaude ? origin : `${origin}/v1`) : "—";
  const apiKey = store.apiKey || ep.api_key || "";
  const maskedKey = maskApiKey(apiKey);
  const model = ep.model || store.status?.model || "—";
  const maxCtx = Number(ep.max_context || store.status?.max_context) || 0;
  const maxOut = maxCtx > 0 ? Math.min(131072, Math.floor(maxCtx / 2)) : 0;
  const ctxOutText = maxCtx > 0 ? `${maxCtx} / ${maxOut}` : "—";
  const fullText = [
    `${t("qf.apiType")}: ${apiType}`,
    `${t("qf.baseUrl")}: ${baseUrl}`,
    `${t("qf.apiKey")}: ${apiKey || "—"}`,
    `${t("qf.modelId")}: ${model}`,
    `${t("qf.ctxMaxOut")}: ${ctxOutText}`,
  ].join("\n");
  return { apiType, baseUrl, apiKey, maskedKey, model, maxCtx, maxOut, ctxOutText, fullText };
}

export function rewriteClientOrigin(text?: string): string {
  if (!text || !store.usePublicOrigin) return text || "";
  const ep = store.clientsData?.endpoint || {};
  const internalOrigin = (ep.openai_base_url || "http://127.0.0.1:18080/v1").replace(/\/v1\/?$/, "");
  if (!internalOrigin || internalOrigin === location.origin) return text;
  return text.split(internalOrigin).join(location.origin);
}

function syncPendingRemoteRevs(): void {
  const st = store.status;
  if (!st || !store.authenticated) return;
  const epoch = syncEpoch;
  if (
    store.proxyNodesSupported &&
    typeof st.nodes_rev === "number" &&
    store.lastSeenNodesRev > 0 &&
    st.nodes_rev > store.lastSeenNodesRev &&
    !store.nodeBusy &&
    store.testingNodeId === null &&
    !nodesSyncInFlight
  ) {
    const targetRev = st.nodes_rev;
    let synced = false;
    nodesSyncInFlight = true;
    void loadProxyNodes({ showError: false })
      .then((res) => {
        if (epoch !== syncEpoch || !store.authenticated) return;
        if (res) {
          synced = true;
          if (targetRev > store.lastSeenNodesRev) store.lastSeenNodesRev = targetRev;
        }
      })
      .finally(() => {
        if (epoch !== syncEpoch) return;
        nodesSyncInFlight = false;
        if (
          synced &&
          (store.status?.nodes_rev || 0) > store.lastSeenNodesRev &&
          !store.nodeBusy &&
          store.testingNodeId === null
        ) {
          syncPendingRemoteRevs();
        }
      });
  }
}

watch(
  () => [store.nodeBusy, store.testingNodeId],
  () => syncPendingRemoteRevs()
);

export function applyStatusUpdate(st: ServerStatus): void {
  const prevBase = store.lastBaseState;
  const nextBase = st.state && st.state.startsWith("ready") ? "ready" : st.state || "off";
  const isFirstSnapshot = prevBase === null;
  store.status = st;
  store.lastBaseState = nextBase;

  const prevSig = store.lastEndpointSig;
  const nextSig = `${st.model_family || ""}|${st.model || ""}|${st.max_context || ""}|${st.quant || ""}|${st.effort || ""}|${st.vision || ""}`;
  store.lastEndpointSig = nextSig;

  if (isFirstSnapshot) {
    if (typeof st.nodes_rev === "number") store.lastSeenNodesRev = st.nodes_rev;
  } else {
    if (typeof st.config_rev === "number" && store.configRev > 0 && st.config_rev > store.configRev && !store.savingConfig) {
      if (hasUnsavedChanges(true)) {
        store.remoteConfigStale = true;
      } else {
        void loadConfig({ showError: false });
      }
    }
    syncPendingRemoteRevs();
  }

  const busyControl = store.controlAction !== null;
  let refreshed = false;
  if (prevBase !== null && prevBase !== nextBase) {
    if (prevBase === "off" && nextBase === "starting") store.dismissedErrorKey = null;
    if (!store.savingConfig && !busyControl && (nextBase === "ready" || nextBase === "off")) {
      refreshed = true;
      void loadClients();
      void loadUsage();
      void loadLogs();
    }
    if (nextBase === "ready") announceSR(t("store.srG4Ready"));
  }
  if (!refreshed && prevSig !== null && prevSig !== nextSig && !store.savingConfig) {
    void loadClients();
  }
}

async function startEventStream(): Promise<void> {
  if (sseAbort) sseAbort.abort();
  const ctrl = new AbortController();
  sseAbort = ctrl;
  let backoffMs = 2000;
  let consecutiveFails = 0;
  while (!ctrl.signal.aborted && store.apiKey) {
    try {
      const r = await apiFetch("/_control/events", { signal: ctrl.signal });
      if (!r.ok || !r.body) throw new Error("HTTP " + r.status);
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const ln of lines) {
          if (ln.startsWith("data: ")) {
            try {
              applyStatusUpdate(JSON.parse(ln.slice(6)) as ServerStatus);
              backoffMs = 2000;
              consecutiveFails = 0;
              store.sseDisconnected = false;
            } catch {
              // Ignore malformed SSE line
            }
          }
        }
      }
      consecutiveFails += 1;
      if (consecutiveFails >= 2) store.sseDisconnected = true;
      backoffMs = Math.min(10000, backoffMs * 2);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (ctrl.signal.aborted || msg === "unauthorized") return;
      consecutiveFails += 1;
      if (consecutiveFails >= 2) store.sseDisconnected = true;
      backoffMs = Math.min(10000, backoffMs * 2);
    }
    if (ctrl.signal.aborted || !store.apiKey) return;
    await new Promise((res) => setTimeout(res, backoffMs));
  }
}

export async function verifyAndBoot(): Promise<void> {
  let hasProxyNodes = false;
  try {
    const r = await apiFetch("/_control/status");
    const parsed = await readJsonSafe<ServerStatus & { error?: { message?: string } }>(r);
    if (!parsed.ok || !parsed.data) throw new Error(parsed.data?.error?.message || `HTTP ${parsed.status}`);
    store.authError = "";
    store.authenticated = true;
    hasProxyNodes = Boolean(parsed.data.proxy_node);
    store.proxyNodesSupported = hasProxyNodes;
    if (!hasProxyNodes) store.proxyNodes = null;
    applyStatusUpdate(parsed.data);
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (msg !== "unauthorized") {
      store.authenticated = false;
      store.authError = t("auth.connectFailed", { msg });
    }
    return;
  }
  await Promise.all([
    loadConfig({ showError: true }),
    loadClients({ showError: false }),
    loadUsage({ showError: false }),
    loadLogs({ showError: false }),
    ...(hasProxyNodes ? [loadProxyNodes({ showError: false })] : []),
  ]);
  void startEventStream();
}

export async function loginWithKey(rawKey: string): Promise<void> {
  const k = rawKey.trim();
  if (!k) return;
  store.apiKey = k;
  safeStorageSet(localStorage, STORAGE_KEY, k);
  await verifyAndBoot();
}

export function logout(msg = ""): void {
  safeStorageRemove(localStorage, STORAGE_KEY);
  store.apiKey = "";
  store.authenticated = false;
  store.authError = msg;
  store.status = null;
  store.lastBaseState = null;
  store.lastEndpointSig = null;
  store.savedConfig = null;
  store.draftConfig = null;
  store.clientsData = null;
  store.keyRevealed = false;
  store.savingConfig = false;
  store.controlAction = null;
  store.waitGpuTouched = false;
  store.dismissedErrorKey = null;
  store.proxyNodesSupported = false;
  store.proxyNodes = null;
  store.nodeDialogOpen = false;
  store.nodeBusy = false;
  store.nodeLastError = "";
  store.testingNodeId = null;
  store.configRev = 0;
  store.remoteConfigStale = false;
  store.sseDisconnected = false;
  store.lastSeenNodesRev = 0;
  store.invalidFields.clear();
  clientsReqSeq += 1;
  controlSeq += 1;
  syncEpoch += 1;
  nodesSyncInFlight = false;
  if (controlAbort) {
    controlAbort.abort();
    controlAbort = null;
  }
  if (sseAbort) {
    sseAbort.abort();
    sseAbort = null;
  }
  if (activeConfirm.value) {
    const prev = activeConfirm.value;
    activeConfirm.value = null;
    prev.resolve(false);
  }
}

/* ---------- Config Save & Raw TOML ---------- */
export async function saveDraftConfig(afterAction: "save" | "apply"): Promise<void> {
  if (!store.draftConfig || store.savingConfig) return;
  if (store.draftConfig.basalt.quant === "custom") {
    setFieldValidity("ovCustomUrl", isValidHttpUrl(store.draftConfig.basalt.pack_url || ""));
  } else {
    setFieldValidity("ovCustomUrl", true);
  }
  if (store.invalidFields.size > 0) {
    toast(t("store.fixInvalidBeforeSave"), "err", 4200);
    focusFirstInvalidField();
    return;
  }
  const dirty = dirtySummary.value;
  if (afterAction === "apply" && !dirty.hasChanges) {
    if (baseState.value === "ready") await runGpuAction("restart", { skipUnsavedCheck: true });
    else if (baseState.value === "off") await runGpuAction("start", { skipUnsavedCheck: true });
    else toast(t("store.g4Transitioning"), "warn", 4000);
    return;
  }
  store.savingConfig = true;
  let shouldRun: "start" | "restart" | null = null;
  try {
    const postConfig = async (force = false) => {
      const r = await apiFetch("/_control/config", {
        method: "POST",
        body: JSON.stringify({
          config: store.draftConfig,
          expected_rev: store.configRev > 0 ? store.configRev : undefined,
          force,
        }),
      });
      return readJsonSafe<{
        config: ConsoleConfig;
        toml: string;
        config_rev?: number;
        hot_changed?: string[];
        cold_changed?: string[];
        restart_required?: boolean;
        error?: { message?: string; type?: string };
      }>(r);
    };

    let parsed = await postConfig(false);
    if (parsed.status === 409 && parsed.data) {
      store.savingConfig = false;
      const serverRev = parsed.data.config_rev;
      const conflictMsg =
        typeof serverRev === "number"
          ? t("store.conflictRev", { rev: serverRev })
          : t("store.conflictGeneric");
      const overwrite = await askConfirm(
        t("store.conflictTitle"),
        t("store.conflictDesc", { msg: conflictMsg }),
        t("store.conflictOverwrite"),
        true,
        t("store.conflictLoadLatest")
      );
      if (!overwrite) {
        applySavedConfigResponse(parsed.data);
        await loadClients();
        toast(t("store.syncedServer"), "info", 3200);
        return;
      }
      store.savingConfig = true;
      parsed = await postConfig(true);
    }

    if (!parsed.ok || !parsed.data) {
      toast(t("store.saveFail", { msg: parsed.data?.error?.message || `HTTP ${parsed.status}` }), "err", 6000);
      return;
    }
    const d = parsed.data;
    const waitChanged = (d.hot_changed || []).includes("colab.wait_gpu");
    applySavedConfigResponse(d, { syncTopWait: waitChanged });
    await loadClients();

    if (afterAction === "apply") {
      await fetchFreshStatus();
      if (baseState.value === "ready") shouldRun = "restart";
      else if (baseState.value === "off") shouldRun = "start";
      else toast(t("store.savedTransitioning"), "info", 4800);
      return;
    }
    if (baseState.value === "ready") {
      if (d.restart_required) {
        toast(t("store.savedRestartNeeded", { fields: (d.cold_changed || []).join(", ") }), "warn", 6000);
      } else {
        toast(t("store.savedLive"), "ok", 3200);
      }
    } else {
      toast(t("store.savedNextStart"), "ok", 3200);
    }
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (msg !== "unauthorized") toast(t("store.saveFail", { msg }), "err", 6000);
  } finally {
    store.savingConfig = false;
  }
  if (shouldRun) await runGpuAction(shouldRun, { skipUnsavedCheck: true });
}

export async function saveRawToml(): Promise<void> {
  if (store.savingConfig) return;
  if (hasUnsavedChanges(false)) {
    const ok = await askConfirm(
      t("store.tomlOverwriteTitle"),
      t("store.tomlOverwriteDesc"),
      t("store.tomlOverwriteOk"),
      false
    );
    if (!ok) return;
  }
  store.savingConfig = true;
  try {
    const postToml = async (force = false) => {
      const r = await apiFetch("/_control/config", {
        method: "POST",
        body: JSON.stringify({
          toml: store.rawTomlText,
          expected_rev: store.configRev > 0 ? store.configRev : undefined,
          force,
        }),
      });
      return readJsonSafe<{
        config: ConsoleConfig;
        toml: string;
        config_rev?: number;
        hot_changed?: string[];
        restart_required?: boolean;
        error?: { message?: string };
      }>(r);
    };
    let parsed = await postToml(false);
    if (parsed.status === 409 && parsed.data) {
      store.savingConfig = false;
      const serverRev = parsed.data.config_rev;
      const conflictMsg =
        typeof serverRev === "number"
          ? t("store.conflictRev", { rev: serverRev })
          : t("store.conflictGeneric");
      const overwrite = await askConfirm(
        t("store.conflictTitle"),
        t("store.conflictTomlDesc", { msg: conflictMsg }),
        t("store.conflictOverwrite"),
        true,
        t("store.conflictLoadLatest")
      );
      if (!overwrite) {
        applySavedConfigResponse(parsed.data);
        await loadClients();
        toast(t("store.syncedServer"), "info", 3200);
        return;
      }
      store.savingConfig = true;
      parsed = await postToml(true);
    }
    if (!parsed.ok || !parsed.data) {
      toast(t("store.tomlValidationFail", { msg: parsed.data?.error?.message || `HTTP ${parsed.status}` }), "err", 6500);
      return;
    }
    const d = parsed.data;
    const waitChanged = (d.hot_changed || []).includes("colab.wait_gpu");
    applySavedConfigResponse(d, { syncTopWait: waitChanged });
    await loadClients();
    toast(d.restart_required ? t("store.tomlSavedRestart") : t("store.tomlSavedSync"), d.restart_required ? "warn" : "ok");
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (msg !== "unauthorized") toast(t("store.saveFail", { msg }), "err");
  } finally {
    store.savingConfig = false;
  }
}

/* ---------- GPU Lifecycle Actions ---------- */
async function streamControl(
  path: string,
  body: Record<string, unknown>,
  signal: AbortSignal
): Promise<{ ok: boolean; kind: string; status: number; rest: string }> {
  const r = await apiFetch(path, { method: "POST", body: JSON.stringify(body), signal });
  if (!r.ok || !r.body) return { ok: false, kind: "HTTP_ERROR", status: r.status, rest: "HTTP " + r.status };
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "";
  let kind = "";
  let rest = "";
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    const lines = buf.split("\n");
    buf = lines.pop() || "";
    for (const ln of lines) {
      const s = ln.trim();
      if (!s) continue;
      const idx = s.indexOf(" ");
      const k = idx >= 0 ? s.slice(0, idx) : s;
      const v = idx >= 0 ? s.slice(idx + 1) : "";
      if (
        k === "READY" ||
        k === "FAILED" ||
        k === "STOPPED" ||
        k === "STILL" ||
        k === "ALREADY_ACTIVE" ||
        k === "ALREADY_RESTARTING"
      ) {
        kind = k;
        rest = v;
      }
    }
  }
  return { ok: kind === "READY" || kind === "STOPPED", kind, status: r.status, rest };
}

export async function fetchFreshStatus(): Promise<ServerStatus | null> {
  try {
    const r = await apiFetch("/_control/status");
    const parsed = await readJsonSafe<ServerStatus>(r);
    if (parsed.ok && parsed.data) {
      applyStatusUpdate(parsed.data);
      return parsed.data;
    }
  } catch {
    // Ignore transient network errors
  }
  return null;
}

export async function reconnectEventStream(): Promise<void> {
  await fetchFreshStatus();
  if (store.apiKey && store.authenticated) {
    void startEventStream();
  }
}

function describeLaunchTarget() {
  const cfg = store.savedConfig || store.draftConfig;
  const modelFamily = cfg?.basalt?.model || store.status?.model_family || "deepseek41";
  const quant = cfg?.basalt?.quant || store.status?.quant || (isMistralModel(modelFamily) ? "mxfp4" : "stq-1.75");
  const sc = findScenarioMeta(loadedPacks.value, modelFamily, quant);
  const presetLabel = `${formatModelFamily(modelFamily)} · ${sc ? `${sc.title} (${sc.code})` : quant}`;
  const eta = sc ? sc.eta : t("store.etaFallback");
  const uncEffective = cfg
    ? Boolean(cfg.basalt?.uncensor) && Number(cfg.basalt?.uncensor_scale ?? 1) > 0
    : store.status?.uncensor !== "original";
  const uncLabel = uncEffective
      ? t("common.uncensored")
      : t("common.original");
  const allocLabel = formatAllocBackend(cfg?.colab?.alloc_backend || store.status?.alloc_backend || "auto", "");
  const pn = activeProxyNode.value;
  const nodeLabel = pn && pn.id ? pn.name : "";
  const idleMin = cfg?.colab?.idle_min ?? store.status?.idle_stop_min ?? 30;
  const waitMin = Number(cfg?.colab?.wait_gpu_min ?? store.status?.wait_gpu_min ?? 120);
  const waitCapLabel = waitMin > 0 ? t("store.waitCapMin", { min: waitMin }) : t("store.waitCapUnlimited");
  return { presetLabel, eta, uncLabel, allocLabel, nodeLabel, idleMin, waitCapLabel, rate: currentG4Rate.value };
}

async function handleDetachedStream(kind: "start" | "restart" | "stop", fallbackErr: string, wasPendingStop = false) {
  const fresh = await fetchFreshStatus();
  if (!fresh) {
    toast(t("store.streamLostNoStatus"), "info", 5000);
    return;
  }
  const fBase = fresh.state && fresh.state.startsWith("ready") ? "ready" : fresh.state || "off";
  if (kind === "stop") {
    if (fBase === "off") {
      const billed = fresh.last_stop && Number(fresh.last_stop.cu) > 0;
      toast(
        billed
          ? t("store.stoppedBilled", { cu: Number(fresh.last_stop?.cu).toFixed(2) })
          : wasPendingStop
            ? t("store.cancelledFree")
            : t("store.stoppedFree"),
        "ok",
        4500
      );
      return;
    }
    if (fBase === "stopping") {
      toast(t("store.stopStreamDropped"), "info", 4800);
      return;
    }
    toast(t("store.stopUnconfirmed", { err: fallbackErr || "disconnected" }), "warn", 5500);
    return;
  }
  if (fBase === "starting") {
    toast(t("store.startStreamDropped"), "info", 4800);
    return;
  }
  if (fBase === "ready") {
    toast(t("store.g4Ready"), "ok", 4000);
    return;
  }
  if (fBase === "stopping") {
    toast(t("store.startAbortedStopping"), "info", 4200);
    return;
  }
  const validStop = fresh.last_stop?.reason === "start failed" ? fresh.last_stop : null;
  const info = formatError(fresh.last_error || fallbackErr || "disconnected", validStop, fresh.last_error_info);
  const tone: ToastKind = info?.tone === "info" ? "info" : info?.tone === "warn" ? "warn" : "err";
  toast(info ? info.summary : t("store.startIncomplete"), tone, 5500);
}

export async function runGpuAction(
  kind: "start" | "restart" | "stop",
  { skipUnsavedCheck = false, waitGpuOverride }: { skipUnsavedCheck?: boolean; waitGpuOverride?: boolean } = {}
): Promise<void> {
  const readSnap = () => {
    const s = store.status || {};
    const b = s.state && s.state.startsWith("ready") ? "ready" : s.state || "off";
    return {
      st: s,
      base: b,
      activeReq: Number(s.active) || 0,
      hasAllocated: !isPreAlloc(s),
      restarting: Boolean(s.restarting),
    };
  };

  if (store.apiKey) await fetchFreshStatus();
  const snap = readSnap();
  let wasPendingAtStop = false;

  const activeReqWarning = (s: ReturnType<typeof readSnap>): string =>
    s.activeReq > 0 ? t("store.activeReqWarn", { n: s.activeReq }) + " " : "";

  if (kind === "start" || kind === "restart") {
    if (store.savingConfig || store.controlAction !== null) return;
    if (kind === "start" && (snap.base !== "off" || snap.restarting)) {
      const msg =
        snap.base === "ready"
          ? t("store.alreadyRunning")
          : snap.base === "stopping"
            ? t("store.alreadyStopping")
            : t("store.alreadyStarting");
      toast(msg, "info", 3800);
      return;
    }
    if (kind === "restart" && (snap.base !== "ready" || snap.restarting)) {
      toast(snap.restarting ? t("store.alreadyRestarting") : t("store.notRunningCantRestart"), "info", 3600);
      return;
    }
    const pn = activeProxyNode.value;
    if (pn && pn.id) {
      if (pn.core_installing) {
        toast(t("store.proxyInstallingWarn", { name: pn.name }), "warn", 5000);
        return;
      }
      if (pn.error) {
        toast(t("store.proxyErrorToast", { name: pn.name, err: pn.error }), "err", 6000);
        return;
      }
      if (pn.kind === "vless" && !pn.running) {
        toast(t("store.proxyVlessDownToast", { name: pn.name }), "err", 6000);
        return;
      }
    }
    if (!skipUnsavedCheck && store.savedConfig && store.draftConfig) {
      const dirty = dirtySummary.value;
      if (dirty.hasInvalid) {
        toast(t("store.invalidBeforeLaunch"), "err", 4500);
        focusFirstInvalidField();
        return;
      }
      if (dirty.hasChanges) {
        const target = describeLaunchTarget();
        const okOld = await askConfirm(
          t("store.unsavedLaunchTitle"),
          t(kind === "restart" ? "store.unsavedLaunchDescRestart" : "store.unsavedLaunchDescStart", {
            n: dirty.total,
            preset: target.presetLabel,
            unc: target.uncLabel,
          }),
          t(kind === "restart" ? "store.unsavedLaunchOkRestart" : "store.unsavedLaunchOkStart"),
          false,
          t("store.unsavedLaunchCancel")
        );
        if (!okOld) return;
      }
    }
    const target = describeLaunchTarget();
    const effectiveWaitGpu = waitGpuOverride !== undefined ? waitGpuOverride : store.topWaitGpu;
    const waitHint = effectiveWaitGpu
      ? t("store.waitHintOn", { cap: target.waitCapLabel })
      : t("store.waitHintOff");
    if (kind === "start") {
      const nodeSuffix = target.nodeLabel ? t("store.startConfirmNode", { node: target.nodeLabel }) : "";
      const ok = await askConfirm(
        t("store.startConfirmTitle"),
        t("store.startConfirmDesc", {
          preset: target.presetLabel,
          unc: target.uncLabel,
          alloc: target.allocLabel,
          nodeSuffix,
          eta: target.eta,
          rate: target.rate,
          idle: target.idleMin,
          waitHint,
        }),
        t("store.startConfirmOk"),
        false,
        t("store.startConfirmCancel")
      );
      if (!ok) return;
    } else {
      const guard = activeReqWarning(snap);
      const ok = await askConfirm(
        t("store.restartConfirmTitle"),
        t("store.restartConfirmDesc", {
          guard,
          preset: target.presetLabel,
          unc: target.uncLabel,
          eta: target.eta,
          rate: target.rate,
          waitHint,
        }),
        t("store.restartConfirmOk"),
        true,
        t("common.cancel")
      );
      if (!ok) return;
    }
    if (store.apiKey) await fetchFreshStatus();
    const post = readSnap();
    if (store.savingConfig || store.controlAction !== null) return;
    if (kind === "start" && (post.base !== "off" || post.restarting)) {
      const msg =
        post.base === "ready"
          ? t("store.alreadyRunning")
          : post.base === "stopping"
            ? t("store.alreadyStopping")
            : t("store.alreadyStarting");
      toast(msg, "info", 3800);
      return;
    }
    if (kind === "restart" && (post.base !== "ready" || post.restarting)) {
      toast(post.restarting ? t("store.alreadyRestarting") : t("store.stateChangedSkipRestart"), "info", 3600);
      return;
    }
  } else {
    const isStopInFlight = () => store.controlAction === "stop";
    if (isStopInFlight() || snap.base === "stopping") return;
    const askedAsFreeCancel = snap.base === "starting" && !snap.hasAllocated;
    let title: string;
    let desc: string;
    let okLabel: string;
    let isDanger: boolean;
    let cancelLabel: string;
    if (askedAsFreeCancel) {
      title = t("store.cancelFreeTitle");
      desc = t("store.cancelFreeDesc");
      okLabel = t("store.cancelFreeOk");
      isDanger = false;
      cancelLabel = t("store.cancelFreeCancel");
    } else if (snap.base === "starting" && snap.hasAllocated) {
      title = t("store.abortLoadingTitle");
      desc = t("store.abortLoadingDesc", { ran: mmss(snap.st.ran) });
      okLabel = t("store.abortLoadingOk");
      isDanger = true;
      cancelLabel = t("store.abortLoadingCancel");
    } else {
      const guard = activeReqWarning(snap);
      title = t("store.stopConfirmTitle");
      desc = t("store.stopConfirmDesc", { guard, cu: Number(snap.st.cu || 0).toFixed(2) });
      okLabel = t("store.stopConfirmOk");
      isDanger = true;
      cancelLabel = t("common.cancel");
    }
    const ok = await askConfirm(title, desc, okLabel, isDanger, cancelLabel);
    if (!ok) return;

    if (askedAsFreeCancel && store.apiKey) await fetchFreshStatus();
    const post = readSnap();
    if (isStopInFlight() || post.base === "stopping") return;
    if (post.base === "off") {
      toast(t("store.alreadyOff"), "info", 3000);
      return;
    }
    if (askedAsFreeCancel && (post.hasAllocated || post.base === "ready")) {
      const okBilled = await askConfirm(
        t("store.allocatedDuringConfirmTitle"),
        t("store.allocatedDuringConfirmDesc", {
          readyPart: post.base === "ready" ? t("store.allocatedDuringConfirmReady") : "",
        }),
        t("store.allocatedDuringConfirmOk"),
        true,
        t("store.allocatedDuringConfirmCancel")
      );
      if (!okBilled) return;
    }
    const finalSnap = readSnap();
    if (finalSnap.base === "off" || finalSnap.base === "stopping" || isStopInFlight()) return;
    wasPendingAtStop = finalSnap.base === "starting" && !finalSnap.hasAllocated;
    if (controlAbort) {
      controlAbort.abort();
      controlAbort = null;
    }
  }

  const mySeq = ++controlSeq;
  const abortCtrl = new AbortController();
  const effectiveWaitGpu = waitGpuOverride !== undefined ? waitGpuOverride : store.topWaitGpu;
  if ((kind === "start" || kind === "restart") && waitGpuOverride !== undefined) {
    store.topWaitGpu = waitGpuOverride;
    store.waitGpuTouched = true;
  }
  store.controlAction = kind;
  controlAbort = abortCtrl;
  try {
    if (kind === "start" || kind === "restart") {
      const isRestart = kind === "restart";
      store.dismissedErrorKey = null;
      toast(
        isRestart ? t("store.submittingRestart") : t("store.submittingStart"),
        isRestart ? "warn" : "info",
        3600
      );
      const res = await streamControl(
        isRestart ? "/_control/restart" : "/_control/up",
        isRestart ? { wait_gpu: effectiveWaitGpu } : { wait_gpu: effectiveWaitGpu, if_off: true },
        abortCtrl.signal
      );
      if (abortCtrl.signal.aborted || mySeq !== controlSeq) return;
      const maybeProxyDrop = !res.kind || (res.kind === "HTTP_ERROR" && Number(res.status) >= 500);
      if (res.ok) {
        const elapsed = mmss(Number(res.rest || 0));
        toast(isRestart ? t("store.restartDone", { time: elapsed }) : t("store.startDone", { time: elapsed }), "ok", 4500);
      } else if (res.kind === "ALREADY_ACTIVE") {
        const stWord = res.rest.trim().split(/\s+/)[0] || "";
        const msg =
          stWord === "ready"
            ? t("store.alreadyRunning")
            : stWord === "stopping"
              ? t("store.alreadyStopping")
              : t("store.alreadyStarting");
        toast(msg, "info", 3800);
      } else if (res.kind === "ALREADY_RESTARTING") {
        toast(t("store.alreadyRestarting"), "info", 3800);
      } else if (maybeProxyDrop) {
        await handleDetachedStream(kind, res.rest || "disconnected");
      } else if (/start cancelled/i.test(res.rest)) {
        const fresh = await fetchFreshStatus();
        if (!fresh || fresh.state === "stopping") {
          toast(t("store.startAbortedStopping"), "info", 4000);
        } else {
          const validStop = fresh.state === "off" && fresh.last_stop?.reason === "start failed" ? fresh.last_stop : null;
          const matchingInfo =
            fresh.state === "off" && fresh.last_error === res.rest ? fresh.last_error_info : null;
          const info = formatError(res.rest, validStop, matchingInfo);
          toast(info ? info.summary : t("store.startAbortedShort"), info?.tone === "info" ? "info" : "warn", 4200);
        }
      } else {
        const fresh = await fetchFreshStatus();
        const matchingInfo =
          fresh?.state === "off" && fresh.last_error === res.rest ? fresh.last_error_info : null;
        const info = formatError(res.rest || res.kind, null, matchingInfo);
        const tone: ToastKind = info?.tone === "info" ? "info" : info?.tone === "warn" ? "warn" : "err";
        const fallback = isRestart
          ? t("store.restartFailed", { msg: res.rest || res.kind })
          : t("store.startFailed", { msg: res.rest || res.kind });
        toast(info ? info.summary : fallback, tone, 6500);
      }
    } else {
      toast(wasPendingAtStop ? t("store.cancellingQueue") : t("store.stoppingG4"), "info", 3500);
      const res = await streamControl("/_control/down", { exit: false }, abortCtrl.signal);
      if (abortCtrl.signal.aborted || mySeq !== controlSeq) return;
      const maybeProxyDrop = !res.kind || (res.kind === "HTTP_ERROR" && Number(res.status) >= 500);
      if (res.ok) {
        const fresh = await fetchFreshStatus();
        const billed = fresh?.state === "off" && fresh.last_stop && Number(fresh.last_stop.cu) > 0;
        if (billed) {
          toast(t("store.stoppedBilled", { cu: Number(fresh?.last_stop?.cu).toFixed(2) }), "ok", 4500);
        } else {
          toast(wasPendingAtStop ? t("store.cancelledFree") : t("store.stoppedFree"), "ok", 4000);
        }
      } else if (maybeProxyDrop) {
        await handleDetachedStream("stop", res.rest || "disconnected", wasPendingAtStop);
      } else {
        toast(t("store.stopError", { msg: res.rest || res.kind }), "err", 5500);
      }
    }
  } catch (e) {
    if (abortCtrl.signal.aborted || mySeq !== controlSeq) return;
    if (e instanceof Error && (e.name === "AbortError" || e.message === "unauthorized")) return;
    await handleDetachedStream(kind, e instanceof Error ? e.message : String(e), wasPendingAtStop);
  } finally {
    if (mySeq === controlSeq) {
      store.controlAction = null;
      controlAbort = null;
      if (store.apiKey) {
        await fetchFreshStatus();
        if (store.apiKey) await Promise.all([loadClients(), loadUsage(), loadLogs()]);
      }
    }
  }
}

/* ---------- Proxy Nodes Helpers (feature-detected) ---------- */
export function openNodeDialog(tab: ProxyNodeTab = "list"): void {
  if (!store.proxyNodesSupported) return;
  store.nodeTab = tab;
  store.nodeDialogOpen = true;
}

export async function loadProxyNodes({ showError = false } = {}): Promise<ProxyNodesResponse | null> {
  try {
    const r = await apiFetch("/_control/nodes");
    if (r.status === 404 || r.status === 405) {
      store.proxyNodesSupported = false;
      store.proxyNodes = null;
      return null;
    }
    const parsed = await readJsonSafe<ProxyNodesResponse & { error?: { message?: string } }>(r);
    if (!parsed.ok || !parsed.data) throw new Error(parsed.data?.error?.message || `HTTP ${parsed.status}`);
    store.proxyNodesSupported = true;
    store.proxyNodes = parsed.data;
    return parsed.data;
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    if (showError && msg !== "unauthorized") toast(t("store.loadNodesFail", { msg }), "err", 4500);
    return null;
  }
}

export async function selectProxyNode(id: string): Promise<boolean> {
  if (store.nodeBusy || !store.proxyNodesSupported) return false;
  store.nodeBusy = true;
  store.nodeLastError = "";
  try {
    const r = await apiFetch("/_control/nodes", {
      method: "POST",
      body: JSON.stringify({ action: "select", id }),
    });
    const parsed = await readJsonSafe<ProxyNodesResponse & { error?: { message?: string } }>(r);
    if (!parsed.ok || !parsed.data) {
      const errMsg = parsed.data?.error?.message || `HTTP ${parsed.status}`;
      store.nodeLastError = errMsg;
      toast(t("store.selectNodeFail", { msg: errMsg }), "err", 5500);
      return false;
    }
    store.proxyNodes = parsed.data;
    const label = parsed.data.active?.id ? parsed.data.active.name : t("common.directDefault");
    const queueingNow = baseState.value === "starting" && isPreAlloc(store.status);
    toast(
      queueingNow ? t("store.selectNodeQueue", { label }) : t("store.selectNodeNext", { label }),
      "ok",
      3800
    );
    return true;
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    store.nodeLastError = msg;
    if (msg !== "unauthorized") toast(t("store.selectNodeFail", { msg }), "err", 5500);
    return false;
  } finally {
    store.nodeBusy = false;
  }
}

export async function testProxyNode(id: string): Promise<ProxyNodesResponse | null> {
  if (store.testingNodeId !== null || !store.proxyNodesSupported) return null;
  store.testingNodeId = id;
  store.nodeLastError = "";
  try {
    const r = await apiFetch("/_control/nodes", {
      method: "POST",
      body: JSON.stringify({ action: "test", id }),
    });
    const parsed = await readJsonSafe<ProxyNodesResponse & { error?: { message?: string } }>(r);
    if (!parsed.ok || !parsed.data) {
      const errMsg = parsed.data?.error?.message || `HTTP ${parsed.status}`;
      store.nodeLastError = errMsg;
      toast(t("store.testNodeFail", { msg: errMsg }), "err", 5500);
      return null;
    }
    store.proxyNodes = parsed.data;
    const res = parsed.data.test;
    if (res?.ok) {
      const loc = [res.country, res.city || res.region].filter(Boolean).join(" · ");
      const ms = typeof res.latency_ms === "number" ? `${res.latency_ms}ms` : "";
      const colab = res.colab_ok ? t("nodes.testColabOk") : t("nodes.testColabTimeout");
      const summary = [loc || res.ip || t("store.testNodeConnected"), ms, colab].filter(Boolean).join(" · ");
      toast(t("store.testNodeDone", { summary }), res.colab_ok ? "ok" : "warn", 4800);
    } else {
      toast(t("store.testNodeFail", { msg: res?.error || t("store.testNodeUnreachable") }), "err", 5500);
    }
    return parsed.data;
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    store.nodeLastError = msg;
    if (msg !== "unauthorized") toast(t("store.testNodeFail", { msg }), "err", 5500);
    return null;
  } finally {
    store.testingNodeId = null;
  }
}

export async function installProxyCore(): Promise<(ProxyNodesResponse & { already_installed?: boolean }) | null> {
  if (store.nodeBusy || !store.proxyNodesSupported) return null;
  store.nodeBusy = true;
  store.nodeLastError = "";
  try {
    const r = await apiFetch("/_control/nodes", {
      method: "POST",
      body: JSON.stringify({ action: "install_core" }),
    });
    const parsed = await readJsonSafe<
      ProxyNodesResponse & { already_installed?: boolean; error?: { message?: string } }
    >(r);
    if (!parsed.ok || !parsed.data) {
      const errMsg = parsed.data?.error?.message || `HTTP ${parsed.status}`;
      store.nodeLastError = errMsg;
      toast(t("nodes.installCoreFail", { msg: errMsg }), "err", 5500);
      return null;
    }
    store.proxyNodes = parsed.data;
    return parsed.data;
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    store.nodeLastError = msg;
    if (msg !== "unauthorized") toast(t("nodes.installCoreFail", { msg }), "err", 5500);
    return null;
  } finally {
    store.nodeBusy = false;
  }
}

export async function runErrorRecovery(action: ErrorRecoveryAction): Promise<void> {
  if (!action) return;
  if (action === "retry_with_wait") {
    await runGpuAction("start", { waitGpuOverride: true });
    return;
  }
  if (action === "switch_direct") {
    const prevErr = store.status?.last_error || null;
    const ok = await selectProxyNode("");
    if (ok) {
      store.dismissedErrorKey = prevErr;
      await fetchFreshStatus();
    }
    return;
  }
  if (action === "switch_alloc_auto") {
    if (!store.savedConfig || store.savingConfig) return;
    store.savingConfig = true;
    try {
      const postSwitch = async (baseCfg: ConsoleConfig, expectedRev?: number) => {
        const nextCfg = deepClone(baseCfg);
        nextCfg.colab.alloc_backend = "auto";
        const r = await apiFetch("/_control/config", {
          method: "POST",
          body: JSON.stringify({
            config: nextCfg,
            expected_rev: expectedRev && expectedRev > 0 ? expectedRev : undefined,
          }),
        });
        return readJsonSafe<{
          config: ConsoleConfig;
          toml: string;
          config_rev?: number;
          error?: { message?: string };
        }>(r);
      };
      let parsed = await postSwitch(store.savedConfig, store.configRev > 0 ? store.configRev : undefined);
      let hadRemoteConflict = false;
      if (parsed.status === 409 && parsed.data?.config) {
        hadRemoteConflict = true;
        parsed = await postSwitch(parsed.data.config, parsed.data.config_rev);
      }
      if (!parsed.ok || !parsed.data) {
        toast(t("store.switchAllocFail", { msg: parsed.data?.error?.message || `HTTP ${parsed.status}` }), "err", 5000);
        return;
      }
      const rawTomlDirty = Boolean(store.rawToml) && store.rawTomlText !== store.rawToml;
      const formDirty = hasUnsavedChanges(false);
      store.savedConfig = deepClone(parsed.data.config);
      if (store.draftConfig) {
        if (!formDirty && hadRemoteConflict) store.draftConfig = deepClone(parsed.data.config);
        else store.draftConfig.colab.alloc_backend = "auto";
      }
      if (typeof parsed.data.toml === "string") {
        store.rawToml = parsed.data.toml;
        if (!rawTomlDirty) store.rawTomlText = parsed.data.toml;
      }
      if (typeof parsed.data.config_rev === "number") store.configRev = parsed.data.config_rev;
      if (rawTomlDirty || (hadRemoteConflict && formDirty)) {
        store.remoteConfigStale = true;
      } else if (!formDirty) {
        store.remoteConfigStale = false;
      }
      toast(t("store.switchAllocOk"), "ok", 4000);
      await fetchFreshStatus();
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      if (msg !== "unauthorized") toast(t("store.switchAllocFail", { msg }), "err", 5000);
    } finally {
      store.savingConfig = false;
    }
  }
}
