import { locale, t, type MessageKey } from "../i18n";
import type {
  BootStep,
  ConfigMeta,
  ConsoleConfig,
  ErrorRecoveryAction,
  LastErrorInfo,
  LastStopInfo,
  PackMeta,
  ScenarioCardItem,
  ServerStatus,
} from "../types/console";

export const DEFAULT_G4_RATE = 12.35;

export const CLIENT_API_TYPES: Record<string, string> = {
  dsh: "chat-completions",
  claude: "anthropic-messages",
  codex: "responses",
  opencode: "chat-completions",
  openai: "chat-completions",
};

const STEP_KEY_MAP: Record<string, MessageKey> = {
  allocated: "step.allocated",
  stage0: "step.stage0",
  plan: "step.plan",
  patch: "step.patch",
  engram_tail: "step.engram_tail",
  model: "step.model",
  flash_stage: "step.flash_stage",
  build: "step.build",
  abliterate: "step.abliterate",
  engram_meta: "step.engram_meta",
  wave1: "step.wave1",
  loaded: "step.loaded",
  pinned: "step.pinned",
  engram_finalize: "step.engram_finalize",
  engram: "step.engram",
  engram_delta: "step.engram_delta",
  warm: "step.warm",
};

export function formatStepLabel(step: BootStep): string {
  if (step.key === "allocated" && /via MCP/i.test(step.label || "")) {
    return t("step.allocatedMcp");
  }
  const msgKey = STEP_KEY_MAP[step.key];
  return msgKey ? t(msgKey) : step.label;
}

interface PackUiDefault {
  featured?: boolean;
  order?: number;
  title?: string;
  code?: string;
  eta?: string;
  speed?: string;
  metric?: string;
  desc?: string;
  label?: string;
}

function getPackUiDefault(quant: string): PackUiDefault {
  if (quant === "ud-iq1_m") {
    return {
      featured: true,
      order: 30,
      title: t("pack.ud_iq1_m.title"),
      code: "UD-IQ1_M",
      eta: t("pack.ud_iq1_m.eta"),
      speed: "~160 tok/s",
      metric: t("pack.ud_iq1_m.metric"),
      desc: t("pack.ud_iq1_m.desc"),
    };
  }
  if (quant === "stq-1.75") {
    return {
      featured: true,
      order: 25,
      title: t("pack.stq_175.title"),
      code: "STQ-1.75",
      eta: t("pack.stq_175.eta"),
      speed: "~160 tok/s",
      metric: t("pack.stq_175.metric"),
      desc: t("pack.stq_175.desc"),
      label: t("pack.stq_175.label"),
    };
  }
  if (quant === "ud-iq2_xxs") {
    return {
      featured: false,
      order: 60,
      title: t("pack.ud_iq2_xxs.title"),
      code: "UD-IQ2_XXS",
      label: t("pack.ud_iq2_xxs.label"),
      eta: t("pack.ud_iq2_xxs.eta"),
    };
  }
  if (quant === "1017-ud-iq1_m") {
    return {
      featured: false,
      order: 70,
      title: t("pack.1017_ud_iq1_m.title"),
      code: "1017-UD-IQ1_M",
      label: t("pack.1017_ud_iq1_m.label"),
      eta: t("pack.1017_ud_iq1_m.eta"),
    };
  }
  if (quant === "mxfp4") {
    return {
      featured: true,
      order: 10,
      title: t("pack.mxfp4.title"),
      code: "MXFP4 · 422B",
      eta: t("pack.mxfp4.eta"),
      speed: "~119.3 tok/s",
      metric: t("pack.mxfp4.metric"),
      desc: t("pack.mxfp4.desc"),
      label: t("pack.mxfp4.label"),
    };
  }
  return {};
}

export const FALLBACK_PACKS: PackMeta[] = [
  {
    quant: "stq-1.75",
    family: "deepseek41",
    model_alias: "DeepSeek-V4.1-Flash-1214-STQ-1.75",
    size_gb: 300,
    kld: 0.0735,
    top1: 93.11,
    estimated_speed_tok_s: 160.0,
    boot_eta: "~2.8 min",
    source: "upstream",
    ui: {},
  },
  {
    quant: "ud-iq1_m",
    family: "deepseek41",
    model_alias: "DeepSeek-V4.1-Flash-1214-UD-IQ1_M",
    size_gb: 260,
    estimated_speed_tok_s: 160.4,
    boot_eta: "~1.5-2 min",
    source: "upstream",
    ui: {},
  },
  {
    quant: "ud-iq2_xxs",
    family: "deepseek41",
    model_alias: "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS",
    size_gb: 285,
    estimated_speed_tok_s: 141.0,
    boot_eta: "~2-3 min",
    source: "upstream",
    ui: {},
  },
  {
    quant: "1017-ud-iq1_m",
    family: "deepseek41",
    model_alias: "DeepSeek-V4.1-Flash-1017-UD-IQ1_M",
    size_gb: 260,
    estimated_speed_tok_s: 160.4,
    boot_eta: "~1.5-2 min",
    source: "upstream",
    ui: {},
  },
  {
    quant: "mxfp4",
    family: "mistral5-flash",
    model_alias: "Mistral-5-Flash-Preview-MXFP4",
    size_gb: 228,
    estimated_speed_tok_s: 119.3,
    boot_eta: "~10-15 min",
    source: "upstream",
    ui: {},
  },
];

export const DEFAULT_CONFIG_META: ConfigMeta = {
  profiles: {
    exact: { max_running: 0, routing_mode: "exact", vram_reserve_mib: 450 },
    solo: { max_running: 1, routing_mode: "exact", vram_reserve_mib: 400 },
    balanced: { max_running: 0, routing_mode: "balanced", vram_reserve_mib: 450 },
  },
  models: ["deepseek41", "mistral5-flash"],
  deepseek_quants: ["stq-1.75", "ud-iq1_m", "ud-iq2_xxs", "1017-ud-iq1_m", "custom"],
  mistral5_quants: ["mxfp4", "custom"],
  packs: FALLBACK_PACKS,
  alloc_backends: ["auto", "mcp", "cli"],
  hot_fields: [
    "basalt.effort",
    "colab.alloc_backend",
    "colab.idle_min",
    "colab.max_hours",
    "colab.mcp_quota_project",
    "colab.orphan_boot_s",
    "colab.wait_gpu",
    "colab.wait_gpu_min",
    "proxy.strict_model",
  ],
};

export function isMistralModel(modelFamily?: string | null): boolean {
  return String(modelFamily || "").toLowerCase() === "mistral5-flash";
}

export function mmss(s: number | null | undefined): string {
  const n = Math.max(0, Math.floor(Number(s) || 0));
  const h = Math.floor(n / 3600);
  const m = Math.floor((n % 3600) / 60);
  const sec = n % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`;
  return `${m}:${String(sec).padStart(2, "0")}`;
}

export function formatCtx(n: number | null | undefined): string {
  const v = Number(n) || 0;
  if (v >= 1048576) return (v / 1048576).toFixed(v % 1048576 === 0 ? 0 : 1) + "M";
  if (v >= 1024) return Math.round(v / 1024) + "K";
  return String(v);
}

export function maskApiKey(k?: string | null): string {
  if (!k) return "—";
  if (k.length <= 16) return "•".repeat(Math.max(8, k.length));
  return `${k.slice(0, 10)}••••••••••••`;
}

export function formatModelFamily(modelFamily?: string | null): string {
  return isMistralModel(modelFamily) ? "Mistral 5 Flash" : "DeepSeek-V4.1";
}

export function formatAllocBackend(backend?: string | null, mcpRuntimeName?: string | null): string {
  const b = String(backend || "auto").toLowerCase();
  if (mcpRuntimeName) return t("alloc.mcpActive");
  if (b === "mcp") return t("alloc.mcp");
  if (b === "cli") return t("alloc.cli");
  return t("alloc.auto");
}

export function formatUncensor(raw?: string | null, _modelFamily?: string | null): string {
  if (!raw) return "—";
  if (raw === "original") return t("common.original");
  if (raw === "uncensored") return t("common.enabled");
  return raw.replace(/^uncensored/i, t("common.enabled"));
}

export function formatUncensorSummary(raw?: string | null, _modelFamily?: string | null): string {
  if (!raw) return "—";
  if (raw === "original") return t("common.original");
  if (raw === "uncensored") return t("common.uncensored");
  return raw.replace(/^uncensored/i, t("common.uncensored"));
}

export function formatPresetSource(src?: string, file?: string): string {
  if (src === "user") return file ? t("presetSrc.userFile", { file }) : t("presetSrc.user");
  if (src === "builtin") return file ? t("presetSrc.builtinFile", { file }) : t("presetSrc.builtin");
  return t("presetSrc.upstream");
}

export function buildScenarioItem(pack: PackMeta): ScenarioCardItem {
  const def = getPackUiDefault(pack.quant);
  const ui = pack.ui || {};
  const isBuiltinKnown = pack.source === "builtin" && Boolean(def.title);
  const preferDef = isBuiltinKnown && locale.value === "zh-CN";
  const sizeTxt = pack.size_gb ? `${pack.size_gb} GB` : "";
  const speedNum = pack.estimated_speed_tok_s || 0;
  const speedTxt =
    ui.speed ||
    def.speed ||
    (speedNum ? `~${Number(speedNum).toFixed(speedNum % 1 === 0 ? 0 : 1)} tok/s` : t("pack.fallbackSpeed"));
  const metricParts: string[] = [];
  if (pack.kld != null) metricParts.push(`KLD ${pack.kld}`);
  if (pack.top1 != null) metricParts.push(`Top-1 ${pack.top1}%`);
  if (sizeTxt && metricParts.length < 2) metricParts.push(sizeTxt);
  const isFeatured =
    ui.featured !== undefined
      ? Boolean(ui.featured)
      : def.featured !== undefined
        ? Boolean(def.featured)
        : pack.source === "user";
  const defaultOrder = pack.source === "user" ? 50 : 80;
  const title = (preferDef ? def.title : ui.title || def.title) || pack.model_alias || pack.quant;
  const eta = (preferDef ? def.eta : ui.eta || def.eta) || pack.boot_eta || t("pack.fallbackEta");
  const metric =
    (preferDef ? def.metric : ui.metric || def.metric) ||
    metricParts.join(" · ") ||
    (pack.source === "user" ? t("pack.fallbackUserMetric") : t("pack.fallbackMetric"));
  const desc = (preferDef ? def.desc : ui.desc || def.desc) || pack.description || pack.url || "";
  return {
    model: pack.family || "deepseek41",
    quant: pack.quant,
    source: pack.source || "upstream",
    sourceFile: pack.source_file || "",
    featured: isFeatured,
    order: typeof ui.order === "number" ? ui.order : typeof def.order === "number" ? def.order : defaultOrder,
    title,
    code: ui.code || def.code || pack.quant.toUpperCase(),
    eta,
    speed: speedTxt,
    metric,
    desc,
    label:
      def.label ||
      `${pack.quant} (${title}${sizeTxt ? " · " + sizeTxt : ""})`,
    raw: pack,
  };
}

export function getFamilyScenarios(packs: PackMeta[], modelFamily: string): ScenarioCardItem[] {
  const fam = isMistralModel(modelFamily) ? "mistral5-flash" : "deepseek41";
  const items = packs
    .filter((p) => (p.family || "deepseek41") === fam)
    .map(buildScenarioItem)
    .filter((x) => x.featured)
    .sort((a, b) => a.order - b.order || a.quant.localeCompare(b.quant));
  if (fam === "mistral5-flash") {
    items.push({
      model: "mistral5-flash",
      quant: "custom",
      source: "upstream",
      sourceFile: "",
      featured: true,
      order: 999,
      title: t("pack.customM5.title"),
      code: "Custom URL",
      eta: t("pack.customM5.eta"),
      speed: t("pack.customM5.speed"),
      metric: t("pack.customM5.metric"),
      desc: t("pack.customM5.desc"),
      label: t("pack.customLabel"),
    });
  }
  return items;
}

export function getFamilyExtraQuants(packs: PackMeta[], modelFamily: string): Array<{ quant: string; label: string }> {
  const fam = isMistralModel(modelFamily) ? "mistral5-flash" : "deepseek41";
  const list = packs
    .filter((p) => (p.family || "deepseek41") === fam)
    .map(buildScenarioItem)
    .filter((x) => !x.featured || fam === "mistral5-flash")
    .sort((a, b) => a.order - b.order || a.quant.localeCompare(b.quant))
    .map((x) => ({ quant: x.quant, label: x.label }));
  list.push({ quant: "custom", label: t("pack.customLabel") });
  return list;
}

export function findScenarioMeta(packs: PackMeta[], modelFamily: string, quant: string): ScenarioCardItem | null {
  const fam = isMistralModel(modelFamily) ? "mistral5-flash" : "deepseek41";
  const found =
    packs.find((p) => p.quant === quant && (p.family || "deepseek41") === fam) ||
    packs.find((p) => p.quant === quant);
  if (found) return buildScenarioItem(found);
  return getFamilyScenarios(packs, modelFamily).find((x) => x.quant === quant) || null;
}

export function flattenConfig(cfg: ConsoleConfig | null): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (!cfg) return out;
  for (const [sec, val] of Object.entries(cfg)) {
    if (val && typeof val === "object" && !Array.isArray(val)) {
      for (const [k, v] of Object.entries(val as Record<string, unknown>)) {
        if (v && typeof v === "object" && !Array.isArray(v)) {
          for (const [sk, sv] of Object.entries(v as Record<string, unknown>)) {
            out[`${sec}.${k}.${sk}`] = sv;
          }
        } else {
          out[`${sec}.${k}`] = v;
        }
      }
    }
  }
  return out;
}

export function computeConfigDiff(
  saved: ConsoleConfig | null,
  draft: ConsoleConfig | null,
  hotFieldsSet: Set<string>
): { hot: string[]; cold: string[] } {
  if (!saved || !draft) return { hot: [], cold: [] };
  const a = flattenConfig(saved);
  const b = flattenConfig(draft);
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  const hot: string[] = [];
  const cold: string[] = [];
  for (const k of keys) {
    if (JSON.stringify(a[k] ?? null) !== JSON.stringify(b[k] ?? null)) {
      if (hotFieldsSet.has(k)) hot.push(k);
      else cold.push(k);
    }
  }
  return { hot, cold };
}

export interface AllocStageInfo {
  isWaiting: boolean;
  via: string;
  attempt: number;
  elapsed: string;
  cap: string;
  cooldown: boolean;
  retryIn: number;
}

export function parseAllocStage(stage?: string | null): AllocStageInfo | null {
  if (!stage) return null;
  const m = String(stage).match(
    /waiting for G4 GPU(?:\s+via\s+(MCP|CLI))?\s*\(attempt (\d+), elapsed ([^,)]+?)(?: \/ ([^,)]+))?(, cooldown)?, retry in (\d+)s\)/i
  );
  if (!m) return null;
  return {
    isWaiting: true,
    via: m[1] ? m[1].toUpperCase() : "",
    attempt: Number(m[2]) || 1,
    elapsed: m[3].trim(),
    cap: m[4] ? m[4].trim() : "",
    cooldown: Boolean(m[5]),
    retryIn: Number(m[6]) || 1,
  };
}

export function isPreAlloc(st?: ServerStatus | null): boolean {
  const steps = Array.isArray(st?.steps) ? st.steps : [];
  const hasRan = st?.ran !== null && st?.ran !== undefined;
  return steps.length === 0 && !hasRan;
}

export function formatStage(stage?: string | null, steps?: BootStep[]): string {
  const raw = String(stage || "").trim();
  const alloc = parseAllocStage(raw);
  if (alloc) {
    return t("stage.waiting", {
      via: alloc.via ? t("stage.viaPart", { via: alloc.via }) : "",
      attempt: alloc.attempt,
      elapsed: alloc.elapsed,
      cap: alloc.cap ? t("stage.capPart", { cap: alloc.cap }) : "",
      cool: alloc.cooldown ? t("stage.cooldownPart") : "",
      retryIn: alloc.retryIn,
    });
  }
  const low = raw.toLowerCase();
  if (!raw) {
    return steps && steps.length > 0 ? t("stage.initService") : t("stage.requestingFree");
  }
  if (low === "allocating a g4 gpu") return t("stage.allocatingFree");
  if (low === "uploading the boot files") return t("stage.uploading");
  if (low === "downloading the model and preparing basalt") return t("stage.downloadingAndPreparing");
  if (low === "downloading the model") return t("stage.downloadingModel");
  if (low === "preparing basalt") return t("stage.preparingBasalt");
  if (low === "loading the model onto gpu + ram") return t("stage.loadingGpuRam");
  if (low === "reclaiming backbone storage") return t("stage.reclaimingBackbone");
  if (low === "loading the engram table") return t("stage.loadingEngram");
  if (low === "warming up") return t("stage.warmingUp");
  if (low === "opening the endpoint") return t("stage.openingEndpoint");
  return raw;
}

export function formatStopReason(reason?: string | null): string {
  const r = String(reason || "").trim();
  if (!r) return "—";
  const low = r.toLowerCase();
  const idleM = low.match(/^idle\s+([\d.]+)\s*min$/);
  if (idleM) return t("stopReason.idleMin", { min: idleM[1] });
  if (low === "idle" || low === "idle stop") return t("stopReason.idle");
  const hardM = low.match(/^hard stop after\s+([\d.]+)\s*h$/);
  if (hardM) return t("stopReason.hardHours", { hours: hardM[1] });
  if (low.includes("hard stop") || low.includes("max_hours")) return t("stopReason.hardCap");
  if (low === "down" || low === "manual" || low === "manual down" || low === "user") return t("stopReason.manual");
  if (low === "restart") return t("stopReason.restart");
  if (low === "start failed") return t("stopReason.startFailed");
  if (low === "proxy exit") return t("stopReason.proxyExit");
  if (low === "all waiting clients disconnected") return t("stopReason.clientsDisconnected");
  if (low === "session gone") return t("stopReason.sessionGone");
  if (low === "tunnel repair failed" || low.startsWith("tunnel failed")) return t("stopReason.tunnelFailed");
  if (low === "retrying the stop") return t("stopReason.retryingStop");
  if (low.includes("tunnel created")) return t("stopReason.tunnelCreated");
  return r;
}

export interface FormattedError {
  tone: "danger" | "warn" | "info";
  title: string;
  detail: string;
  summary: string;
  showLogBtn: boolean;
  recoveryAction?: ErrorRecoveryAction;
  recoveryLabel?: string;
}

const COLD_FIELD_KEY_MAP: Record<string, MessageKey> = {
  "basalt.model": "coldField.basalt.model",
  "basalt.quant": "coldField.basalt.quant",
  "basalt.pack_url": "coldField.basalt.pack_url",
  "basalt.model_alias": "coldField.basalt.model_alias",
  "basalt.ref": "coldField.basalt.ref",
  "basalt.uncensor": "coldField.basalt.uncensor",
  "basalt.uncensor_scale": "coldField.basalt.uncensor_scale",
  "basalt.max_context": "coldField.basalt.max_context",
  "basalt.kv": "coldField.basalt.kv",
  "basalt.kv_resident": "coldField.basalt.kv_resident",
  "basalt.vision": "coldField.basalt.vision",
  "basalt.max_running": "coldField.basalt.max_running",
  "basalt.routing_mode": "coldField.basalt.routing_mode",
  "basalt.answer_room": "coldField.basalt.answer_room",
  "basalt.vram_reserve_mib": "coldField.basalt.vram_reserve_mib",
  "basalt.spec": "coldField.basalt.spec",
  "basalt.draft_experts": "coldField.basalt.draft_experts",
  "basalt.workers": "coldField.basalt.workers",
  "basalt.pool_workers": "coldField.basalt.pool_workers",
  "basalt.engram_cache_mib": "coldField.basalt.engram_cache_mib",
  "basalt.conv_cache_mib": "coldField.basalt.conv_cache_mib",
  "basalt.resident_budget_gib": "coldField.basalt.resident_budget_gib",
};

export function formatColdFields(fields?: string[] | null): string {
  if (!Array.isArray(fields) || fields.length === 0) return t("coldField.default");
  const labels: string[] = [];
  for (const f of fields) {
    const key = COLD_FIELD_KEY_MAP[f];
    const lbl = key ? t(key) : f.startsWith("basalt.sampling.") ? t("coldField.sampling") : f;
    if (!labels.includes(lbl)) labels.push(lbl);
  }
  const sep = locale.value === "zh-CN" ? "\u3001" : ", ";
  if (labels.length <= 3) return labels.join(sep);
  return t("coldField.more", { head: labels.slice(0, 3).join(sep), count: labels.length });
}

function channelLabel(ch?: string): string {
  if (ch === "mcp") return "Colab MCP";
  if (ch === "cli") return "Colab CLI";
  return "Colab";
}

export function shortNodeName(name?: string): string {
  const n = String(name || "").trim();
  const low = n.toLowerCase();
  if (!n || low === "direct" || low.startsWith("direct ") || low.startsWith("direct(") || n.startsWith("\u76f4\u8fde")) {
    return t("common.direct");
  }
  return n;
}

const VM_SUBKIND_KEYS: Record<string, MessageKey> = {
  download: "err.vm.download",
  patch: "err.vm.patch",
  build: "err.vm.build",
  disk_stall: "err.vm.disk_stall",
  disk_full: "err.vm.disk_full",
  oom: "err.vm.oom",
  engine: "err.vm.engine",
};

export function formatError(
  raw?: string | null,
  lastStop?: LastStopInfo | null,
  info?: LastErrorInfo | null
): FormattedError | null {
  const text = String(raw || "").trim();
  if (!text) return null;

  if (info && info.kind && info.kind !== "unknown") {
    const nodeName = shortNodeName(info.exit_node);
    const ch = channelLabel(info.channel);
    const att = Number(info.attempts || 0);
    const avgS = typeof info.avg_attempt_s === "number" ? Math.round(info.avg_attempt_s) : null;
    const lastS = typeof info.last_attempt_s === "number" ? info.last_attempt_s : null;
    const balPart = typeof info.balance_cu === "number" ? t("err.balPart", { bal: info.balance_cu.toFixed(1) }) : "";

    if (info.kind === "regional_stockout") {
      let waitPart = t("err.stockoutWaitNone", { ch });
      if (att > 0 && avgS !== null) {
        waitPart = t("err.stockoutWaitAvg", { ch, att, avgS });
      } else if (att > 0) {
        waitPart = t("err.stockoutWaitAtt", { ch, att });
      }
      const stopWhy = info.wait_gpu
        ? t("err.stockoutStopWait", {
            cap: info.wait_gpu_min ? t("err.stockoutStopCap", { min: info.wait_gpu_min }) : "",
          })
        : t("err.stockoutStopNoWait");
      return {
        tone: "danger",
        title: t("err.stockoutTitle", { node: nodeName }),
        detail: t("err.stockoutDetail", { node: nodeName, waitPart, balPart, stopWhy }),
        summary: t("err.stockoutSummary", { node: nodeName }),
        showLogBtn: true,
        recoveryAction: info.recovery_action === "retry_with_wait" ? "retry_with_wait" : "",
        recoveryLabel: info.recovery_action === "retry_with_wait" ? t("err.ctaRetryWait") : "",
      };
    }

    if (info.kind === "concurrency_conflict") {
      const sessions = Array.isArray(info.active_sessions) ? info.active_sessions : [];
      const sep = locale.value === "zh-CN" ? "\u3001" : ", ";
      const sessText = sessions.length
        ? ` (${sessions.slice(0, 3).join(sep)}${sessions.length > 3 ? "…" : ""})`
        : "";
      return {
        tone: "danger",
        title: t("err.concTitle"),
        detail: t("err.concDetail", { count: sessions.length || "1+", sess: sessText }),
        summary: t("err.concSummary"),
        showLogBtn: true,
      };
    }

    if (info.kind === "precondition_fast_reject") {
      let dtText = t("err.fastRejectDtShort");
      if (lastS !== null) dtText = `${lastS}s`;
      else if (avgS !== null) dtText = `${avgS}s`;
      const sessNote = info.active_sessions_checked ? t("err.fastRejectNoSess") : "";
      return {
        tone: "danger",
        title: t("err.fastRejectTitle"),
        detail: t("err.fastRejectDetail", {
          node: nodeName,
          dt: dtText,
          ch,
          sessNote,
          balPart,
          raw: info.raw || text.slice(0, 180),
        }),
        summary: t("err.fastRejectSummary"),
        showLogBtn: true,
      };
    }

    if (info.kind === "proxy_node_error") {
      if (info.switched_to_direct) {
        return {
          tone: "info",
          title: t("err.proxySwitchedTitle", { node: nodeName }),
          detail: t("err.proxySwitchedDetail"),
          summary: t("err.proxySwitchedSummary"),
          showLogBtn: true,
        };
      }
      const errStr = String(info.exit_node_error || "").trim();
      const rawStr = String(info.raw || "").trim();
      const isPreflightRaw = /^proxy node (?:error|not ready)\b/i.test(rawStr);
      let preflightReason = "";
      if (isPreflightRaw) {
        const expectedNode = String(info.exit_node || "").trim();
        if (expectedNode) {
          const lowerRaw = rawStr.toLowerCase();
          for (const prefix of [
            `proxy node error (${expectedNode}):`,
            `proxy node not ready (${expectedNode}):`,
          ]) {
            if (lowerRaw.startsWith(prefix.toLowerCase())) {
              preflightReason = rawStr.slice(prefix.length).trim();
              break;
            }
          }
        }
        if (!preflightReason) {
          preflightReason = rawStr.replace(/^proxy node (?:error|not ready)(?:\s*\([^)]*\))?:\s*/i, "").trim();
        }
      }
      let errPart = "";
      if (errStr) {
        errPart = t("err.proxyNodeErrPrefix", { err: errStr });
      } else if (preflightReason) {
        let reasonText = preflightReason;
        if (/proxy core is still (?:preparing|installing)/i.test(preflightReason)) {
          reasonText = t("err.proxyCorePreparing");
        } else if (/local vless proxy process is not running/i.test(preflightReason)) {
          reasonText = t("err.proxyVlessStopped");
        }
        errPart = locale.value === "zh-CN" ? `${reasonText}\u3002` : `${reasonText}. `;
      }
      const dupRaw = !rawStr || (errStr && rawStr.includes(errStr)) || isPreflightRaw;
      const rawPart = dupRaw ? "" : t("err.rawPrefix", { raw: rawStr });
      return {
        tone: "danger",
        title: t("err.proxyTitle", { node: nodeName }),
        detail: t("err.proxyDetail", { errPart, rawPart }),
        summary: t("err.proxySummary", { node: nodeName }),
        showLogBtn: true,
        recoveryAction: info.recovery_action === "switch_direct" ? "switch_direct" : "",
        recoveryLabel: info.recovery_action === "switch_direct" ? t("err.ctaSwitchDirect") : "",
      };
    }

    if (info.kind === "mcp_unavailable") {
      const canSwitch = info.recovery_action === "switch_alloc_auto";
      return {
        tone: "danger",
        title: t("err.mcpUnavailTitle"),
        detail:
          (canSwitch ? t("err.mcpUnavailCanSwitch") : t("err.mcpUnavailNoSwitch")) +
          t("err.rawPrefix", { raw: info.raw || text.slice(0, 200) }),
        summary: canSwitch ? t("err.mcpUnavailSummarySwitch") : t("err.mcpUnavailSummary"),
        showLogBtn: true,
        recoveryAction: canSwitch ? "switch_alloc_auto" : "",
        recoveryLabel: canSwitch ? t("err.ctaSwitchAuto") : "",
      };
    }

    if (info.kind === "vm_boot_failed") {
      const safeRaw = String(info.raw || text).trim();
      const sub = safeRaw.replace(/^.*boot failed on VM:\s*/i, "").trim() || safeRaw;
      const title = t(VM_SUBKIND_KEYS[info.vm_subkind || "engine"] || "err.vm.engine");
      return {
        tone: "danger",
        title,
        detail: sub,
        summary: `${title}: ${sub}`,
        showLogBtn: true,
      };
    }

    if (info.kind === "precondition_unknown") {
      const canRetry = info.recovery_action === "retry_with_wait";
      return {
        tone: "danger",
        title: t("err.precondUnkTitle", { node: nodeName }),
        detail: t("err.precondUnkDetail", {
          node: nodeName,
          ch,
          balPart,
          raw: info.raw || text.slice(0, 180),
        }),
        summary: t("err.precondUnkSummary", { node: nodeName }),
        showLogBtn: true,
        recoveryAction: canRetry ? "retry_with_wait" : "",
        recoveryLabel: canRetry ? t("err.ctaRetryWait") : "",
      };
    }
  }

  if (/start cancelled/i.test(text)) {
    const rm = text.match(/start cancelled\s*\(([^)]+)\)/i);
    const rawReason = rm ? rm[1].trim() : "";
    const isManual = !rawReason || /^(down|manual|manual down|user)$/i.test(rawReason);
    const billedCu = lastStop && lastStop.cu != null ? Number(lastStop.cu) : 0;
    const billedRan = lastStop && lastStop.ran != null ? Number(lastStop.ran) : 0;
    const wasBilled = billedCu > 0 || billedRan > 0;
    const title = isManual
      ? t("err.cancelManualTitle")
      : t("err.cancelReasonTitle", { reason: formatStopReason(rawReason) });
    const detail = wasBilled
      ? t("err.cancelBilledDetail", { ran: mmss(billedRan), cu: billedCu.toFixed(2) })
      : t("err.cancelFreeDetail");
    return {
      tone: isManual && !wasBilled ? "info" : "warn",
      title,
      detail,
      summary: wasBilled
        ? t("err.cancelBilledSummary", { title, ran: mmss(billedRan), cu: billedCu.toFixed(2) })
        : t("err.cancelFreeSummary", { title }),
      showLogBtn: !isManual,
    };
  }
  if (/boot failed on VM:/i.test(text)) {
    const sub = text.replace(/^.*boot failed on VM:\s*/i, "");
    const title = t("err.vm.engine");
    return { tone: "danger", title, detail: sub || text, summary: `${title}: ${sub || text}`, showLogBtn: true };
  }
  if (/boot did not finish/i.test(text)) {
    return {
      tone: "danger",
      title: t("err.bootTimeoutTitle"),
      detail: t("err.bootTimeoutDetail"),
      summary: t("err.bootTimeoutSummary"),
      showLogBtn: true,
    };
  }
  if (/tunnel kept failing|VM disappeared/i.test(text)) {
    return {
      tone: "danger",
      title: t("err.tunnelLostTitle"),
      detail: t("err.tunnelLostDetail"),
      summary: t("err.tunnelLostSummary"),
      showLogBtn: true,
    };
  }
  if (/CLI takeover check failed after MCP allocation/i.test(text)) {
    return {
      tone: "danger",
      title: t("err.takeoverTitle"),
      detail: t("err.takeoverDetail", { raw: text.slice(0, 220) }),
      summary: t("err.takeoverSummary"),
      showLogBtn: true,
    };
  }
  if (/MCP allocation unavailable|MCP allocation rejected/i.test(text)) {
    return {
      tone: "danger",
      title: t("err.mcpUnavailTitle"),
      detail: t("err.mcpFallbackDetail", { raw: text.slice(0, 220) }),
      summary: t("err.mcpUnavailSummarySwitch"),
      showLogBtn: true,
    };
  }
  if (/stop in progress/i.test(text)) {
    return {
      tone: "warn",
      title: t("err.stopInProgressTitle"),
      detail: t("err.stopInProgressDetail"),
      summary: t("err.stopInProgressSummary"),
      showLogBtn: false,
    };
  }
  if (/below min_balance/i.test(text)) {
    return {
      tone: "danger",
      title: t("err.lowBalTitle"),
      detail: t("err.lowBalDetail", { text }),
      summary: t("err.lowBalSummary"),
      showLogBtn: false,
    };
  }
  if (/orphan runtime|unexpected runtime/i.test(text)) {
    return {
      tone: "danger",
      title: t("err.orphanTitle"),
      detail: t("err.orphanDetail", { text }),
      summary: t("err.orphanSummary"),
      showLogBtn: true,
    };
  }

  const hasAllocWrapper = /^no G4 GPU from Colab(?:\s+MCP)?[^:]*:\s*/i.test(text);
  const brief = hasAllocWrapper ? text.replace(/^no G4 GPU from Colab(?:\s+MCP)?[^:]*:\s*/i, "").trim() : text;
  const briefClip = brief.slice(0, 220);

  if (
    /cannot read your balance|login expired|not logged in|\boauth\b|unauthenticated|unauthorized|forbidden|HTTP 40[13]|\b40[13]\b/i.test(
      brief
    )
  ) {
    return {
      tone: "danger",
      title: t("err.authTitle"),
      detail: t("err.authDetail", { raw: briefClip }),
      summary: t("err.authSummary"),
      showLogBtn: true,
    };
  }
  if (/HTTP 429|\b429\b|RESOURCE_EXHAUSTED|rate.?limit|too many requests/i.test(brief)) {
    return {
      tone: "danger",
      title: t("err.rateLimitTitle"),
      detail: t("err.rateLimitDetail", { raw: briefClip }),
      summary: t("err.rateLimitSummary"),
      showLogBtn: true,
    };
  }
  if (/FAILED_PRECONDITION|Precondition check failed|HTTP 412|\b412\b|precondition/i.test(brief)) {
    return {
      tone: "danger",
      title: t("err.precondFallbackTitle"),
      detail: t("err.precondFallbackDetail", { raw: briefClip }),
      summary: t("err.precondFallbackSummary"),
      showLogBtn: true,
    };
  }
  if (/DEADLINE_EXCEEDED/i.test(brief)) {
    return {
      tone: "danger",
      title: t("err.deadlineFallbackTitle"),
      detail: t("err.deadlineFallbackDetail", { raw: briefClip }),
      summary: t("err.deadlineFallbackSummary"),
      showLogBtn: true,
    };
  }
  if (/insufficient.*compute|no compute units|allocation refused/i.test(brief)) {
    return {
      tone: "danger",
      title: t("err.noCuTitle"),
      detail: t("err.noCuDetail", { raw: briefClip }),
      summary: t("err.noCuSummary"),
      showLogBtn: true,
    };
  }
  if (/HTTP 503|\b503\b/i.test(brief)) {
    return {
      tone: "danger",
      title: t("err.http503Title"),
      detail: t("err.http503Detail", { raw: briefClip }),
      summary: t("err.http503Summary"),
      showLogBtn: true,
    };
  }
  if (hasAllocWrapper) {
    return {
      tone: "danger",
      title: t("err.allocGenericTitle"),
      detail: briefClip ? t("err.allocGenericDetail", { raw: briefClip }) : text,
      summary: t("err.allocGenericSummary"),
      showLogBtn: true,
    };
  }
  return {
    tone: "danger",
    title: t("err.genericTitle"),
    detail: text,
    summary: t("err.genericSummary", { text }),
    showLogBtn: true,
  };
}

export function stateLabel(st?: ServerStatus | null): { text: string; cls: "off" | "starting" | "stopping" | "ready" } {
  const raw = st?.state;
  if (!raw) return { text: t("state.unknown"), cls: "off" };
  if (raw === "off") return { text: t("state.off"), cls: "off" };
  if (raw === "starting") {
    const alloc = parseAllocStage(st?.stage);
    if (isPreAlloc(st)) return { text: alloc ? t("state.queueing") : t("state.allocating"), cls: "starting" };
    return { text: t("state.loading"), cls: "starting" };
  }
  if (raw === "stopping") return { text: t("state.stopping"), cls: "stopping" };
  if (raw.startsWith("ready")) {
    if (raw.includes("reconnecting")) return { text: t("state.reconnecting"), cls: "starting" };
    const active = Number(st?.active) || 0;
    return { text: active > 0 ? t("state.inferencing", { n: active }) : t("state.readyIdle"), cls: "ready" };
  }
  return { text: raw, cls: "off" };
}
