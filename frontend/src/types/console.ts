export type NavPage = "overview" | "config" | "clients" | "usage";
export type ToastKind = "ok" | "warn" | "err" | "info";
export type LogLevel = "all" | "warn" | "steps";
export type ProxyNodeTab = "list" | "add";

export interface ProxyNodeTestResult {
  ok: boolean;
  latency_ms?: number | null;
  geo_latency_ms?: number | null;
  ip?: string;
  country?: string;
  region?: string;
  city?: string;
  org?: string;
  colab_ok?: boolean;
  tested_at?: number;
  error?: string;
}

export interface ProxyCoreInfo {
  available: boolean;
  kind: "xray" | "sing-box" | null;
  path: string;
  version: string;
  installing?: boolean;
  install_error?: string;
}

export interface ProxyNodeItem {
  id: string;
  name: string;
  kind: "vless" | "http" | "https" | string;
  host: string;
  port: number;
  protocol_summary: string;
  masked_uri: string;
  created_at?: number;
  last_test?: ProxyNodeTestResult | null;
}

export interface ProxyNodeSummary {
  id: string;
  name: string;
  kind: "direct" | "vless" | "http" | "https" | string;
  host?: string;
  port?: number;
  protocol_summary?: string;
  running?: boolean;
  error?: string;
  core_available?: boolean;
  core_kind?: string | null;
  core_installing?: boolean;
  nodes_count?: number;
  last_test?: ProxyNodeTestResult | null;
}

export interface ProxyNodesResponse {
  active_id: string;
  active: ProxyNodeSummary;
  direct_last_test?: ProxyNodeTestResult | null;
  core: ProxyCoreInfo;
  nodes: ProxyNodeItem[];
  added_id?: string;
  warning?: string;
  test_id?: string;
  test?: ProxyNodeTestResult;
}

export interface BootStep {
  key: string;
  label: string;
  elapsed_s: number;
}

export interface LastStopInfo {
  reason?: string;
  cu?: number | null;
  ran?: number | null;
}

export type ErrorRecoveryAction = "retry_with_wait" | "switch_direct" | "switch_alloc_auto" | "";

export interface LastErrorInfo {
  kind: string;
  channel?: string;
  exit_node?: string;
  exit_node_id?: string;
  exit_node_error?: string;
  switched_to_direct?: boolean;
  attempts?: number;
  avg_attempt_s?: number | null;
  last_attempt_s?: number | null;
  balance_cu?: number | null;
  wait_gpu?: boolean;
  wait_gpu_min?: number;
  active_sessions?: string[];
  active_sessions_checked?: boolean;
  vm_subkind?: string;
  recovery_action?: ErrorRecoveryAction;
  raw?: string;
}

export interface AllocDiag {
  channel?: string;
  exit_node?: string;
  exit_node_id?: string;
  attempts_failed?: number;
  avg_attempt_s?: number | null;
  last_attempt_s?: number | null;
  last_kind?: string;
  balance_cu?: number | null;
  active_sessions?: string[];
}

export interface BasaltTelemetry {
  busy?: boolean;
  live_tok_s?: number | null;
  last_tok_s?: number | null;
  hit_rate?: number | null;
  pcie_share?: number | null;
}

export interface ServerStatus {
  state?: string;
  stage?: string;
  steps?: BootStep[];
  model?: string;
  model_family?: string;
  quant?: string;
  effort?: string;
  uncensor?: string;
  vision?: string;
  max_context?: number;
  alloc_backend?: string;
  mcp_runtime_name?: string;
  mcp_quota_project?: string;
  basalt_ref?: string;
  g4_cu_per_hour?: number;
  active?: number;
  served?: number;
  idle_s?: number;
  idle_stop_min?: number;
  max_hours?: number;
  wait_gpu_min?: number;
  ran?: number | null;
  cu?: number | null;
  last_error?: string;
  last_error_info?: LastErrorInfo | null;
  alloc_diag?: AllocDiag | null;
  last_stop?: LastStopInfo | null;
  config_restart_required?: boolean;
  pending_cold_fields?: string[];
  basalt?: BasaltTelemetry;
  proxy_node?: ProxyNodeSummary | null;
  config_rev?: number;
  nodes_rev?: number;
  restarting?: boolean;
}

export interface SamplingConfig {
  temperature: number | null;
  top_p: number | null;
  top_k: number | null;
  min_p: number | null;
  presence_penalty: number | null;
}

export interface ColabConfig {
  session: string;
  idle_min: number;
  max_hours: number;
  min_balance: number;
  wait_gpu: boolean;
  wait_gpu_min: number;
  orphan_boot_s: number;
  alloc_backend: string;
  mcp_quota_project: string;
}

export interface ProxyConfig {
  bind: string;
  port: number;
  strict_model: boolean;
}

export interface BasaltConfig {
  model: string;
  quant: string;
  pack_url: string;
  ref: string;
  model_alias: string;
  max_context: number;
  max_running: number;
  kv: string;
  kv_resident?: string;
  vision: string;
  spec: number;
  draft_experts: number;
  routing_mode: string;
  pool_workers: number;
  engram_cache_mib: number;
  conv_cache_mib: number;
  vram_reserve_mib: number;
  resident_budget_gib: number;
  answer_room: string;
  uncensor: boolean;
  uncensor_scale: number;
  effort: string;
  workers: number;
  sampling: SamplingConfig;
}

export interface ConsoleConfig {
  colab: ColabConfig;
  proxy: ProxyConfig;
  basalt: BasaltConfig;
}

export interface PackUiMeta {
  featured?: boolean;
  order?: number;
  title?: string;
  code?: string;
  mode?: string;
  eta?: string;
  speed?: string;
  metric?: string;
  desc?: string;
  badge?: string;
}

export interface PackMeta {
  quant: string;
  family?: string;
  url?: string;
  model_alias?: string;
  aliases?: string[];
  size_gb?: number;
  kld?: number | null;
  top1?: number | null;
  estimated_speed_tok_s?: number;
  boot_eta?: string;
  boot_timeout_s?: number;
  description?: string;
  abliteration_url?: string;
  abliteration_sha256?: string;
  ui?: PackUiMeta;
  source?: "upstream" | "builtin" | "user";
  source_file?: string;
}

export interface ConfigMeta {
  profiles: Record<string, { max_running: number; routing_mode: string; vram_reserve_mib: number }>;
  models: string[];
  quants?: string[];
  model_quants?: Record<string, string[]>;
  deepseek_quants?: string[];
  mistral5_quants?: string[];
  packs?: PackMeta[];
  alloc_backends: string[];
  hot_fields: string[];
}

export interface ScenarioCardItem {
  model: string;
  quant: string;
  source: string;
  sourceFile: string;
  featured: boolean;
  order: number;
  title: string;
  code: string;
  eta: string;
  speed: string;
  metric: string;
  desc: string;
  label: string;
  raw?: PackMeta;
}

export interface ClientEndpointInfo {
  base_url?: string;
  openai_base_url?: string;
  api_key?: string;
  model?: string;
  max_context?: number;
}

export interface ClientBundleItem {
  id: string;
  label: string;
  subtitle?: string;
  file_hint?: string;
  snippet?: string;
  env_sh?: string;
  env_ps?: string;
  notes?: string;
}

export interface ClientsResponse {
  endpoint?: ClientEndpointInfo;
  clients?: ClientBundleItem[];
}

export interface DailyUsage {
  date: string;
  cu: number;
  sessions?: number;
}

export interface RecentSession {
  started_at?: string;
  ran_s?: number;
  cu_est?: number;
  reason?: string;
  served?: number;
}

export interface UsageResponse {
  month_cu?: number;
  today_cu?: number;
  total_cu?: number;
  total_hours?: number;
  sessions_count?: number;
  daily?: DailyUsage[];
  recent?: RecentSession[];
}

export interface ToastItem {
  id: number;
  msg: string;
  kind: ToastKind;
  duration: number;
  closing: boolean;
  remaining: number;
  startedAt: number;
  paused: boolean;
  timer: ReturnType<typeof setTimeout> | null;
}

export interface ConfirmRequest {
  token: number;
  title: string;
  desc: string;
  okText: string;
  cancelText: string;
  danger: boolean;
  resolve: (value: boolean) => void;
}
