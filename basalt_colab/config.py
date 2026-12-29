"""Layered declarative configuration (config.toml) for basalt-colab."""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import tomllib
from dataclasses import asdict, dataclass, field
from typing import Any

from basalt_colab.manifest import Manifest
from basalt_colab.paths import Paths
from basalt_colab.presets import (
    all_models,
    all_quants,
    family_quants,
    load_presets,
    preset_boot_eta,
    preset_model_alias,
    preset_model_default_alias,
    preset_model_default_spec,
    resolve_preset_model,
    resolve_preset_quant,
    resolve_user_presets_dir,
)

CONTEXT_ALIASES = {
    "32k": 32768,
    "64k": 65536,
    "128k": 131072,
    "131k": 131072,
    "256k": 262144,
    "262k": 262144,
    "512k": 524288,
    "524k": 524288,
    "1m": 1048576,
    "1024k": 1048576,
    "1048k": 1048576,
}

DEFAULT_MODEL = "deepseek41"
VALID_MODELS = ("deepseek41", "mistral5-flash")
MODEL_ALIASES = {
    "deepseek41": "deepseek41",
    "deepseek-v4.1": "deepseek41",
    "deepseek-v4.1-flash": "deepseek41",
    "deepseek": "deepseek41",
    "ds41": "deepseek41",
    "mistral5-flash": "mistral5-flash",
    "mistral5": "mistral5-flash",
    "mistral-5-flash": "mistral5-flash",
    "mistral-5-flash-preview": "mistral5-flash",
    "m5f": "mistral5-flash",
    "m5-flash": "mistral5-flash",
}

QUANT_ALIASES = {
    "iq1_m": "ud-iq1_m",
    "ud-iq1_m": "ud-iq1_m",
    "ud_iq1_m": "ud-iq1_m",
    "1214-iq1_m": "ud-iq1_m",
    "1214-ud-iq1_m": "ud-iq1_m",
    "1214_ud_iq1_m": "ud-iq1_m",
    "stq-1.75": "stq-1.75",
    "stq_1.75": "stq-1.75",
    "stq1.75": "stq-1.75",
    "stq-1.750": "stq-1.75",
    "stq-1.750bpw": "stq-1.75",
    "stq-1.75-v2": "stq-1.75",
    "1214-stq-1.75": "stq-1.75",
    "1214_stq_1.75": "stq-1.75",
    "1017-iq1_m": "1017-ud-iq1_m",
    "1017-ud-iq1_m": "1017-ud-iq1_m",
    "1017_ud_iq1_m": "1017-ud-iq1_m",
    "iq2_xxs": "ud-iq2_xxs",
    "ud-iq2_xxs": "ud-iq2_xxs",
    "ud_iq2_xxs": "ud-iq2_xxs",
    "mxfp4": "mxfp4",
    "mx4": "mxfp4",
    "custom": "custom",
}

QUANT_DEFAULT_MODEL_ALIAS = {
    "ud-iq1_m": "DeepSeek-V4.1-Flash-1214-UD-IQ1_M",
    "stq-1.75": "DeepSeek-V4.1-Flash-1214-STQ-1.75",
    "ud-iq2_xxs": "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS",
    "1017-ud-iq1_m": "DeepSeek-V4.1-Flash-1017-UD-IQ1_M",
    "mxfp4": "Mistral-5-Flash-Preview-MXFP4",
    "custom": "DeepSeek-V4.1-Flash-1214-Custom",
}

DEFAULT_QUANT = "stq-1.75"
DEFAULT_MODEL_ALIAS = QUANT_DEFAULT_MODEL_ALIAS[DEFAULT_QUANT]
DEEPSEEK_QUANTS = ("stq-1.75", "ud-iq1_m", "ud-iq2_xxs", "1017-ud-iq1_m", "custom")
MISTRAL5_QUANTS = ("mxfp4", "custom")
VALID_QUANTS = ("stq-1.75", "ud-iq1_m", "ud-iq2_xxs", "1017-ud-iq1_m", "mxfp4", "custom")
VALID_DRAFT_EXPERTS = (0, 32, 64, 96, 128)
VALID_KV_RESIDENTS = ("auto", "host", "0")
VALID_ROUTING_MODES = ("exact", "balanced")
VALID_ALLOC_BACKENDS = ("auto", "mcp", "cli")
ROUTING_MODE_FLAGS: dict[str, dict[str, Any]] = {
    "exact": {},
    "balanced": {"route-prior": 0.1, "route-tail-skip": 5},
}
PERFORMANCE_PROFILES: dict[str, dict[str, Any]] = {
    "exact": {"max_running": 0, "routing_mode": "exact", "vram_reserve_mib": 450},
    "solo": {"max_running": 1, "routing_mode": "exact", "vram_reserve_mib": 400},
    "balanced": {"max_running": 0, "routing_mode": "balanced", "vram_reserve_mib": 450},
}
HOT_FIELDS = frozenset({
    "colab.idle_min",
    "colab.max_hours",
    "colab.wait_gpu",
    "colab.wait_gpu_min",
    "colab.orphan_boot_s",
    "colab.alloc_backend",
    "colab.mcp_quota_project",
    "proxy.strict_model",
    "basalt.effort",
})


class ConfigError(ValueError):
    """Raised when configuration values fail schema or range validation."""


def model_value(text: str, *, paths: Paths | None = None) -> str | None:
    """Normalizes model family presets (upstream built-ins + preset overlays)."""
    norm = str(text).strip().lower().replace("_", "-")
    return MODEL_ALIASES.get(norm) or resolve_preset_model(norm, paths=paths)


def quant_value(text: str, *, paths: Paths | None = None) -> str | None:
    """Normalizes quantization preset names (upstream built-ins + preset overlays)."""
    norm = str(text).strip().lower()
    return QUANT_ALIASES.get(norm) or resolve_preset_quant(norm, paths=paths)


def kv_resident_value(text: str | int) -> str | None:
    """Normalizes KV cache residency: auto (host RAM on mistral5-flash), host (RAM), or 0 (VRAM)."""
    if isinstance(text, bool):
        return None
    if isinstance(text, int):
        return "0" if text == 0 else None
    t = str(text).strip().lower().replace("_", "-")
    aliases = {"": "auto", "default": "auto", "ram": "host", "host-ram": "host", "vram": "0", "off": "0", "none": "0"}
    t = aliases.get(t, t)
    return t if t in VALID_KV_RESIDENTS else None


def alloc_backend_value(text: str) -> str | None:
    """Normalizes G4 allocation backend: auto (MCP first + CLI fallback), mcp (MCP only), or cli (legacy colab new)."""
    t = str(text).strip().lower().replace("_", "-")
    aliases = {"default": "auto", "mcp-first": "auto", "mcp-only": "mcp", "legacy": "cli", "colab-cli": "cli"}
    t = aliases.get(t, t)
    return t if t in VALID_ALLOC_BACKENDS else None


def routing_mode_value(text: str) -> str | None:
    """Normalizes routing mode (exact [default, lossless] or balanced [opt-in lossy])."""
    t = str(text).strip().lower()
    aliases = {"lossless": "exact", "off": "exact", "default": "exact", "std": "exact", "lossy": "balanced"}
    t = aliases.get(t, t)
    return t if t in VALID_ROUTING_MODES else None


def profile_value(text: str) -> str | None:
    """Normalizes performance profile preset names (exact, solo, balanced)."""
    t = str(text).strip().lower().replace("_", "-")
    aliases = {"lossless": "exact", "default": "exact", "solo-fast": "solo", "fast-solo": "solo", "lossy": "balanced"}
    t = aliases.get(t, t)
    return t if t in PERFORMANCE_PROFILES else None


def context_value(text: str | int) -> int | None:
    """Parses per-slot context: 32K..1M or integer 4096..1048576 (rounded up to 256)."""
    if isinstance(text, int) and not isinstance(text, bool):
        return -(-text // 256) * 256 if 4096 <= text <= 1048576 else None
    t = str(text).strip().lower().replace(",", "").replace("_", "")
    if t in CONTEXT_ALIASES:
        return CONTEXT_ALIASES[t]
    if t.isdigit():
        v = int(t)
        return -(-v // 256) * 256 if 4096 <= v <= 1048576 else None
    return None


def short_context(n: int) -> str:
    preferred = {32768: "32K", 65536: "64K", 131072: "131K", 262144: "262K", 524288: "524K", 1048576: "1M"}
    return preferred.get(n, f"{n:,}")


def effort_value(text: str | int) -> str | None:
    """Validates reasoning effort: 1-100, low, high, or max."""
    t = str(text).strip().lower()
    if t in ("low", "high", "max"):
        return t
    if t.isdigit() and 1 <= int(t) <= 100:
        return t
    return None


def answer_room_value(val: str | int) -> str | None:
    """Validates Basalt answer-room: 'auto' or non-negative integer 0..65536."""
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        return str(val) if 0 <= val <= 65536 else None
    t = str(val).strip().lower()
    if t == "auto":
        return "auto"
    if t.isdigit() and 0 <= int(t) <= 65536:
        return str(int(t))
    return None


def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on", "y"):
        return True
    if s in ("0", "false", "no", "off", "n"):
        return False
    raise ConfigError(f"invalid boolean value: {val!r}")


@dataclass(slots=True)
class ColabConfig:
    session: str = "basalt-ds41"
    idle_min: float = 30.0
    max_hours: float = 6.0
    min_balance: float = 5.0
    wait_gpu: bool = False
    wait_gpu_min: float = 120.0
    orphan_boot_s: float = 30.0
    alloc_backend: str = "auto"
    mcp_quota_project: str = ""


@dataclass(slots=True)
class ProxyConfig:
    bind: str = "127.0.0.1"
    port: int = 18080
    strict_model: bool = False

    @property
    def host(self) -> str:
        return self.bind if self.bind not in ("", "0.0.0.0", "::") else "127.0.0.1"

    @property
    def loopback(self) -> bool:
        return self.bind in ("127.0.0.1", "localhost", "::1")


@dataclass(slots=True)
class SamplingConfig:
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None

    def to_basalt_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.temperature is not None:
            out["temperature"] = float(self.temperature)
        if self.top_p is not None:
            out["top-p"] = float(self.top_p)
        if self.top_k is not None:
            out["top-k"] = int(self.top_k)
        if self.min_p is not None:
            out["min-p"] = float(self.min_p)
        if self.presence_penalty is not None:
            out["presence-penalty"] = float(self.presence_penalty)
        return out


@dataclass(slots=True)
class BasaltConfig:
    model: str = DEFAULT_MODEL
    quant: str = DEFAULT_QUANT
    pack_url: str = ""
    ref: str = ""
    model_alias: str = ""
    max_context: int = 262144
    max_running: int = 0
    kv: str = "fp8"
    kv_resident: str = "auto"
    vision: str = "dynamic"
    spec: int = 6
    draft_experts: int = 32
    routing_mode: str = "exact"
    pool_workers: int = 0
    engram_cache_mib: int = 4096
    conv_cache_mib: int = 32768
    vram_reserve_mib: int = 450
    resident_budget_gib: int = 0
    answer_room: str = "auto"
    uncensor: bool = True
    uncensor_scale: float = 1.0
    effort: str = "high"
    workers: int = 64
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    @property
    def is_mistral5(self) -> bool:
        return self.model == "mistral5-flash"

    @property
    def effective_quant(self) -> str:
        if self.is_mistral5:
            if self.quant == "custom" or self.quant in family_quants("mistral5-flash"):
                return self.quant
            return "mxfp4"
        return self.quant

    @property
    def effective_spec(self) -> int:
        if self.is_mistral5:
            return min(self.spec, 4)
        return self.spec

    @property
    def effective_kv_resident(self) -> str:
        if self.is_mistral5:
            return "host" if self.kv_resident in ("", "auto", "host") else "0"
        return "0"

    @property
    def effective_model_alias(self) -> str:
        raw = self.model_alias.strip()
        if raw and raw.lower() != "auto":
            return raw
        preset_alias = preset_model_alias(self.quant)
        if preset_alias:
            return preset_alias
        if self.is_mistral5:
            return "Mistral-5-Flash-Preview-Custom" if self.effective_quant == "custom" else "Mistral-5-Flash-Preview-MXFP4"
        if self.model != DEFAULT_MODEL:
            model_alias = preset_model_default_alias(self.model)
            if model_alias:
                return model_alias
            return f"{self.model}-{self.effective_quant}"
        return QUANT_DEFAULT_MODEL_ALIAS.get(self.quant, DEFAULT_MODEL_ALIAS)

    def resolved_pack_url(self, manifest: Manifest | None = None) -> str:
        if self.pack_url.strip():
            return self.pack_url.strip()
        if manifest is not None:
            eff_q = self.effective_quant
            spec = manifest.pack(eff_q)
            if spec and spec.url and (spec.family == self.model or self.model == DEFAULT_MODEL):
                return spec.url
            if self.model != DEFAULT_MODEL:
                ms = manifest.model(self.model)
                if ms and ms.pack_url and eff_q != "custom":
                    return ms.pack_url
                return ""
            if eff_q == DEFAULT_QUANT and manifest.pack_url:
                return manifest.pack_url
        return ""


@dataclass(slots=True)
class Config:
    colab: ColabConfig = field(default_factory=ColabConfig)
    proxy: ProxyConfig = field(default_factory=ProxyConfig)
    basalt: BasaltConfig = field(default_factory=BasaltConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def clone(self) -> Config:
        return copy.deepcopy(self)

    def apply_profile(self, name: str, *, paths: Paths | None = None) -> None:
        """Applies a named performance profile (exact, solo, balanced) in place."""
        p = profile_value(name)
        if p is None:
            raise ConfigError(f"unknown performance profile {name!r} (expected {tuple(PERFORMANCE_PROFILES)})")
        for k, v in PERFORMANCE_PROFILES[p].items():
            setattr(self.basalt, k, v)
        validate_config(self, paths=paths)

    def describe_engine(self) -> str:
        ref = f"ref={self.basalt.ref} · " if self.basalt.ref else ""
        slots = "auto" if self.basalt.max_running == 0 else str(self.basalt.max_running)
        if self.basalt.is_mistral5:
            kv_loc = "Host RAM KV" if self.basalt.effective_kv_resident == "host" else "VRAM KV"
            return (
                f"mistral5-flash · {ref}{self.basalt.effective_quant.upper()} · "
                f"{short_context(self.basalt.max_context)}×{slots} {self.basalt.kv.upper()} {kv_loc} · "
                f"vision {self.basalt.vision} · spec {self.basalt.effective_spec}"
            )
        rt = " · route exact" if self.basalt.routing_mode == "exact" else f" · route {self.basalt.routing_mode} (lossy)"
        return (
            f"{ref}{self.basalt.quant.upper()} · {short_context(self.basalt.max_context)}×{slots} "
            f"{self.basalt.kv.upper()} KV · vision {self.basalt.vision}{rt}"
        )

    def describe_uncensor(self) -> str:
        if not self.basalt.uncensor or self.basalt.uncensor_scale <= 0:
            return "original"
        if abs(self.basalt.uncensor_scale - 1.0) < 1e-6:
            return "uncensored"
        return f"uncensored ×{self.basalt.uncensor_scale:g}"

    def summary(self) -> str:
        return " · ".join((
            self.basalt.effective_model_alias,
            self.describe_engine(),
            f"effort {self.basalt.effort}",
            f"idle {self.colab.idle_min:g} min",
            f"cap {self.colab.max_hours:g} h",
            self.describe_uncensor(),
        ))

    def cold_signature(self) -> dict[str, Any]:
        """Fields that require a VM restart if changed while G4 is running."""
        b = self.basalt
        return {
            "model": b.model,
            "quant": b.effective_quant,
            "pack_url": b.pack_url,
            "ref": b.ref,
            "model_alias": b.effective_model_alias,
            "max_context": b.max_context,
            "max_running": b.max_running,
            "kv": b.kv,
            "kv_resident": b.effective_kv_resident,
            "vision": b.vision,
            "spec": b.effective_spec,
            "draft_experts": 0 if b.is_mistral5 else b.draft_experts,
            "routing_mode": "exact" if b.is_mistral5 else b.routing_mode,
            "pool_workers": b.pool_workers,
            "engram_cache_mib": 0 if b.is_mistral5 else b.engram_cache_mib,
            "conv_cache_mib": b.conv_cache_mib,
            "vram_reserve_mib": b.vram_reserve_mib,
            "resident_budget_gib": b.resident_budget_gib,
            "answer_room": b.answer_room,
            "uncensor": b.uncensor,
            "uncensor_scale": b.uncensor_scale,
            "sampling": b.sampling.to_basalt_dict(),
        }

    def boot_vars(self, extra_env: dict[str, str] | None = None, manifest: Manifest | None = None) -> dict[str, str]:
        """Builds shell-safe environment variables passed to vm/boot.sh."""
        b = self.basalt
        eff_quant = b.effective_quant
        pack_url = b.resolved_pack_url(manifest)
        if eff_quant == "custom" and not pack_url:
            raise ConfigError("basalt.quant='custom' requires basalt.pack_url pointing to your .basalt pack")
        if manifest is not None and not pack_url:
            raise ConfigError(
                f"no pack_url configured for basalt.model={b.model!r} basalt.quant={eff_quant!r}"
            )
        model_alias = b.effective_model_alias
        if manifest is not None and (not b.model_alias.strip() or b.model_alias.strip().lower() == "auto"):
            spec_p = manifest.pack(eff_quant)
            if spec_p and spec_p.model_alias and (spec_p.family == b.model or b.model == DEFAULT_MODEL):
                model_alias = spec_p.model_alias
            elif b.model != DEFAULT_MODEL:
                ms = manifest.model(b.model)
                if ms and ms.model_alias:
                    model_alias = ms.model_alias
        uncensor_active = b.uncensor and b.uncensor_scale > 0.0
        env: dict[str, str] = {
            "MODEL_FAMILY": b.model,
            "MODEL_QUANT": eff_quant,
            "MODEL_ALIAS": model_alias,
            "CTX": str(b.max_context),
            "MAX_RUNNING": str(b.max_running),
            "KV_TYPE": b.kv,
            "KV_RESIDENT": b.effective_kv_resident,
            "VISION_MODE": b.vision,
            "SPEC_MAX": str(b.effective_spec),
            "DRAFT_EXPERTS": "0" if b.is_mistral5 else str(b.draft_experts),
            "ROUTING_MODE": "exact" if b.is_mistral5 else b.routing_mode,
            "POOL_WORKERS": str(b.pool_workers),
            "ENGRAM_CACHE_MIB": "0" if b.is_mistral5 else str(b.engram_cache_mib),
            "CONV_CACHE_MIB": str(b.conv_cache_mib),
            "VRAM_RESERVE": str(b.vram_reserve_mib),
            "RAM_BUDGET": str(b.resident_budget_gib),
            "ANSWER_ROOM": str(b.answer_room),
            "UNCENSOR": "1" if uncensor_active else "0",
            "UNCENSOR_SCALE": f"{b.uncensor_scale:g}",
            "WORKERS": str(b.workers),
            "MAX_HOURS": str(self.colab.max_hours),
        }
        if pack_url:
            env["MODEL_URL"] = pack_url
        if uncensor_active and manifest is not None:
            spec = manifest.pack(eff_quant)
            is_custom_model = b.model not in VALID_MODELS
            if (spec is not None and spec.source != "upstream") or is_custom_model:
                ab_url, ab_sha = manifest.abliteration_for(eff_quant, pack_url, model=b.model)
                if ab_url:
                    env["ABLIT_URL"] = ab_url
                    if ab_sha:
                        env["ABLIT_SHA"] = ab_sha
                elif b.model != DEFAULT_MODEL:
                    env["UNCENSOR"] = "0"
        if b.ref:
            env["BASALT_REF"] = b.ref
        sampling_dict = b.sampling.to_basalt_dict()
        if sampling_dict:
            env["BASALT_SAMPLING_JSON"] = json.dumps(sampling_dict, separators=(",", ":"))
        for k in ("BASALT_PREBUILT_URL", "BASALT_PREBUILT_SHA256"):
            if os.environ.get(k):
                env[k] = os.environ[k]
        if extra_env:
            env.update(extra_env)
        for kv in os.environ.get("BASALT_COLAB_BOOT_ENV", "").split():
            k, sep, v = kv.partition("=")
            if not sep:
                raise ConfigError(f'BASALT_COLAB_BOOT_ENV entry without "=": {kv}')
            env[k] = v
        for k, v in env.items():
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k) or "'" in v:
                raise ConfigError(f"bad boot env {k}: names must be shell words, values must not contain single quotes")
        return env

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, paths: Paths | None = None) -> Config:
        if not isinstance(data, dict):
            raise ConfigError("config root must be a table/dict")
        c_raw = data.get("colab") or {}
        p_raw = data.get("proxy") or {}
        b_raw = data.get("basalt") or {}
        s_raw = b_raw.get("sampling") or {}
        if not all(isinstance(x, dict) for x in (c_raw, p_raw, b_raw, s_raw)):
            raise ConfigError("config sections [colab], [proxy], [basalt], [basalt.sampling] must be tables")

        dc, dp, db = ColabConfig(), ProxyConfig(), BasaltConfig()
        ab_in = c_raw.get("alloc_backend", dc.alloc_backend)
        ab_parsed = alloc_backend_value(ab_in)
        if ab_parsed is None:
            raise ConfigError(f"colab.alloc_backend must be one of {VALID_ALLOC_BACKENDS}, got {ab_in!r}")
        colab = ColabConfig(
            session=str(c_raw.get("session", dc.session)).strip(),
            idle_min=float(c_raw.get("idle_min", dc.idle_min)),
            max_hours=float(c_raw.get("max_hours", dc.max_hours)),
            min_balance=float(c_raw.get("min_balance", dc.min_balance)),
            wait_gpu=_parse_bool(c_raw.get("wait_gpu", dc.wait_gpu)),
            wait_gpu_min=float(c_raw.get("wait_gpu_min", dc.wait_gpu_min)),
            orphan_boot_s=float(c_raw.get("orphan_boot_s", dc.orphan_boot_s)),
            alloc_backend=ab_parsed,
            mcp_quota_project=str(c_raw.get("mcp_quota_project", dc.mcp_quota_project)).strip(),
        )
        proxy = ProxyConfig(
            bind=str(p_raw.get("bind", dp.bind)).strip(),
            port=int(p_raw.get("port", dp.port)),
            strict_model=_parse_bool(p_raw.get("strict_model", dp.strict_model)),
        )
        sampling = SamplingConfig(
            temperature=None if s_raw.get("temperature") in (None, "") else float(s_raw["temperature"]),
            top_p=None if s_raw.get("top_p") in (None, "") else float(s_raw["top_p"]),
            top_k=None if s_raw.get("top_k") in (None, "") else int(s_raw["top_k"]),
            min_p=None if s_raw.get("min_p") in (None, "") else float(s_raw["min_p"]),
            presence_penalty=None if s_raw.get("presence_penalty") in (None, "") else float(s_raw["presence_penalty"]),
        )
        m_in = b_raw.get("model", db.model)
        m_parsed = model_value(m_in, paths=paths)
        if m_parsed is None:
            raise ConfigError(f"basalt.model must be one of {all_models(paths)}, got {m_in!r}")
        fam_q = family_quants(m_parsed, paths)
        default_q = (
            "mxfp4"
            if m_parsed == "mistral5-flash"
            else (db.quant if m_parsed == DEFAULT_MODEL else (fam_q[0] if fam_q else "custom"))
        )
        q_in = b_raw.get("quant", default_q)
        q_parsed = quant_value(q_in, paths=paths)
        if q_parsed is None:
            raise ConfigError(f"basalt.quant must be one of {all_quants(paths)}, got {q_in!r}")
        ctx_in = b_raw.get("max_context", db.max_context)
        ctx_parsed = context_value(ctx_in)
        if ctx_parsed is None:
            raise ConfigError(f"basalt.max_context must be 4096..1048576 (or 32K..1M), got {ctx_in!r}")
        rt_in = b_raw.get("routing_mode", db.routing_mode)
        rt_parsed = routing_mode_value(rt_in)
        if rt_parsed is None:
            raise ConfigError(f"basalt.routing_mode must be one of {VALID_ROUTING_MODES}, got {rt_in!r}")
        ar_in = b_raw.get("answer_room", db.answer_room)
        ar_parsed = answer_room_value(ar_in)
        if ar_parsed is None:
            raise ConfigError(f"basalt.answer_room must be 'auto' or 0..65536, got {ar_in!r}")
        kvr_in = b_raw.get("kv_resident", db.kv_resident)
        kvr_parsed = kv_resident_value(kvr_in)
        if kvr_parsed is None:
            raise ConfigError(f"basalt.kv_resident must be one of {VALID_KV_RESIDENTS}, got {kvr_in!r}")
        model_default_spec = preset_model_default_spec(m_parsed, paths)
        default_spec = (
            model_default_spec
            if model_default_spec is not None
            else (4 if m_parsed == "mistral5-flash" else db.spec)
        )
        basalt = BasaltConfig(
            model=m_parsed,
            quant=q_parsed,
            pack_url=str(b_raw.get("pack_url", db.pack_url)).strip(),
            ref=str(b_raw.get("ref", db.ref)).strip(),
            model_alias=str(b_raw.get("model_alias", db.model_alias)).strip(),
            max_context=ctx_parsed,
            max_running=int(b_raw.get("max_running", db.max_running)),
            kv=str(b_raw.get("kv", db.kv)).strip().lower(),
            kv_resident=kvr_parsed,
            vision=str(b_raw.get("vision", db.vision)).strip().lower(),
            spec=int(b_raw.get("spec", default_spec)),
            draft_experts=int(b_raw.get("draft_experts", db.draft_experts)),
            routing_mode=rt_parsed,
            pool_workers=int(b_raw.get("pool_workers", db.pool_workers)),
            engram_cache_mib=int(b_raw.get("engram_cache_mib", db.engram_cache_mib)),
            conv_cache_mib=int(b_raw.get("conv_cache_mib", db.conv_cache_mib)),
            vram_reserve_mib=int(b_raw.get("vram_reserve_mib", db.vram_reserve_mib)),
            resident_budget_gib=int(b_raw.get("resident_budget_gib", db.resident_budget_gib)),
            answer_room=ar_parsed,
            uncensor=_parse_bool(b_raw.get("uncensor", db.uncensor)),
            uncensor_scale=float(b_raw.get("uncensor_scale", db.uncensor_scale)),
            effort=str(b_raw.get("effort", db.effort)).strip().lower(),
            workers=int(b_raw.get("workers", db.workers)),
            sampling=sampling,
        )
        cfg = cls(colab=colab, proxy=proxy, basalt=basalt)
        validate_config(cfg, paths=paths)
        return cfg

    def apply_hot_from(self, other: Config) -> None:
        """Copies all HOT_FIELDS from `other` into `self` (single source of truth)."""
        for dotted in HOT_FIELDS:
            sec, field_name = dotted.split(".", 1)
            setattr(getattr(self, sec), field_name, getattr(getattr(other, sec), field_name))

    def hot_snapshot(self) -> dict[str, Any]:
        """Returns a flat dict of current values for every field in HOT_FIELDS."""
        snap: dict[str, Any] = {}
        for dotted in sorted(HOT_FIELDS):
            sec, field_name = dotted.split(".", 1)
            snap[field_name] = getattr(getattr(self, sec), field_name)
        return snap

    def overlay_hot_dict(self, payload: dict[str, Any], *, paths: Paths | None = None) -> Config:
        """Returns a validated Config overlaying nested section dicts and flat HOT_FIELDS keys."""
        if not payload:
            return self.clone()
        merged = self.to_dict()
        for sec in ("colab", "proxy", "basalt"):
            if isinstance(payload.get(sec), dict):
                merged[sec].update(payload[sec])
        for dotted in HOT_FIELDS:
            sec, field_name = dotted.split(".", 1)
            if field_name in payload:
                merged[sec][field_name] = payload[field_name]
        return Config.from_dict(merged, paths=paths)


def validate_config(cfg: Config, *, paths: Paths | None = None) -> None:
    if not re.match(r"^[A-Za-z0-9._-]+$", cfg.colab.session):
        raise ConfigError(f"invalid colab.session: {cfg.colab.session!r}")
    if not (0.01 <= cfg.colab.idle_min <= 120):
        raise ConfigError("colab.idle_min must be between 0.01 and 120")
    if not (0.001 <= cfg.colab.max_hours <= 24):
        raise ConfigError("colab.max_hours must be between 0.001 and 24")
    if cfg.colab.min_balance < 0:
        raise ConfigError("colab.min_balance must be >= 0")
    if not (0.0 <= cfg.colab.wait_gpu_min <= 1440.0):
        raise ConfigError("colab.wait_gpu_min must be 0 (unlimited) or 0.1..1440")
    if cfg.colab.orphan_boot_s < 0.5:
        raise ConfigError("colab.orphan_boot_s must be >= 0.5")
    if cfg.colab.alloc_backend not in VALID_ALLOC_BACKENDS:
        raise ConfigError(f"colab.alloc_backend must be one of {VALID_ALLOC_BACKENDS}, got {cfg.colab.alloc_backend!r}")
    if cfg.colab.mcp_quota_project and not re.match(r"^[A-Za-z0-9._:/-]+$", cfg.colab.mcp_quota_project):
        raise ConfigError(f"invalid colab.mcp_quota_project: {cfg.colab.mcp_quota_project!r}")

    if not (1 <= cfg.proxy.port <= 65535):
        raise ConfigError("proxy.port must be 1..65535")

    b = cfg.basalt
    valid_models = all_models(paths)
    valid_quants = all_quants(paths)
    ds_quants = family_quants("deepseek41", paths)
    m5_quants = family_quants("mistral5-flash", paths)
    if b.model not in valid_models:
        raise ConfigError(f"basalt.model must be one of {valid_models}, got {b.model!r}")
    if b.quant not in valid_quants:
        raise ConfigError(f"basalt.quant must be one of {valid_quants}, got {b.quant!r}")
    if b.model == "deepseek41" and b.quant not in ds_quants:
        raise ConfigError(f"basalt.quant={b.quant!r} is for basalt.model='mistral5-flash', not 'deepseek41'")
    if b.model == "mistral5-flash" and b.quant not in m5_quants:
        raise ConfigError(f"basalt.model='mistral5-flash' requires quant in {m5_quants}, got {b.quant!r}")
    if b.model not in ("deepseek41", "mistral5-flash"):
        custom_quants = family_quants(b.model, paths)
        if b.quant not in custom_quants:
            raise ConfigError(f"basalt.model={b.model!r} requires quant in {custom_quants}, got {b.quant!r}")
    if b.pack_url:
        if "'" in b.pack_url or not re.match(r"^https?://", b.pack_url):
            raise ConfigError(f"basalt.pack_url must be an http(s) URL without single quotes: {b.pack_url!r}")
    if b.model_alias and "'" in b.model_alias:
        raise ConfigError(f"invalid basalt.model_alias: {b.model_alias!r}")
    if b.ref and not re.match(r"^[A-Za-z0-9._/@-]+$", b.ref):
        raise ConfigError(f"invalid basalt.ref: {b.ref!r}")
    if not (4096 <= b.max_context <= 1048576):
        raise ConfigError("basalt.max_context must be 4096..1048576")
    if not (0 <= b.max_running <= 64):
        raise ConfigError("basalt.max_running must be 0 (auto) or 1..64")
    valid_kv = ("fp8", "int8") if b.is_mistral5 else ("fp8", "fp16")
    if b.kv not in valid_kv:
        raise ConfigError(f"basalt.kv for {b.model} must be one of {valid_kv}, got {b.kv!r}")
    if b.kv_resident not in VALID_KV_RESIDENTS:
        raise ConfigError(f"basalt.kv_resident must be one of {VALID_KV_RESIDENTS}, got {b.kv_resident!r}")
    if not b.is_mistral5 and b.kv_resident == "host":
        raise ConfigError("basalt.kv_resident='host' is only supported for basalt.model='mistral5-flash' (use 'auto' or '0' for 'deepseek41')")
    if b.vision not in ("dynamic", "off"):
        raise ConfigError(f"basalt.vision must be 'dynamic' or 'off', got {b.vision!r}")
    if not (0 <= b.spec <= 8):
        raise ConfigError("basalt.spec must be 0..8")
    if b.draft_experts not in VALID_DRAFT_EXPERTS:
        raise ConfigError(f"basalt.draft_experts must be one of {VALID_DRAFT_EXPERTS}, got {b.draft_experts!r}")
    if b.routing_mode not in VALID_ROUTING_MODES:
        raise ConfigError(f"basalt.routing_mode must be one of {VALID_ROUTING_MODES}, got {b.routing_mode!r}")
    if not (0 <= b.pool_workers <= 128):
        raise ConfigError("basalt.pool_workers must be 0 (auto) or 1..128")
    if not (0 <= b.engram_cache_mib <= 4096):
        raise ConfigError("basalt.engram_cache_mib must be 0..4096")
    if not (0 <= b.conv_cache_mib <= 131072):
        raise ConfigError("basalt.conv_cache_mib must be 0..131072")
    if not (256 <= b.vram_reserve_mib <= 16384):
        raise ConfigError("basalt.vram_reserve_mib must be 256..16384")
    if b.resident_budget_gib != 0 and not (16 <= b.resident_budget_gib <= 160):
        raise ConfigError("basalt.resident_budget_gib must be 0 (auto) or 16..160")
    if answer_room_value(b.answer_room) is None:
        raise ConfigError(f"basalt.answer_room must be 'auto' or 0..65536, got {b.answer_room!r}")
    if not (0.0 <= b.uncensor_scale <= 2.0):
        raise ConfigError("basalt.uncensor_scale must be between 0.0 and 2.0")
    if effort_value(b.effort) is None:
        raise ConfigError(f"basalt.effort must be 1-100, low, high, or max; got {b.effort!r}")
    if not (4 <= b.workers <= 128):
        raise ConfigError("basalt.workers must be 4..128")


def apply_env_overrides(cfg: Config, *, paths: Paths | None = None) -> Config:
    """Applies BASALT_COLAB_* environment variable overrides on top of config.toml."""
    c = cfg.clone()
    env = os.environ
    if env.get("BASALT_COLAB_PROFILE"):
        c.apply_profile(env["BASALT_COLAB_PROFILE"], paths=paths)
    if env.get("BASALT_COLAB_SESSION"):
        c.colab.session = env["BASALT_COLAB_SESSION"].strip()
    if env.get("BASALT_COLAB_IDLE_MIN"):
        c.colab.idle_min = float(env["BASALT_COLAB_IDLE_MIN"])
    if env.get("BASALT_COLAB_MAX_HOURS"):
        c.colab.max_hours = float(env["BASALT_COLAB_MAX_HOURS"])
    if env.get("BASALT_COLAB_MIN_BALANCE"):
        c.colab.min_balance = float(env["BASALT_COLAB_MIN_BALANCE"])
    if env.get("BASALT_COLAB_WAIT_GPU"):
        c.colab.wait_gpu = _parse_bool(env["BASALT_COLAB_WAIT_GPU"])
    if env.get("BASALT_COLAB_WAIT_GPU_MIN"):
        c.colab.wait_gpu_min = float(env["BASALT_COLAB_WAIT_GPU_MIN"])
    if env.get("BASALT_COLAB_ORPHAN_BOOT_S"):
        c.colab.orphan_boot_s = float(env["BASALT_COLAB_ORPHAN_BOOT_S"])
    if env.get("BASALT_COLAB_ALLOC_BACKEND"):
        ab = alloc_backend_value(env["BASALT_COLAB_ALLOC_BACKEND"])
        if ab is None:
            raise ConfigError(f"invalid BASALT_COLAB_ALLOC_BACKEND: {env['BASALT_COLAB_ALLOC_BACKEND']!r}")
        c.colab.alloc_backend = ab
    if env.get("BASALT_COLAB_MCP_QUOTA_PROJECT"):
        c.colab.mcp_quota_project = env["BASALT_COLAB_MCP_QUOTA_PROJECT"].strip()
    if env.get("BASALT_COLAB_BIND"):
        c.proxy.bind = env["BASALT_COLAB_BIND"].strip()
    if env.get("BASALT_COLAB_PORT"):
        c.proxy.port = int(env["BASALT_COLAB_PORT"])
    if env.get("BASALT_COLAB_STRICT_MODEL"):
        c.proxy.strict_model = _parse_bool(env["BASALT_COLAB_STRICT_MODEL"])
    if env.get("BASALT_COLAB_MODEL"):
        m = model_value(env["BASALT_COLAB_MODEL"], paths=paths)
        if m is None:
            raise ConfigError(f"invalid BASALT_COLAB_MODEL: {env['BASALT_COLAB_MODEL']!r}")
        c.basalt.model = m
        if not env.get("BASALT_COLAB_QUANT"):
            fam_q = family_quants(m, paths)
            if c.basalt.quant not in fam_q:
                c.basalt.quant = fam_q[0] if fam_q else "custom"
                if not env.get("BASALT_COLAB_PACK_URL"):
                    c.basalt.pack_url = ""
        if not env.get("BASALT_COLAB_KV"):
            if (m == "mistral5-flash" and c.basalt.kv == "fp16") or (m != "mistral5-flash" and c.basalt.kv == "int8"):
                c.basalt.kv = "fp8"
        if not env.get("BASALT_COLAB_KV_RESIDENT") and m != "mistral5-flash" and c.basalt.kv_resident == "host":
            c.basalt.kv_resident = "auto"
        ms_spec = preset_model_default_spec(m, paths)
        if ms_spec is not None and c.basalt.spec in (4, 6):
            c.basalt.spec = ms_spec
    if env.get("BASALT_COLAB_QUANT"):
        q = quant_value(env["BASALT_COLAB_QUANT"], paths=paths)
        if q is None:
            raise ConfigError(f"invalid BASALT_COLAB_QUANT: {env['BASALT_COLAB_QUANT']!r}")
        c.basalt.quant = q
        if q != "custom" and not env.get("BASALT_COLAB_PACK_URL"):
            c.basalt.pack_url = ""
    if env.get("BASALT_COLAB_PACK_URL"):
        c.basalt.pack_url = env["BASALT_COLAB_PACK_URL"].strip()
    if env.get("BASALT_COLAB_REF"):
        c.basalt.ref = env["BASALT_COLAB_REF"].strip()
    if env.get("BASALT_COLAB_MODEL_ALIAS"):
        c.basalt.model_alias = env["BASALT_COLAB_MODEL_ALIAS"].strip()
    if env.get("BASALT_COLAB_MAX_CONTEXT"):
        parsed = context_value(env["BASALT_COLAB_MAX_CONTEXT"])
        if parsed is None:
            raise ConfigError(f"invalid BASALT_COLAB_MAX_CONTEXT: {env['BASALT_COLAB_MAX_CONTEXT']!r}")
        c.basalt.max_context = parsed
    if env.get("BASALT_COLAB_MAX_RUNNING"):
        c.basalt.max_running = int(env["BASALT_COLAB_MAX_RUNNING"])
    if env.get("BASALT_COLAB_KV"):
        c.basalt.kv = env["BASALT_COLAB_KV"].strip().lower()
    if env.get("BASALT_COLAB_KV_RESIDENT"):
        kvr = kv_resident_value(env["BASALT_COLAB_KV_RESIDENT"])
        if kvr is None:
            raise ConfigError(f"invalid BASALT_COLAB_KV_RESIDENT: {env['BASALT_COLAB_KV_RESIDENT']!r}")
        c.basalt.kv_resident = kvr
    if env.get("BASALT_COLAB_VISION"):
        c.basalt.vision = env["BASALT_COLAB_VISION"].strip().lower()
    if env.get("BASALT_COLAB_ROUTING_MODE"):
        rt = routing_mode_value(env["BASALT_COLAB_ROUTING_MODE"])
        if rt is None:
            raise ConfigError(f"invalid BASALT_COLAB_ROUTING_MODE: {env['BASALT_COLAB_ROUTING_MODE']!r}")
        c.basalt.routing_mode = rt
    if env.get("BASALT_COLAB_POOL_WORKERS"):
        c.basalt.pool_workers = int(env["BASALT_COLAB_POOL_WORKERS"])
    if env.get("BASALT_COLAB_ENGRAM_CACHE_MIB"):
        c.basalt.engram_cache_mib = int(env["BASALT_COLAB_ENGRAM_CACHE_MIB"])
    if env.get("BASALT_COLAB_VRAM_RESERVE"):
        c.basalt.vram_reserve_mib = int(env["BASALT_COLAB_VRAM_RESERVE"])
    if env.get("BASALT_COLAB_ANSWER_ROOM"):
        ar = answer_room_value(env["BASALT_COLAB_ANSWER_ROOM"])
        if ar is None:
            raise ConfigError(f"invalid BASALT_COLAB_ANSWER_ROOM: {env['BASALT_COLAB_ANSWER_ROOM']!r}")
        c.basalt.answer_room = ar
    if env.get("BASALT_COLAB_UNCENSOR"):
        c.basalt.uncensor = _parse_bool(env["BASALT_COLAB_UNCENSOR"])
    if env.get("BASALT_COLAB_UNCENSOR_SCALE"):
        c.basalt.uncensor_scale = float(env["BASALT_COLAB_UNCENSOR_SCALE"])
    if env.get("BASALT_COLAB_EFFORT"):
        c.basalt.effort = env["BASALT_COLAB_EFFORT"].strip().lower()
    validate_config(c, paths=paths)
    return c


def parse_toml(text: str, *, paths: Paths | None = None) -> Config:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"TOML parse error: {e}") from e
    return Config.from_dict(raw, paths=paths)


def _toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v == int(v) else f"{v:g}"
    return json.dumps(str(v))


def dump_toml(cfg: Config) -> str:
    """Serializes Config to a clean, human-readable TOML document."""
    c, p, b, s = cfg.colab, cfg.proxy, cfg.basalt, cfg.basalt.sampling
    lines = [
        "# basalt-colab configuration (Basalt v0.12.0 on Colab G4: deepseek41 & mistral5-flash)",
        "",
        "[colab]",
        f"session = {_toml_val(c.session)}",
        f"idle_min = {_toml_val(c.idle_min)}",
        f"max_hours = {_toml_val(c.max_hours)}",
        f"min_balance = {_toml_val(c.min_balance)}",
        f"wait_gpu = {_toml_val(c.wait_gpu)}",
        f"wait_gpu_min = {_toml_val(c.wait_gpu_min)}",
        f"orphan_boot_s = {_toml_val(c.orphan_boot_s)}",
        f"alloc_backend = {_toml_val(c.alloc_backend)}",
        f"mcp_quota_project = {_toml_val(c.mcp_quota_project)}",
        "",
        "[proxy]",
        f"bind = {_toml_val(p.bind)}",
        f"port = {_toml_val(p.port)}",
        f"strict_model = {_toml_val(p.strict_model)}",
        "",
        "[basalt]",
        f"model = {_toml_val(b.model)}",
        f"quant = {_toml_val(b.quant)}",
        f"pack_url = {_toml_val(b.pack_url)}",
        f"ref = {_toml_val(b.ref)}",
        f"model_alias = {_toml_val(b.model_alias)}",
        f"max_context = {_toml_val(b.max_context)}",
        f"max_running = {_toml_val(b.max_running)}",
        f"kv = {_toml_val(b.kv)}",
        f"kv_resident = {_toml_val(b.kv_resident)}",
        f"vision = {_toml_val(b.vision)}",
        f"spec = {_toml_val(b.spec)}",
        f"draft_experts = {_toml_val(b.draft_experts)}",
        f"routing_mode = {_toml_val(b.routing_mode)}",
        f"pool_workers = {_toml_val(b.pool_workers)}",
        f"engram_cache_mib = {_toml_val(b.engram_cache_mib)}",
        f"conv_cache_mib = {_toml_val(b.conv_cache_mib)}",
        f"vram_reserve_mib = {_toml_val(b.vram_reserve_mib)}",
        f"resident_budget_gib = {_toml_val(b.resident_budget_gib)}",
        f"answer_room = {_toml_val(b.answer_room)}",
        f"uncensor = {_toml_val(b.uncensor)}",
        f"uncensor_scale = {_toml_val(b.uncensor_scale)}",
        f"effort = {_toml_val(b.effort)}",
        f"workers = {_toml_val(b.workers)}",
        "",
        "[basalt.sampling]",
    ]
    samp_fields = (
        ("temperature", s.temperature),
        ("top_p", s.top_p),
        ("top_k", s.top_k),
        ("min_p", s.min_p),
        ("presence_penalty", s.presence_penalty),
    )
    has_samp = False
    for k, v in samp_fields:
        if v is not None:
            lines.append(f"{k} = {_toml_val(v)}")
            has_samp = True
    if not has_samp:
        lines.append("# temperature = 1.0")
        lines.append("# top_p = 0.95")
    lines.append("")
    return "\n".join(lines)


def load_config(paths: Paths, apply_env: bool = True) -> Config:
    if paths.config_file.is_file():
        cfg = parse_toml(paths.config_file.read_text(encoding="utf-8"), paths=paths)
    else:
        cfg = Config()
    return apply_env_overrides(cfg, paths=paths) if apply_env else cfg


def save_config(cfg: Config, paths: Paths) -> None:
    validate_config(cfg, paths=paths)
    paths.ensure_dirs()
    tmp = paths.config_file.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(dump_toml(cfg), encoding="utf-8")
        os.replace(tmp, paths.config_file)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def diff_hot_cold(old: Config, new: Config) -> tuple[list[str], list[str]]:
    """Returns (hot_changed_keys, cold_changed_keys) between two Config objects."""
    a, b = _flatten(old.to_dict()), _flatten(new.to_dict())
    hot: list[str] = []
    cold: list[str] = []
    for k in sorted(set(a) | set(b)):
        if a.get(k) != b.get(k):
            (hot if k in HOT_FIELDS else cold).append(k)
    return hot, cold


def resolve_config_key(key: str) -> str:
    """Resolves a full dotted key (e.g. basalt.effort) or unique leaf field name (e.g. effort)."""
    k = key.strip().lower().replace("-", "_")
    flat = _flatten(Config().to_dict())
    if k in flat:
        return k
    matches = [full for full in flat if full.rsplit(".", 1)[-1] == k]
    if len(matches) == 1:
        return matches[0]
    raise ConfigError(f"unknown config key {key!r} (valid keys: {', '.join(sorted(flat))})")


def get_config_value(cfg: Config, key: str) -> tuple[str, Any]:
    canonical = resolve_config_key(key)
    return canonical, _flatten(cfg.to_dict())[canonical]


def set_config_value(cfg: Config, key: str, raw_value: str, *, paths: Paths | None = None) -> tuple[Config, str, Any]:
    """Returns a validated cloned Config with `key` updated to `raw_value`."""
    canonical = resolve_config_key(key)
    data = cfg.to_dict()
    parts = canonical.split(".")
    val_str = str(raw_value).strip()
    if parts[0] == "basalt" and parts[1] == "sampling":
        data["basalt"]["sampling"][parts[2]] = None if val_str.lower() in ("", "none", "null", "unset", "-") else val_str
    else:
        sec, field_name = parts[0], parts[1]
        data[sec][field_name] = "" if (field_name in ("pack_url", "ref", "model_alias", "mcp_quota_project") and val_str in ("-", "none", "auto")) else val_str
        if canonical == "basalt.quant":
            q = quant_value(data["basalt"]["quant"], paths=paths)
            if q and q != "custom":
                data["basalt"]["pack_url"] = ""
        elif sec == "basalt" and field_name == "model":
            norm_m = model_value(val_str, paths=paths)
            cur_q = quant_value(data["basalt"].get("quant", DEFAULT_QUANT), paths=paths)
            if norm_m == "mistral5-flash":
                if cur_q not in family_quants("mistral5-flash", paths):
                    data["basalt"]["quant"] = "mxfp4"
                    data["basalt"]["pack_url"] = ""
                if int(data["basalt"].get("spec", 6)) == 6:
                    data["basalt"]["spec"] = 4
                if str(data["basalt"].get("kv", "fp8")).strip().lower() == "fp16":
                    data["basalt"]["kv"] = "fp8"
            elif norm_m == "deepseek41":
                if cur_q not in family_quants("deepseek41", paths):
                    data["basalt"]["quant"] = DEFAULT_QUANT
                    data["basalt"]["pack_url"] = ""
                if int(data["basalt"].get("spec", 4)) == 4:
                    data["basalt"]["spec"] = 6
                if str(data["basalt"].get("kv", "fp8")).strip().lower() == "int8":
                    data["basalt"]["kv"] = "fp8"
                if str(data["basalt"].get("kv_resident", "auto")).strip().lower() == "host":
                    data["basalt"]["kv_resident"] = "auto"
            elif norm_m:
                fam_q = family_quants(norm_m, paths)
                if cur_q not in fam_q:
                    data["basalt"]["quant"] = fam_q[0] if fam_q else "custom"
                    data["basalt"]["pack_url"] = ""
                ms_spec = preset_model_default_spec(norm_m, paths)
                if ms_spec is not None and int(data["basalt"].get("spec", 6)) in (4, 6):
                    data["basalt"]["spec"] = ms_spec
                if str(data["basalt"].get("kv", "fp8")).strip().lower() == "int8":
                    data["basalt"]["kv"] = "fp8"
                if str(data["basalt"].get("kv_resident", "auto")).strip().lower() == "host":
                    data["basalt"]["kv_resident"] = "auto"
    updated = Config.from_dict(data, paths=paths)
    return updated, canonical, _flatten(updated.to_dict())[canonical]


@dataclass(frozen=True, slots=True)
class BootOverrides:
    """Validated per-boot overrides passed from CLI / Control API into Manager._launch."""

    wait_gpu: bool | None = None
    wait_gpu_min: float | None = None
    alloc_backend: str | None = None
    basalt_ref: str | None = None
    model: str | None = None
    quant: str | None = None
    pack_url: str | None = None
    kv_resident: str | None = None
    uncensor_scale: float | None = None
    profile: str | None = None
    routing_mode: str | None = None
    max_running: int | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> BootOverrides:
        if not isinstance(raw, dict):
            return cls()
        try:
            wg = None if raw.get("wait_gpu") is None else _parse_bool(raw["wait_gpu"])
            wgm = None if raw.get("wait_gpu_min") is None else float(raw["wait_gpu_min"])
            us = None if raw.get("uncensor_scale") is None else float(raw["uncensor_scale"])
            mr = None if raw.get("max_running") is None else int(raw["max_running"])
        except (TypeError, ValueError) as e:
            raise ConfigError(f"invalid boot override value: {e}") from e
        return cls(
            wait_gpu=wg,
            wait_gpu_min=wgm,
            alloc_backend=None if raw.get("alloc_backend") is None else str(raw["alloc_backend"]).strip(),
            basalt_ref=None if raw.get("basalt_ref") is None else str(raw["basalt_ref"]).strip(),
            model=None if raw.get("model") is None else str(raw["model"]).strip(),
            quant=None if raw.get("quant") is None else str(raw["quant"]).strip(),
            pack_url=None if raw.get("pack_url") is None else str(raw["pack_url"]).strip(),
            kv_resident=None if raw.get("kv_resident") is None else str(raw["kv_resident"]).strip(),
            uncensor_scale=us,
            profile=None if raw.get("profile") is None else str(raw["profile"]).strip(),
            routing_mode=None if raw.get("routing_mode") is None else str(raw["routing_mode"]).strip(),
            max_running=mr,
        )

    def to_dict(self) -> dict[str, Any]:
        fields = (
            "wait_gpu", "wait_gpu_min", "alloc_backend", "basalt_ref", "model", "quant", "pack_url",
            "kv_resident", "uncensor_scale", "profile", "routing_mode", "max_running",
        )
        return {k: getattr(self, k) for k in fields if getattr(self, k) is not None}

    def resolve_wait_gpu(self, cfg: Config) -> tuple[bool, float]:
        wait = cfg.colab.wait_gpu if self.wait_gpu is None else self.wait_gpu
        limit = cfg.colab.wait_gpu_min if self.wait_gpu_min is None else self.wait_gpu_min
        return wait, limit

    def resolve_alloc_backend(self, cfg: Config) -> str:
        if self.alloc_backend is None:
            return cfg.colab.alloc_backend
        ab = alloc_backend_value(self.alloc_backend)
        if ab is None:
            raise ConfigError(f"invalid --alloc-backend {self.alloc_backend!r} (expected auto, mcp, or cli)")
        return ab

    def apply_to(self, cfg: Config, *, manifest: Manifest | None = None, paths: Paths | None = None) -> Config:
        """Returns a validated cloned Config with all non-None boot overrides applied."""
        want = cfg.clone()
        if self.alloc_backend is not None:
            want.colab.alloc_backend = self.resolve_alloc_backend(want)
        if self.profile is not None:
            p = profile_value(self.profile)
            if not p:
                raise ConfigError(f"invalid --profile {self.profile!r} (expected exact, solo, or balanced)")
            want.apply_profile(p, paths=paths)
        if self.basalt_ref is not None:
            want.basalt.ref = self.basalt_ref.strip()
        if self.model is not None:
            m = model_value(self.model, paths=paths)
            if not m:
                raise ConfigError(f"invalid --model {self.model!r} (expected {', '.join(all_models(paths))})")
            want.basalt.model = m
            if self.quant is None:
                if m == "mistral5-flash" and want.basalt.quant not in family_quants("mistral5-flash", paths):
                    want.basalt.quant = "mxfp4"
                    if self.pack_url is None:
                        want.basalt.pack_url = ""
                elif m == "deepseek41" and want.basalt.quant not in family_quants("deepseek41", paths):
                    want.basalt.quant = DEFAULT_QUANT
                    if self.pack_url is None:
                        want.basalt.pack_url = ""
                elif m not in ("deepseek41", "mistral5-flash"):
                    fam_q = family_quants(m, paths)
                    if want.basalt.quant not in fam_q:
                        want.basalt.quant = fam_q[0] if fam_q else "custom"
                        if self.pack_url is None:
                            want.basalt.pack_url = ""
            ms_spec = preset_model_default_spec(m, paths)
            if ms_spec is not None and want.basalt.spec in (4, 6):
                want.basalt.spec = ms_spec
            if (m == "mistral5-flash" and want.basalt.kv == "fp16") or (m != "mistral5-flash" and want.basalt.kv == "int8"):
                want.basalt.kv = "fp8"
            if self.kv_resident is None and m != "mistral5-flash" and want.basalt.kv_resident == "host":
                want.basalt.kv_resident = "auto"
        if self.quant is not None:
            q = quant_value(self.quant, paths=paths)
            if not q:
                raise ConfigError(f"invalid --quant {self.quant!r} (expected {', '.join(all_quants(paths))})")
            want.basalt.quant = q
            if q != "custom" and self.pack_url is None:
                want.basalt.pack_url = ""
        if self.pack_url is not None:
            want.basalt.pack_url = self.pack_url.strip()
        if self.kv_resident is not None:
            kvr = kv_resident_value(self.kv_resident)
            if not kvr:
                raise ConfigError(f"invalid --kv-resident {self.kv_resident!r} (expected auto, host, or 0)")
            want.basalt.kv_resident = kvr
        if self.uncensor_scale is not None:
            want.basalt.uncensor_scale = float(self.uncensor_scale)
            want.basalt.uncensor = want.basalt.uncensor_scale > 0.0
        if self.routing_mode is not None:
            rt = routing_mode_value(self.routing_mode)
            if not rt:
                raise ConfigError(f"invalid --routing-mode {self.routing_mode!r} (expected exact or balanced)")
            want.basalt.routing_mode = rt
        if self.max_running is not None:
            want.basalt.max_running = int(self.max_running)
        if self.wait_gpu_min is not None and not (0.0 <= self.wait_gpu_min <= 1440.0):
            raise ConfigError("wait_gpu_min must be 0 (unlimited) or 0.1..1440")
        validate_config(want, paths=paths)
        if manifest is not None:
            want.boot_vars(manifest=manifest)
        return want


def _serialize_manifest_packs(manifest: Manifest, paths: Paths | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in manifest.packs.values():
        rows.append({
            "quant": p.quant,
            "family": p.family,
            "url": p.url,
            "model_alias": p.model_alias,
            "aliases": list(p.aliases),
            "size_gb": p.size_gb,
            "kld": p.kld,
            "top1": p.top1,
            "estimated_speed_tok_s": p.estimated_speed_tok_s,
            "boot_eta": p.boot_eta or preset_boot_eta(p.quant, paths),
            "boot_timeout_s": p.boot_timeout_s,
            "description": p.description,
            "abliteration_url": p.abliteration_url,
            "abliteration_sha256": p.abliteration_sha256,
            "ui": dict(p.ui),
            "source": p.source,
            "source_file": p.source_file,
        })
    m5 = manifest.model("mistral5-flash")
    if m5 and not any(r["quant"] == "mxfp4" for r in rows):
        rows.append({
            "quant": "mxfp4",
            "family": "mistral5-flash",
            "url": m5.pack_url,
            "model_alias": m5.model_alias or "Mistral-5-Flash-Preview-MXFP4",
            "aliases": ["mx4"],
            "size_gb": m5.size_gb,
            "kld": None,
            "top1": None,
            "estimated_speed_tok_s": m5.estimated_speed_tok_s,
            "boot_eta": "~12-15 min",
            "boot_timeout_s": 1800,
            "description": m5.description,
            "abliteration_url": m5.abliteration_url,
            "abliteration_sha256": m5.abliteration_sha256,
            "ui": {},
            "source": "upstream",
            "source_file": "",
        })
    return rows


def config_meta(manifest: Manifest | None = None, paths: Paths | None = None) -> dict[str, Any]:
    """Config schema metadata shared with the Control Console UI."""
    dynamic = manifest is not None or paths is not None
    bundle = load_presets(paths)
    models_list = list(all_models(paths))
    meta: dict[str, Any] = {
        "profiles": {k: dict(v) for k, v in PERFORMANCE_PROFILES.items()},
        "models": models_list,
        "quants": list(all_quants(paths)) if dynamic else list(VALID_QUANTS),
        "model_quants": {m: list(family_quants(m, paths)) for m in models_list},
        "model_kvs": {
            "deepseek41": ["fp8", "fp16"],
            "mistral5-flash": ["fp8", "int8"],
        },
        "kv_residents": list(VALID_KV_RESIDENTS),
        "deepseek_quants": list(family_quants("deepseek41", paths)),
        "mistral5_quants": list(family_quants("mistral5-flash", paths)),
        "alloc_backends": list(VALID_ALLOC_BACKENDS),
        "hot_fields": sorted(HOT_FIELDS),
        "presets_dir": str(resolve_user_presets_dir(paths)),
        "preset_errors": list(bundle.errors),
    }
    if manifest is not None:
        meta["packs"] = _serialize_manifest_packs(manifest, paths=paths)
    return meta


