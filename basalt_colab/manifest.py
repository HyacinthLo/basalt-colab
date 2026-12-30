"""Loads the pinned Basalt & model manifest (basalt_colab/vm/manifest.json).

Serves as the single source of truth for model families, quantization presets,
default aliases/specs/KV formats, abliteration edits, and pinned Basalt builds.
"""
from __future__ import annotations

import functools
import json
from dataclasses import dataclass, field
from pathlib import Path

from basalt_colab.paths import PACKAGE_DIR


@dataclass(frozen=True, slots=True)
class PackSpec:
    quant: str
    url: str
    model_alias: str
    size_gb: int
    label: str = ""
    kld: float | None = None
    top1: float | None = None
    estimated_speed_tok_s: float = 160.0
    description: str = ""
    abliteration_url: str = ""
    abliteration_sha256: str = ""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    default_quant: str
    default_spec: int = 6
    default_kv_resident: str = "0"
    valid_kvs: tuple[str, ...] = ("fp8", "fp16")
    custom_model_alias: str = ""
    abliteration_url: str = ""
    abliteration_sha256: str = ""
    packs: dict[str, PackSpec] = field(default_factory=dict)

    @property
    def quants(self) -> tuple[str, ...]:
        return (*self.packs.keys(), "custom")

    @property
    def default_pack(self) -> PackSpec:
        return self.packs[self.default_quant]

    @property
    def pack_url(self) -> str:
        return self.default_pack.url

    @property
    def model_alias(self) -> str:
        return self.default_pack.model_alias

    @property
    def estimated_speed_tok_s(self) -> float:
        return self.default_pack.estimated_speed_tok_s

    def pack(self, quant: str) -> PackSpec | None:
        return self.packs.get(quant.strip().lower())


@dataclass(frozen=True, slots=True)
class Manifest:
    basalt_repo: str
    basalt_tag: str
    basalt_ref: str
    basalt_commit: str
    basalt_models: str
    prebuilt_url: str
    prebuilt_sha256: str
    default_model: str
    models: dict[str, ModelSpec]
    colab_cli: str
    colab_cli_supported: tuple[str, ...]
    g4_cu_per_hour: float

    @property
    def default_model_spec(self) -> ModelSpec:
        return self.models[self.default_model]

    @property
    def default_pack(self) -> PackSpec:
        return self.default_model_spec.default_pack

    @property
    def packs(self) -> dict[str, PackSpec]:
        out: dict[str, PackSpec] = {}
        for ms in self.models.values():
            out.update(ms.packs)
        return out

    @property
    def pack_url(self) -> str:
        return self.default_pack.url

    @property
    def pack_model_id(self) -> str:
        return self.default_pack.model_alias

    @property
    def abliteration_url(self) -> str:
        return self.default_model_spec.abliteration_url

    @property
    def abliteration_sha256(self) -> str:
        return self.default_model_spec.abliteration_sha256

    @property
    def estimated_speed_tok_s(self) -> float:
        return self.default_pack.estimated_speed_tok_s

    def model(self, name: str) -> ModelSpec | None:
        return self.models.get(name.strip().lower())

    def pack(self, quant: str, model: str | None = None) -> PackSpec | None:
        q = quant.strip().lower()
        if model:
            ms = self.model(model)
            return ms.pack(q) if ms else None
        for ms in self.models.values():
            found = ms.pack(q)
            if found is not None:
                return found
        return None

    def abliteration_for(self, quant: str, pack_url: str = "", model: str = "") -> tuple[str, str]:
        del pack_url  # retained in signature for clarity; 1214 / mistral5 edits are keyed by model+pack
        ms = self.model(model or self.default_model) or self.default_model_spec
        p = ms.pack(quant)
        if p and p.abliteration_url:
            return p.abliteration_url, p.abliteration_sha256
        return ms.abliteration_url, ms.abliteration_sha256

    def colab_cli_pinned_version(self) -> str:
        _, sep, ver = self.colab_cli.partition("==")
        return ver.strip() if sep else ""

    def is_colab_cli_supported(self, version: str | None) -> bool:
        return bool(version and version.strip() in self.colab_cli_supported)


def load_manifest(vm_dir: Path) -> Manifest:
    path = vm_dir / "manifest.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    top_tag = str(raw["basalt_tag"])
    models: dict[str, ModelSpec] = {}
    for mname, info in (raw.get("models") or {}).items():
        mkey = mname.lower()
        m_ablit_url = str(info.get("abliteration_url", ""))
        m_ablit_sha = str(info.get("abliteration_sha256", ""))
        packs: dict[str, PackSpec] = {}
        for q, pinfo in (info.get("packs") or {}).items():
            qkey = q.lower()
            packs[qkey] = PackSpec(
                quant=qkey,
                url=str(pinfo.get("url", "")),
                model_alias=str(pinfo.get("model_alias", "")),
                size_gb=int(pinfo.get("size_gb", 0)),
                label=str(pinfo.get("label") or qkey),
                kld=None if pinfo.get("kld") is None else float(pinfo["kld"]),
                top1=None if pinfo.get("top1") is None else float(pinfo["top1"]),
                estimated_speed_tok_s=float(pinfo.get("estimated_speed_tok_s", 160.0)),
                description=str(pinfo.get("description", "")),
                abliteration_url=str(pinfo.get("abliteration_url") or m_ablit_url),
                abliteration_sha256=str(pinfo.get("abliteration_sha256") or m_ablit_sha),
            )
        default_quant = str(info.get("default_quant") or next(iter(packs), ""))
        valid_kvs = tuple(str(x).strip().lower() for x in (info.get("valid_kvs") or ("fp8", "fp16")))
        models[mkey] = ModelSpec(
            name=mkey,
            default_quant=default_quant,
            default_spec=int(info.get("default_spec", 6)),
            default_kv_resident=str(info.get("default_kv_resident", "0")).strip().lower(),
            valid_kvs=valid_kvs,
            custom_model_alias=str(info.get("custom_model_alias", "")),
            abliteration_url=m_ablit_url,
            abliteration_sha256=m_ablit_sha,
            packs=packs,
        )
    default_model = str(raw.get("default_model") or next(iter(models))).lower()
    colab_cli = str(raw.get("colab_cli", "google-colab-cli==0.8.1"))
    raw_supported = raw.get("colab_cli_supported")
    if isinstance(raw_supported, list) and raw_supported:
        supported = tuple(str(v).strip() for v in raw_supported if str(v).strip())
    else:
        _, sep, pinned = colab_cli.partition("==")
        supported = (pinned.strip(),) if sep and pinned.strip() else ()
    return Manifest(
        basalt_repo=str(raw["basalt_repo"]),
        basalt_tag=top_tag,
        basalt_ref=str(raw.get("basalt_ref") or top_tag),
        basalt_commit=str(raw["basalt_commit"]),
        basalt_models=str(raw.get("basalt_models") or "deepseek41,mistral5"),
        prebuilt_url=str(raw.get("prebuilt_url", "")),
        prebuilt_sha256=str(raw.get("prebuilt_sha256", "")),
        default_model=default_model,
        models=models,
        colab_cli=colab_cli,
        colab_cli_supported=supported,
        g4_cu_per_hour=float(raw.get("g4_cu_per_hour", 12.35)),
    )


@functools.lru_cache(maxsize=1)
def default_manifest() -> Manifest:
    """Returns the cached package-bundled manifest (single source of truth for defaults)."""
    return load_manifest(PACKAGE_DIR / "vm")
