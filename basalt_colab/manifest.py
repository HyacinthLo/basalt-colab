"""Loads the pinned Basalt & model manifest (basalt_colab/vm/manifest.json)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from basalt_colab.paths import Paths
from basalt_colab.presets import load_presets


@dataclass(frozen=True, slots=True)
class PackSpec:
    quant: str
    url: str
    model_alias: str
    size_gb: int
    kld: float | None = None
    top1: float | None = None
    estimated_speed_tok_s: float = 150.0
    description: str = ""
    abliteration_url: str = ""
    abliteration_sha256: str = ""
    family: str = "deepseek41"
    aliases: tuple[str, ...] = ()
    boot_eta: str = ""
    boot_timeout_s: int = 0
    ui: dict[str, Any] = field(default_factory=dict)
    source: str = "upstream"
    source_file: str = ""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    experimental: bool = False
    basalt_repo: str = ""
    basalt_ref: str = ""
    basalt_commit: str = ""
    basalt_models: str = ""
    zero_patch: bool = False
    prebuilt_url: str = ""
    prebuilt_sha256: str = ""
    pack_url: str = ""
    model_alias: str = ""
    default_quant: str = ""
    default_spec: int = 4
    default_kv_resident: str = ""
    abliteration_url: str = ""
    abliteration_sha256: str = ""
    size_gb: int = 0
    estimated_speed_tok_s: float = 0.0
    boot_timeout_s: int = 0
    description: str = ""


@dataclass(frozen=True, slots=True)
class Manifest:
    basalt_repo: str
    basalt_tag: str
    basalt_commit: str
    prebuilt_url: str
    prebuilt_sha256: str
    pack_url: str
    pack_model_id: str
    abliteration_url: str
    abliteration_sha256: str
    colab_cli: str
    g4_cu_per_hour: float
    estimated_speed_tok_s: float
    packs: dict[str, PackSpec] = field(default_factory=dict)
    models: dict[str, ModelSpec] = field(default_factory=dict)
    colab_cli_supported: tuple[str, ...] = ("0.7.5", "0.7.6", "0.8.0", "0.8.1")
    basalt_ref: str = ""
    basalt_models: str = "deepseek41,mistral5"

    def pack(self, quant: str) -> PackSpec | None:
        return self.packs.get(quant.strip().lower())

    def model(self, name: str) -> ModelSpec | None:
        return self.models.get(name.strip().lower())

    def abliteration_for(self, quant: str, pack_url: str = "", model: str = "deepseek41") -> tuple[str, str]:
        mname = model.strip().lower()
        if mname and mname != "deepseek41":
            p = self.pack(quant)
            if p and p.family == mname and p.abliteration_url:
                return p.abliteration_url, p.abliteration_sha256
            ms = self.model(mname)
            if ms and ms.abliteration_url:
                return ms.abliteration_url, ms.abliteration_sha256
            return "", ""
        p = self.pack(quant)
        if p and p.abliteration_url:
            return p.abliteration_url, p.abliteration_sha256
        url_l = pack_url.lower()
        if "1017" in url_l and "1214" not in url_l:
            p1017 = self.pack("1017-ud-iq1_m") or self.pack("ud-iq2_xxs")
            if p1017 and p1017.abliteration_url:
                return p1017.abliteration_url, p1017.abliteration_sha256
        return self.abliteration_url, self.abliteration_sha256

    def colab_cli_pinned_version(self) -> str:
        _, sep, ver = self.colab_cli.partition("==")
        return ver.strip() if sep else ""

    def is_colab_cli_supported(self, version: str | None) -> bool:
        return bool(version and version.strip() in self.colab_cli_supported)

    def to_vm_manifest_dict(self, vm_dir: Path) -> dict[str, Any]:
        """Serializes base vm/manifest.json overlaid with active preset packs and models."""
        raw: dict[str, Any] = json.loads((vm_dir / "manifest.json").read_text(encoding="utf-8"))
        packs_out: dict[str, Any] = dict(raw.get("packs") or {})
        for q, p in self.packs.items():
            entry: dict[str, Any] = dict(packs_out.get(q) or {})
            entry.update({
                "family": p.family,
                "url": p.url,
                "model_alias": p.model_alias,
                "size_gb": p.size_gb,
                "estimated_speed_tok_s": p.estimated_speed_tok_s,
                "description": p.description,
            })
            if p.kld is not None:
                entry["kld"] = p.kld
            if p.top1 is not None:
                entry["top1"] = p.top1
            if p.abliteration_url:
                entry["abliteration_url"] = p.abliteration_url
                entry["abliteration_sha256"] = p.abliteration_sha256
            packs_out[q] = entry
        raw["packs"] = packs_out

        models_out: dict[str, Any] = dict(raw.get("models") or {})
        for mname, ms in self.models.items():
            entry = dict(models_out.get(mname) or {})
            entry.update({
                "experimental": ms.experimental,
                "basalt_repo": ms.basalt_repo,
                "basalt_ref": ms.basalt_ref,
                "basalt_commit": ms.basalt_commit,
                "basalt_models": ms.basalt_models,
                "zero_patch": ms.zero_patch,
                "prebuilt_url": ms.prebuilt_url,
                "prebuilt_sha256": ms.prebuilt_sha256,
                "pack_url": ms.pack_url,
                "model_alias": ms.model_alias,
                "default_quant": ms.default_quant,
                "default_spec": ms.default_spec,
                "default_kv_resident": ms.default_kv_resident,
                "abliteration_url": ms.abliteration_url,
                "abliteration_sha256": ms.abliteration_sha256,
                "size_gb": ms.size_gb,
                "estimated_speed_tok_s": ms.estimated_speed_tok_s,
                "boot_timeout_s": ms.boot_timeout_s,
                "description": ms.description,
            })
            models_out[mname] = entry
        raw["models"] = models_out
        return raw


def load_manifest(vm_dir: Path, presets_dir: Path | None = None, *, paths: Paths | None = None) -> Manifest:
    path = vm_dir / "manifest.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    top_repo = str(raw["basalt_repo"])
    top_tag = str(raw["basalt_tag"])
    top_ref = str(raw.get("basalt_ref") or top_tag)
    top_commit = str(raw["basalt_commit"])
    top_models = str(raw.get("basalt_models") or "deepseek41,mistral5")
    top_prebuilt_url = str(raw.get("prebuilt_url", ""))
    top_prebuilt_sha = str(raw.get("prebuilt_sha256", ""))
    packs: dict[str, PackSpec] = {}
    for q, info in (raw.get("packs") or {}).items():
        packs[q.lower()] = PackSpec(
            quant=q.lower(),
            url=str(info.get("url", "")),
            model_alias=str(info.get("model_alias", "")),
            size_gb=int(info.get("size_gb", 0)),
            kld=None if info.get("kld") is None else float(info["kld"]),
            top1=None if info.get("top1") is None else float(info["top1"]),
            estimated_speed_tok_s=float(info.get("estimated_speed_tok_s", raw.get("estimated_speed_tok_s", 160.4))),
            description=str(info.get("description", "")),
            abliteration_url=str(info.get("abliteration_url", "")),
            abliteration_sha256=str(info.get("abliteration_sha256", "")),
            source="upstream",
        )
    models: dict[str, ModelSpec] = {}
    for mname, info in (raw.get("models") or {}).items():
        models[mname.lower()] = ModelSpec(
            name=mname.lower(),
            experimental=bool(info.get("experimental", False)),
            basalt_repo=str(info.get("basalt_repo") or top_repo),
            basalt_ref=str(info.get("basalt_ref") or top_ref),
            basalt_commit=str(info.get("basalt_commit") or top_commit),
            basalt_models=str(info.get("basalt_models") or top_models),
            zero_patch=bool(info.get("zero_patch", False)),
            prebuilt_url=str(info["prebuilt_url"]) if "prebuilt_url" in info else top_prebuilt_url,
            prebuilt_sha256=str(info["prebuilt_sha256"]) if "prebuilt_sha256" in info else top_prebuilt_sha,
            pack_url=str(info.get("pack_url", "")),
            model_alias=str(info.get("model_alias", "")),
            default_quant=str(info.get("default_quant", "")),
            default_spec=int(info.get("default_spec", 4)),
            default_kv_resident=str(info.get("default_kv_resident", "")),
            abliteration_url=str(info.get("abliteration_url", "")),
            abliteration_sha256=str(info.get("abliteration_sha256", "")),
            size_gb=int(info.get("size_gb", 0)),
            estimated_speed_tok_s=float(info.get("estimated_speed_tok_s", 0.0)),
            boot_timeout_s=int(info.get("boot_timeout_s", 0)),
            description=str(info.get("description", "")),
        )
    # Overlay built-in (basalt_colab/presets/*.toml) and user (<config_dir>/presets/*.toml or BASALT_COLAB_PRESETS_DIR) presets
    overlay = load_presets(paths=paths, user_dir=presets_dir)
    for mp in overlay.models.values():
        eff_repo = mp.basalt_repo or top_repo
        eff_ref = mp.basalt_ref or top_ref
        custom_source = bool((mp.basalt_repo and mp.basalt_repo != top_repo) or (mp.basalt_ref and mp.basalt_ref != top_ref))
        eff_commit = mp.basalt_commit if (mp.basalt_commit or custom_source) else top_commit
        models[mp.name] = ModelSpec(
            name=mp.name,
            experimental=mp.experimental,
            basalt_repo=eff_repo,
            basalt_ref=eff_ref,
            basalt_commit=eff_commit,
            basalt_models=mp.basalt_models or top_models,
            zero_patch=mp.zero_patch,
            prebuilt_url=mp.prebuilt_url,
            prebuilt_sha256=mp.prebuilt_sha256,
            pack_url=mp.pack_url,
            model_alias=mp.model_alias,
            default_quant=mp.default_quant,
            default_spec=mp.default_spec,
            size_gb=mp.size_gb,
            estimated_speed_tok_s=mp.estimated_speed_tok_s,
            boot_timeout_s=mp.boot_timeout_s,
            description=mp.description,
        )
    for pp in overlay.packs.values():
        packs[pp.quant] = PackSpec(
            quant=pp.quant,
            url=pp.url,
            model_alias=pp.model_alias,
            size_gb=pp.size_gb,
            kld=pp.kld,
            top1=pp.top1,
            estimated_speed_tok_s=pp.estimated_speed_tok_s or float(raw.get("estimated_speed_tok_s", 160.4)),
            description=pp.description,
            abliteration_url=pp.abliteration_url,
            abliteration_sha256=pp.abliteration_sha256,
            family=pp.family,
            aliases=pp.aliases,
            boot_eta=pp.boot_eta,
            boot_timeout_s=pp.boot_timeout_s,
            ui=dict(pp.ui),
            source=pp.source,
            source_file=pp.source_file,
        )
    colab_cli = raw.get("colab_cli", "google-colab-cli==0.8.1")
    raw_supported = raw.get("colab_cli_supported")
    if isinstance(raw_supported, list) and raw_supported:
        supported = tuple(str(v).strip() for v in raw_supported if str(v).strip())
    else:
        _, sep, pinned = str(colab_cli).partition("==")
        supported = (pinned.strip(),) if sep and pinned.strip() else ()
    return Manifest(
        basalt_repo=top_repo,
        basalt_tag=top_tag,
        basalt_commit=top_commit,
        prebuilt_url=top_prebuilt_url,
        prebuilt_sha256=top_prebuilt_sha,
        pack_url=raw["pack_url"],
        pack_model_id=raw["pack_model_id"],
        abliteration_url=raw["abliteration_url"],
        abliteration_sha256=raw["abliteration_sha256"],
        colab_cli=colab_cli,
        g4_cu_per_hour=float(raw.get("g4_cu_per_hour", 12.35)),
        estimated_speed_tok_s=float(raw.get("estimated_speed_tok_s", 160.4)),
        packs=packs,
        models=models,
        colab_cli_supported=supported,
        basalt_ref=top_ref,
        basalt_models=top_models,
    )
