"""Loads the pinned Basalt & model manifest (basalt_colab/vm/manifest.json)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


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
    size_gb: int = 0
    estimated_speed_tok_s: float = 0.0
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

    def pack(self, quant: str) -> PackSpec | None:
        return self.packs.get(quant.strip().lower())

    def model(self, name: str) -> ModelSpec | None:
        return self.models.get(name.strip().lower())

    def abliteration_for(self, quant: str, pack_url: str = "") -> tuple[str, str]:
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


def load_manifest(vm_dir: Path) -> Manifest:
    path = vm_dir / "manifest.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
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
        )
    models: dict[str, ModelSpec] = {}
    for mname, info in (raw.get("models") or {}).items():
        models[mname.lower()] = ModelSpec(
            name=mname.lower(),
            experimental=bool(info.get("experimental", False)),
            basalt_repo=str(info.get("basalt_repo", raw.get("basalt_repo", ""))),
            basalt_ref=str(info.get("basalt_ref", "")),
            basalt_commit=str(info.get("basalt_commit", "")),
            basalt_models=str(info.get("basalt_models", "")),
            zero_patch=bool(info.get("zero_patch", False)),
            prebuilt_url=str(info.get("prebuilt_url", "")),
            prebuilt_sha256=str(info.get("prebuilt_sha256", "")),
            pack_url=str(info.get("pack_url", "")),
            model_alias=str(info.get("model_alias", "")),
            default_quant=str(info.get("default_quant", "")),
            default_spec=int(info.get("default_spec", 4)),
            size_gb=int(info.get("size_gb", 0)),
            estimated_speed_tok_s=float(info.get("estimated_speed_tok_s", 0.0)),
            description=str(info.get("description", "")),
        )
    colab_cli = raw.get("colab_cli", "google-colab-cli==0.8.1")
    raw_supported = raw.get("colab_cli_supported")
    if isinstance(raw_supported, list) and raw_supported:
        supported = tuple(str(v).strip() for v in raw_supported if str(v).strip())
    else:
        _, sep, pinned = str(colab_cli).partition("==")
        supported = (pinned.strip(),) if sep and pinned.strip() else ()
    return Manifest(
        basalt_repo=raw["basalt_repo"],
        basalt_tag=raw["basalt_tag"],
        basalt_commit=raw["basalt_commit"],
        prebuilt_url=raw.get("prebuilt_url", ""),
        prebuilt_sha256=raw.get("prebuilt_sha256", ""),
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
    )
