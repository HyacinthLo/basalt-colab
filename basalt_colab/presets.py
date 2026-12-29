"""Layered declarative model & quantization preset registry (built-in + user presets/*.toml).

Zero third-party runtime dependencies: loads built-in presets shipped under
`basalt_colab/presets/*.toml` and overlays user presets from
`<config_dir>/presets/*.toml` (or `$BASALT_COLAB_PRESETS_DIR`), with automatic
mtime-based cache invalidation so new presets take effect immediately without
restarting the proxy or editing upstream source files.
"""
from __future__ import annotations

import json
import os
import re
import threading
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from basalt_colab.paths import PACKAGE_DIR, Paths, get_paths

BUILTIN_PRESETS_DIR = PACKAGE_DIR / "presets"

BASE_MODELS = ("deepseek41", "mistral5-flash")
BASE_DEEPSEEK_QUANTS = ("stq-1.75", "ud-iq1_m", "ud-iq2_xxs", "1017-ud-iq1_m", "custom")
BASE_MISTRAL5_QUANTS = ("mxfp4", "custom")
RESERVED_QUANTS = frozenset({"custom"})
UPSTREAM_BASE_QUANTS = frozenset({"ud-iq1_m", "stq-1.75", "ud-iq2_xxs", "1017-ud-iq1_m", "mxfp4"})

_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,47}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_URL_RE = re.compile(r"^https?://[^\s'\"]+$")
_SAFE_ALIAS_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_REF_RE = re.compile(r"^[A-Za-z0-9._/@-]+$")


class PresetError(ValueError):
    """Raised when a preset definition fails schema or safety validation."""


@dataclass(frozen=True, slots=True)
class PackPreset:
    quant: str
    family: str
    url: str
    model_alias: str
    aliases: tuple[str, ...] = ()
    size_gb: int = 0
    kld: float | None = None
    top1: float | None = None
    estimated_speed_tok_s: float = 0.0
    boot_eta: str = ""
    boot_timeout_s: int = 0
    description: str = ""
    abliteration_url: str = ""
    abliteration_sha256: str = ""
    ui: dict[str, Any] = field(default_factory=dict)
    source: str = "builtin"  # "builtin" | "user"
    source_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "quant": self.quant,
            "family": self.family,
            "url": self.url,
            "model_alias": self.model_alias,
            "aliases": list(self.aliases),
            "size_gb": self.size_gb,
            "kld": self.kld,
            "top1": self.top1,
            "estimated_speed_tok_s": self.estimated_speed_tok_s,
            "boot_eta": self.boot_eta,
            "boot_timeout_s": self.boot_timeout_s,
            "description": self.description,
            "abliteration_url": self.abliteration_url,
            "abliteration_sha256": self.abliteration_sha256,
            "ui": dict(self.ui),
            "source": self.source,
            "source_file": self.source_file,
        }


@dataclass(frozen=True, slots=True)
class ModelPreset:
    name: str
    aliases: tuple[str, ...] = ()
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
    boot_eta: str = ""
    boot_timeout_s: int = 0
    description: str = ""
    source: str = "builtin"
    source_file: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "aliases": list(self.aliases),
            "experimental": self.experimental,
            "basalt_repo": self.basalt_repo,
            "basalt_ref": self.basalt_ref,
            "basalt_commit": self.basalt_commit,
            "basalt_models": self.basalt_models,
            "zero_patch": self.zero_patch,
            "prebuilt_url": self.prebuilt_url,
            "prebuilt_sha256": self.prebuilt_sha256,
            "pack_url": self.pack_url,
            "model_alias": self.model_alias,
            "default_quant": self.default_quant,
            "default_spec": self.default_spec,
            "size_gb": self.size_gb,
            "estimated_speed_tok_s": self.estimated_speed_tok_s,
            "boot_eta": self.boot_eta,
            "boot_timeout_s": self.boot_timeout_s,
            "description": self.description,
            "source": self.source,
            "source_file": self.source_file,
        }


@dataclass(frozen=True, slots=True)
class PresetBundle:
    packs: dict[str, PackPreset]
    models: dict[str, ModelPreset]
    quant_aliases: dict[str, str]
    model_aliases: dict[str, str]
    user_dir: Path
    errors: tuple[str, ...] = ()


_CACHE_LOCK = threading.Lock()
_CACHE_KEY: tuple[Any, ...] | None = None
_CACHE_VALUE: PresetBundle | None = None


def invalidate_preset_cache() -> None:
    global _CACHE_KEY, _CACHE_VALUE
    with _CACHE_LOCK:
        _CACHE_KEY = None
        _CACHE_VALUE = None


def resolve_user_presets_dir(paths: Paths | None = None, user_dir: Path | None = None) -> Path:
    if user_dir is not None:
        return user_dir.expanduser().resolve()
    env_dir = os.environ.get("BASALT_COLAB_PRESETS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    if paths is not None:
        return paths.presets_dir
    return get_paths().presets_dir


def _dir_signature(directory: Path) -> tuple[tuple[str, int, int], ...]:
    if not directory.is_dir():
        return ()
    entries: list[tuple[str, int, int]] = []
    try:
        with os.scandir(directory) as it:
            for ent in it:
                if not ent.name.endswith(".toml") or not ent.is_file():
                    continue
                try:
                    st = ent.stat()
                    entries.append((ent.name, st.st_mtime_ns, st.st_size))
                except OSError:
                    continue
    except OSError:
        return ()
    entries.sort()
    return tuple(entries)


def _clean_text(val: Any, field_name: str, *, allow_empty: bool = True, no_single_quote: bool = True) -> str:
    if val is None:
        s = ""
    else:
        s = str(val).strip()
    if not s and not allow_empty:
        raise PresetError(f"{field_name} is required")
    if any(ord(ch) < 32 for ch in s):
        raise PresetError(f"{field_name} must not contain control characters")
    if no_single_quote and "'" in s:
        raise PresetError(f"{field_name} must not contain single quotes")
    return s


def _validate_url(val: Any, field_name: str, *, required: bool = False) -> str:
    s = _clean_text(val, field_name, allow_empty=not required)
    if not s:
        return ""
    if not _URL_RE.match(s):
        raise PresetError(f"{field_name} must be a valid http(s) URL without whitespace or quotes")
    return s


def _validate_sha256(val: Any, field_name: str) -> str:
    s = _clean_text(val, field_name, allow_empty=True)
    if s and not _SHA256_RE.match(s):
        raise PresetError(f"{field_name} must be a 64-character hex SHA-256 digest")
    return s.lower()


def _parse_aliases(raw: Any, owner: str) -> tuple[str, ...]:
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        raise PresetError(f"{owner}.aliases must be a list of strings")
    out: list[str] = []
    seen: set[str] = set()
    for a in items:
        low = a.lower()
        if low in RESERVED_QUANTS:
            raise PresetError(f"{owner}.aliases cannot use reserved name {low!r}")
        if not _SAFE_ALIAS_RE.match(low):
            raise PresetError(f"{owner}.aliases contains invalid alias {a!r} (allowed: letters, digits, ., _, -)")
        if low not in seen:
            seen.add(low)
            out.append(low)
    return tuple(out)


def _parse_ui(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {}
    if "featured" in raw:
        out["featured"] = bool(raw["featured"])
    if "order" in raw and raw["order"] not in (None, ""):
        out["order"] = int(raw["order"])
    for key in ("title", "code", "mode", "eta", "speed", "metric", "desc", "badge"):
        if key in raw and raw[key] is not None:
            txt = str(raw[key]).strip()
            if txt:
                out[key] = txt
    return out


def validate_pack_entry(
    quant_key: str,
    raw: dict[str, Any],
    *,
    source: str,
    source_file: str = "",
    known_models: set[str] | None = None,
    allow_upstream_override: bool = True,
) -> PackPreset:
    if not isinstance(raw, dict):
        raise PresetError(f"pack {quant_key!r} must be a table/object")
    q = str(quant_key).strip().lower()
    if not _SLUG_RE.match(q):
        raise PresetError(f"invalid pack preset id {quant_key!r} (use 1-48 lowercase letters, digits, ., _, -)")
    if q in RESERVED_QUANTS:
        raise PresetError(f"pack preset id {q!r} is reserved")
    if not allow_upstream_override and q in UPSTREAM_BASE_QUANTS:
        raise PresetError(f"pack preset id {q!r} conflicts with an upstream built-in quant; choose another id")

    family = str(raw.get("family", "deepseek41")).strip().lower().replace("_", "-") or "deepseek41"
    valid_fams = set(BASE_MODELS) | (known_models or set())
    if family not in valid_fams:
        raise PresetError(f"pack {q!r}: unknown model family {family!r} (expected {', '.join(sorted(valid_fams))})")

    url = _validate_url(raw.get("url"), f"packs.{q}.url", required=True)
    default_alias = (
        f"Mistral-5-Flash-{q.upper()}" if family == "mistral5-flash" else f"DeepSeek-V4.1-Flash-{q.upper()}"
    )
    model_alias = _clean_text(raw.get("model_alias") or default_alias, f"packs.{q}.model_alias", allow_empty=False)
    aliases = _parse_aliases(raw.get("aliases"), f"packs.{q}")

    try:
        size_gb = int(raw.get("size_gb") or 0)
        kld = None if raw.get("kld") in (None, "") else float(raw["kld"])
        top1 = None if raw.get("top1") in (None, "") else float(raw["top1"])
        speed = float(raw.get("estimated_speed_tok_s") or 0.0)
        timeout_s = int(raw.get("boot_timeout_s") or 0)
    except (TypeError, ValueError) as e:
        raise PresetError(f"pack {q!r}: invalid numeric metadata: {e}") from e

    if not (0 <= size_gb <= 4096):
        raise PresetError(f"pack {q!r}: size_gb must be 0..4096")
    if kld is not None and not (0.0 <= kld <= 100.0):
        raise PresetError(f"pack {q!r}: kld must be 0..100")
    if top1 is not None and not (0.0 <= top1 <= 100.0):
        raise PresetError(f"pack {q!r}: top1 must be 0..100")
    if not (0.0 <= speed <= 5000.0):
        raise PresetError(f"pack {q!r}: estimated_speed_tok_s must be 0..5000")
    if timeout_s != 0 and not (60 <= timeout_s <= 7200):
        raise PresetError(f"pack {q!r}: boot_timeout_s must be 0 or 60..7200")

    boot_eta = _clean_text(raw.get("boot_eta"), f"packs.{q}.boot_eta")
    description = _clean_text(raw.get("description"), f"packs.{q}.description")
    ablit_url = _validate_url(raw.get("abliteration_url"), f"packs.{q}.abliteration_url", required=False)
    ablit_sha = _validate_sha256(raw.get("abliteration_sha256"), f"packs.{q}.abliteration_sha256")
    if ablit_url and not ablit_sha:
        raise PresetError(
            f"packs.{q}.abliteration_sha256 is required (64-character hex SHA-256) when abliteration_url is set"
        )
    ui = _parse_ui(raw.get("ui"))

    return PackPreset(
        quant=q,
        family=family,
        url=url,
        model_alias=model_alias,
        aliases=aliases,
        size_gb=size_gb,
        kld=kld,
        top1=top1,
        estimated_speed_tok_s=speed,
        boot_eta=boot_eta,
        boot_timeout_s=timeout_s,
        description=description,
        abliteration_url=ablit_url,
        abliteration_sha256=ablit_sha,
        ui=ui,
        source=source,
        source_file=source_file,
    )


def validate_model_entry(
    model_key: str,
    raw: dict[str, Any],
    *,
    source: str,
    source_file: str = "",
    allow_upstream_override: bool = True,
) -> ModelPreset:
    """Validates a `[models.<id>]` preset table.

    Built-in upstream base models (`deepseek41`, `mistral5-flash`) cannot be overridden by preset overlays.
    """
    if not isinstance(raw, dict):
        raise PresetError(f"model {model_key!r} must be a table/object")
    name = str(model_key).strip().lower().replace("_", "-")
    if not _SLUG_RE.match(name):
        raise PresetError(f"invalid model preset id {model_key!r}")
    if not allow_upstream_override and name in BASE_MODELS:
        raise PresetError(f"model preset id {name!r} conflicts with an upstream base model; choose another id")
    aliases = _parse_aliases(raw.get("aliases"), f"models.{name}")
    basalt_repo = _validate_url(raw.get("basalt_repo"), f"models.{name}.basalt_repo", required=False)
    basalt_ref = _clean_text(raw.get("basalt_ref"), f"models.{name}.basalt_ref")
    if basalt_ref and not _REF_RE.match(basalt_ref):
        raise PresetError(f"models.{name}.basalt_ref contains invalid characters")
    basalt_commit = _clean_text(raw.get("basalt_commit"), f"models.{name}.basalt_commit")
    basalt_models = _clean_text(raw.get("basalt_models"), f"models.{name}.basalt_models")
    prebuilt_url = _validate_url(raw.get("prebuilt_url"), f"models.{name}.prebuilt_url", required=False)
    prebuilt_sha = _validate_sha256(raw.get("prebuilt_sha256"), f"models.{name}.prebuilt_sha256")
    if prebuilt_url and not prebuilt_sha:
        raise PresetError(
            f"models.{name}.prebuilt_sha256 is required (64-character hex SHA-256) when prebuilt_url is set"
        )
    pack_url = _validate_url(raw.get("pack_url"), f"models.{name}.pack_url", required=False)
    model_alias = _clean_text(raw.get("model_alias"), f"models.{name}.model_alias")
    default_quant = _clean_text(raw.get("default_quant"), f"models.{name}.default_quant").lower()
    boot_eta = _clean_text(raw.get("boot_eta"), f"models.{name}.boot_eta")
    description = _clean_text(raw.get("description"), f"models.{name}.description")
    try:
        default_spec = int(raw.get("default_spec", 4))
        size_gb = int(raw.get("size_gb") or 0)
        speed = float(raw.get("estimated_speed_tok_s") or 0.0)
        timeout_s = int(raw.get("boot_timeout_s") or 0)
    except (TypeError, ValueError) as e:
        raise PresetError(f"model {name!r}: invalid numeric metadata: {e}") from e
    if not (0 <= default_spec <= 8):
        raise PresetError(f"model {name!r}: default_spec must be 0..8")
    if timeout_s != 0 and not (60 <= timeout_s <= 7200):
        raise PresetError(f"model {name!r}: boot_timeout_s must be 0 or 60..7200")

    return ModelPreset(
        name=name,
        aliases=aliases,
        experimental=bool(raw.get("experimental", False)),
        basalt_repo=basalt_repo,
        basalt_ref=basalt_ref,
        basalt_commit=basalt_commit,
        basalt_models=basalt_models,
        zero_patch=bool(raw.get("zero_patch", False)),
        prebuilt_url=prebuilt_url,
        prebuilt_sha256=prebuilt_sha,
        pack_url=pack_url,
        model_alias=model_alias,
        default_quant=default_quant,
        default_spec=default_spec,
        size_gb=size_gb,
        estimated_speed_tok_s=speed,
        boot_eta=boot_eta,
        boot_timeout_s=timeout_s,
        description=description,
        source=source,
        source_file=source_file,
    )


def parse_preset_toml(
    text: str,
    *,
    source: str,
    source_file: str = "",
    known_models: set[str] | None = None,
    allow_upstream_override: bool = True,
) -> tuple[dict[str, PackPreset], dict[str, ModelPreset]]:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise PresetError(f"TOML parse error: {e}") from e
    if not isinstance(raw, dict):
        raise PresetError("preset file root must be a TOML table")
    raw_models = raw.get("models") or {}
    raw_packs = raw.get("packs") or {}
    if not isinstance(raw_models, dict) or not isinstance(raw_packs, dict):
        raise PresetError("[packs] and [models] must be TOML tables")
    if not raw_models and not raw_packs:
        raise PresetError("preset TOML must define at least one [packs.<id>] or [models.<id>] entry")

    models: dict[str, ModelPreset] = {}
    all_models = set(BASE_MODELS) | (known_models or set())
    for mkey, mval in raw_models.items():
        mp = validate_model_entry(
            mkey,
            mval,
            source=source,
            source_file=source_file,
            allow_upstream_override=allow_upstream_override,
        )
        models[mp.name] = mp
        all_models.add(mp.name)

    packs: dict[str, PackPreset] = {}
    for pkey, pval in raw_packs.items():
        pp = validate_pack_entry(
            pkey,
            pval,
            source=source,
            source_file=source_file,
            known_models=all_models,
            allow_upstream_override=allow_upstream_override,
        )
        packs[pp.quant] = pp
    return packs, models


def _load_dir(
    directory: Path,
    *,
    source: str,
    packs: dict[str, PackPreset],
    models: dict[str, ModelPreset],
    errors: list[str],
) -> None:
    if not directory.is_dir():
        return
    # Pass 1: parse TOML files and preload all valid [models.*] IDs so pack files
    # that sort earlier alphabetically can reference models declared in later files.
    pending_files: list[tuple[Path, str]] = []
    preloaded_models: set[str] = set(models.keys())
    for path in sorted(directory.glob("*.toml")):
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
            raw = tomllib.loads(text)
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
            errors.append(f"{path.name}: {e}")
            continue
        pending_files.append((path, text))
        if isinstance(raw, dict) and isinstance(raw.get("models"), dict):
            for mkey, mval in raw["models"].items():
                try:
                    mp = validate_model_entry(
                        mkey,
                        mval,
                        source=source,
                        source_file=path.name,
                        allow_upstream_override=False,
                    )
                    preloaded_models.add(mp.name)
                except (PresetError, ValueError):
                    pass

    # Pass 2: validate each file atomically against the full set of known models.
    for path, text in pending_files:
        try:
            p_map, m_map = parse_preset_toml(
                text,
                source=source,
                source_file=path.name,
                known_models=preloaded_models,
                allow_upstream_override=False,
            )
            models.update(m_map)
            packs.update(p_map)
        except (OSError, PresetError, ValueError) as e:
            errors.append(f"{path.name}: {e}")


def load_presets(paths: Paths | None = None, *, user_dir: Path | None = None, builtin_dir: Path | None = None) -> PresetBundle:
    """Loads built-in and user preset overlays with mtime-based caching."""
    b_dir = (builtin_dir or BUILTIN_PRESETS_DIR).resolve()
    u_dir = resolve_user_presets_dir(paths=paths, user_dir=user_dir)
    sig = (str(b_dir), str(u_dir), _dir_signature(b_dir), _dir_signature(u_dir))
    with _CACHE_LOCK:
        global _CACHE_KEY, _CACHE_VALUE
        if _CACHE_KEY == sig and _CACHE_VALUE is not None:
            return _CACHE_VALUE

    packs: dict[str, PackPreset] = {}
    models: dict[str, ModelPreset] = {}
    errors: list[str] = []
    _load_dir(b_dir, source="builtin", packs=packs, models=models, errors=errors)
    _load_dir(u_dir, source="user", packs=packs, models=models, errors=errors)

    quant_aliases: dict[str, str] = {}
    for q, p in packs.items():
        quant_aliases[q] = q
        for alias in p.aliases:
            quant_aliases[alias] = q

    model_aliases: dict[str, str] = {}
    for m, mp in models.items():
        model_aliases[m] = m
        for alias in mp.aliases:
            model_aliases[alias] = m

    bundle = PresetBundle(
        packs=packs,
        models=models,
        quant_aliases=quant_aliases,
        model_aliases=model_aliases,
        user_dir=u_dir,
        errors=tuple(errors),
    )
    with _CACHE_LOCK:
        _CACHE_KEY = sig
        _CACHE_VALUE = bundle
    return bundle


def resolve_preset_quant(text: str, paths: Paths | None = None) -> str | None:
    key = str(text).strip().lower()
    if not key:
        return None
    bundle = load_presets(paths)
    found = bundle.quant_aliases.get(key)
    if found:
        return found
    for mp in bundle.models.values():
        if mp.default_quant and mp.default_quant == key:
            return mp.default_quant
    return None


def resolve_preset_model(text: str, paths: Paths | None = None) -> str | None:
    key = str(text).strip().lower().replace("_", "-")
    if not key:
        return None
    return load_presets(paths).model_aliases.get(key)


def family_quants(family: str, paths: Paths | None = None) -> tuple[str, ...]:
    """Returns ordered valid quant IDs for a model family (upstream + built-in + user + custom)."""
    fam = family.strip().lower().replace("_", "-")
    bundle = load_presets(paths)
    mp = bundle.models.get(fam)
    if fam == "mistral5-flash":
        base: tuple[str, ...] = BASE_MISTRAL5_QUANTS
        first = [q for q in base if q == "mxfp4"]
    elif fam == "deepseek41":
        base = BASE_DEEPSEEK_QUANTS
        first = [q for q in base if q == "stq-1.75"]
    else:
        base = (mp.default_quant, "custom") if (mp and mp.default_quant) else ("custom",)
        first = [mp.default_quant] if (mp and mp.default_quant) else []
    out: list[str] = []
    seen: set[str] = set()
    # Keep default quant first, then extra presets sorted by UI order, then remaining base quants, then custom last.
    middle_base = [q for q in base if q not in first and q != "custom"]
    extras = [p for p in bundle.packs.values() if p.family == fam]
    extras.sort(key=lambda p: (int(p.ui.get("order", 100)) if isinstance(p.ui.get("order"), int) else 100, p.quant))

    for q in first:
        if q not in seen:
            seen.add(q)
            out.append(q)
    for p in extras:
        if p.quant not in seen:
            seen.add(p.quant)
            out.append(p.quant)
    for q in middle_base:
        if q not in seen:
            seen.add(q)
            out.append(q)
    if "custom" not in seen:
        out.append("custom")
    return tuple(out)


def all_quants(paths: Paths | None = None) -> tuple[str, ...]:
    """Returns ordered union of all valid quant IDs across all families."""
    out: list[str] = []
    seen: set[str] = set()
    for fam in all_models(paths):
        for q in family_quants(fam, paths):
            if q != "custom" and q not in seen:
                seen.add(q)
                out.append(q)
    out.append("custom")
    return tuple(out)


def all_models(paths: Paths | None = None) -> tuple[str, ...]:
    bundle = load_presets(paths)
    out = list(BASE_MODELS)
    for m in bundle.models:
        if m not in out:
            out.append(m)
    return tuple(out)


def preset_model_alias(quant: str, paths: Paths | None = None) -> str:
    p = load_presets(paths).packs.get(quant.strip().lower())
    return p.model_alias if p else ""


def preset_model_default_alias(model: str, paths: Paths | None = None) -> str:
    mp = load_presets(paths).models.get(model.strip().lower().replace("_", "-"))
    return mp.model_alias if mp else ""


def preset_model_default_spec(model: str, paths: Paths | None = None) -> int | None:
    mp = load_presets(paths).models.get(model.strip().lower().replace("_", "-"))
    return mp.default_spec if mp is not None else None


def preset_boot_eta(quant: str, paths: Paths | None = None) -> str:
    q = quant.strip().lower()
    p = load_presets(paths).packs.get(q)
    if p and p.boot_eta:
        return p.boot_eta
    defaults = {
        "stq-1.75": "~2.5-3 min",
        "ud-iq1_m": "~1.5-2 min",
        "1017-ud-iq1_m": "~1.5-2 min",
        "ud-iq2_xxs": "~2-3 min",
        "mxfp4": "~12-15 min",
    }
    return defaults.get(q, "")


def preset_boot_timeout_s(quant: str, paths: Paths | None = None, *, model: str = "") -> int:
    q = quant.strip().lower()
    bundle = load_presets(paths)
    p = bundle.packs.get(q)
    if p and p.boot_timeout_s > 0:
        return p.boot_timeout_s
    if model:
        mp = bundle.models.get(model.strip().lower().replace("_", "-"))
        if mp and mp.boot_timeout_s > 0:
            return mp.boot_timeout_s
    if q == "custom":
        return 2400
    if q == "mxfp4":
        return 1800
    return 0


def _toml_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        return str(int(val)) if val == int(val) else f"{val:g}"
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_scalar(x) for x in val) + "]"
    return json.dumps(str(val), ensure_ascii=False)


def dump_pack_preset_toml(packs: list[PackPreset]) -> str:
    """Serializes one or more PackPreset objects to clean TOML."""
    lines = ["# User model preset(s) for basalt-colab", ""]
    for p in packs:
        key = json.dumps(p.quant)
        lines.append(f"[packs.{key}]")
        lines.append(f"family = {_toml_scalar(p.family)}")
        if p.aliases:
            lines.append(f"aliases = {_toml_scalar(list(p.aliases))}")
        lines.append(f"url = {_toml_scalar(p.url)}")
        lines.append(f"model_alias = {_toml_scalar(p.model_alias)}")
        if p.size_gb:
            lines.append(f"size_gb = {_toml_scalar(p.size_gb)}")
        if p.kld is not None:
            lines.append(f"kld = {_toml_scalar(p.kld)}")
        if p.top1 is not None:
            lines.append(f"top1 = {_toml_scalar(p.top1)}")
        if p.estimated_speed_tok_s:
            lines.append(f"estimated_speed_tok_s = {_toml_scalar(p.estimated_speed_tok_s)}")
        if p.boot_eta:
            lines.append(f"boot_eta = {_toml_scalar(p.boot_eta)}")
        if p.boot_timeout_s:
            lines.append(f"boot_timeout_s = {_toml_scalar(p.boot_timeout_s)}")
        if p.abliteration_url:
            lines.append(f"abliteration_url = {_toml_scalar(p.abliteration_url)}")
        if p.abliteration_sha256:
            lines.append(f"abliteration_sha256 = {_toml_scalar(p.abliteration_sha256)}")
        if p.description:
            lines.append(f"description = {_toml_scalar(p.description)}")
        if p.ui:
            lines.append("")
            lines.append(f"[packs.{key}.ui]")
            for uk, uv in p.ui.items():
                lines.append(f"{uk} = {_toml_scalar(uv)}")
        lines.append("")
    return "\n".join(lines)


def _safe_preset_path(user_dir: Path, stem: str) -> Path:
    slug = re.sub(r"[^a-z0-9._-]+", "-", stem.strip().lower()).strip(".-")
    if not slug:
        raise PresetError("preset filename must contain letters or digits")
    if not slug.endswith(".toml"):
        slug = slug + ".toml"
    user_dir.mkdir(parents=True, exist_ok=True)
    target = (user_dir / slug).resolve()
    if target.parent != user_dir.resolve():
        raise PresetError("invalid preset filename")
    return target


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def save_user_pack_preset(paths: Paths, pack_data: dict[str, Any]) -> PackPreset:
    """Validates and saves/updates a single user pack preset into `<presets_dir>/<quant>.toml`."""
    quant_id = str(pack_data.get("quant", "")).strip().lower()
    if not quant_id:
        raise PresetError("pack preset 'quant' id is required")
    existing_bundle = load_presets(paths)
    prev = existing_bundle.packs.get(quant_id)
    if prev and prev.source == "builtin":
        raise PresetError(f"cannot overwrite built-in preset {quant_id!r} via UI; pick a new preset id")

    # Preserve existing user file if editing an entry inside a multi-pack user file
    user_dir = resolve_user_presets_dir(paths=paths)
    preset = validate_pack_entry(
        quant_id,
        pack_data,
        source="user",
        source_file=prev.source_file if (prev and prev.source == "user" and prev.source_file) else f"{quant_id}.toml",
        known_models=set(existing_bundle.models.keys()),
        allow_upstream_override=False,
    )

    if prev and prev.source == "user" and prev.source_file:
        target = _safe_preset_path(user_dir, prev.source_file)
        if target.is_file():
            try:
                old_packs, old_models = parse_preset_toml(
                    target.read_text(encoding="utf-8"),
                    source="user",
                    source_file=target.name,
                    known_models=set(existing_bundle.models.keys()),
                )
            except (OSError, UnicodeDecodeError, PresetError):
                old_packs, old_models = {}, {}
            if old_models:
                raise PresetError(
                    f"preset {quant_id!r} lives in {target.name} alongside [models.*] definitions; "
                    f"edit {target} directly instead of overwriting via the single-pack form"
                )
            if len(old_packs) >= 1:
                old_packs[preset.quant] = preset
                _write_atomic(target, dump_pack_preset_toml(list(old_packs.values())))
                invalidate_preset_cache()
                return preset

    target = _safe_preset_path(user_dir, quant_id)
    preset = PackPreset(
        **{**{k: getattr(preset, k) for k in PackPreset.__dataclass_fields__}, "source_file": target.name}
    )
    _write_atomic(target, dump_pack_preset_toml([preset]))
    invalidate_preset_cache()
    return preset


def import_user_preset_toml(paths: Paths, toml_text: str, *, name: str = "") -> list[str]:
    """Validates a raw TOML preset snippet and saves it into `<presets_dir>/<name>.toml`."""
    existing = load_presets(paths)
    packs, models = parse_preset_toml(
        toml_text,
        source="user",
        source_file=name or "imported.toml",
        known_models=set(existing.models.keys()),
        allow_upstream_override=False,
    )
    for q in packs:
        prev = existing.packs.get(q)
        if prev and prev.source == "builtin":
            raise PresetError(f"TOML pack id {q!r} conflicts with built-in preset; rename it before importing")
    for m in models:
        prev_m = existing.models.get(m)
        if prev_m and prev_m.source == "builtin":
            raise PresetError(f"TOML model id {m!r} conflicts with built-in preset; rename it before importing")

    stem = name.strip() or (next(iter(packs)) if packs else next(iter(models)))
    user_dir = resolve_user_presets_dir(paths=paths)
    target = _safe_preset_path(user_dir, stem)
    if target.is_file():
        try:
            old_packs, old_models = parse_preset_toml(
                target.read_text(encoding="utf-8"),
                source="user",
                source_file=target.name,
                known_models=set(existing.models.keys()),
            )
        except (OSError, UnicodeDecodeError, PresetError):
            old_packs, old_models = {}, {}
        clobbered = (set(old_packs) - set(packs)) | (set(old_models) - set(models))
        if clobbered:
            raise PresetError(
                f"preset file {target.name!r} already exists with other presets ({', '.join(sorted(clobbered))}); "
                "choose a different filename"
            )
    _write_atomic(target, toml_text.strip() + "\n")
    invalidate_preset_cache()
    return list(packs.keys()) + list(models.keys())


def delete_user_pack_preset(paths: Paths, quant: str) -> bool:
    """Deletes a user-defined pack preset; refuses deleting built-in or upstream presets."""
    q = str(quant).strip().lower()
    bundle = load_presets(paths)
    target_preset = bundle.packs.get(q)
    if target_preset is None:
        raise PresetError(f"preset {q!r} not found")
    if target_preset.source != "user":
        raise PresetError(f"cannot delete {target_preset.source} preset {q!r}; only user presets can be deleted")

    user_dir = resolve_user_presets_dir(paths=paths)
    target = _safe_preset_path(user_dir, target_preset.source_file or f"{q}.toml")
    if not target.is_file():
        invalidate_preset_cache()
        return False

    try:
        old_packs, old_models = parse_preset_toml(
            target.read_text(encoding="utf-8"),
            source="user",
            source_file=target.name,
            known_models=set(bundle.models.keys()),
        )
    except (OSError, UnicodeDecodeError, PresetError):
        target.unlink(missing_ok=True)
        invalidate_preset_cache()
        return True

    old_packs.pop(q, None)
    if not old_packs and not old_models:
        target.unlink(missing_ok=True)
    elif not old_models:
        _write_atomic(target, dump_pack_preset_toml(list(old_packs.values())))
    else:
        raise PresetError(f"{target.name} also defines [models.*]; edit that file manually to remove {q!r}")
    invalidate_preset_cache()
    return True
