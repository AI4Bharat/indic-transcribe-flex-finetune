"""Preflight validation of a resolved config. Pure Python; raises ConfigError/PreflightError."""
from __future__ import annotations

from omegaconf import DictConfig, OmegaConf

from ..adapters import contracts
from ..errors import ConfigError, PreflightError

SOURCES = ("manifest_filepath", "tarred", "shar_path", "input_cfg")
#: static registry for ``_target_`` (D-24). Anything else hard-fails.
TARGET_REGISTRY = frozenset({"itf.callbacks.MacroAvgWER", "itf.callbacks.RunManifestCallback"})


def _walk_targets(node, path=""):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "_target_":
                yield path, v
            else:
                yield from _walk_targets(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _walk_targets(v, f"{path}[{i}]")


def check_targets(cfg: DictConfig) -> None:
    plain = OmegaConf.to_container(cfg, resolve=False)
    for path, tgt in _walk_targets(plain):
        if tgt not in TARGET_REGISTRY:
            raise ConfigError(f"{path}._target_ = {tgt!r} is not in the static registry "
                              f"{sorted(TARGET_REGISTRY)} (security.hydra_target_policy=registry_only)")


def _is_set(data, key) -> bool:
    v = data.get(key)
    if key == "tarred":
        return bool(v) and any(x is not None for x in v.values())
    return v is not None


def check_data_source(data: DictConfig) -> str:
    """Exactly one of manifest_filepath | tarred | shar_path | input_cfg (else ConfigError)."""
    set_ = [k for k in SOURCES if _is_set(data, k)]
    if len(set_) != 1:
        raise ConfigError(f"exactly one data source must be set among {list(SOURCES)}; found {set_ or 'none'}")
    if set_[0] == "tarred":
        t = data.tarred
        if t.get("tarred_audio_filepaths") is None or t.get("manifest_filepath") is None:
            raise ConfigError("data.tarred needs both tarred_audio_filepaths and manifest_filepath")
    return set_[0]


def check_flex_preflight(cfg: DictConfig) -> list[str]:
    """D-18: flex native-only fine-tuning is an error unless a documented exception applies.

    Returns flags to stamp into the run manifest (e.g. ['flex_modes_unverified']).
    """
    if cfg.base_model.family != "flex":
        return []
    f, share = cfg.flex, dict(cfg.data.get("mode_share") or {})
    exc = f.preservation_exception
    if exc not in ("none", "frozen_decoder_with_replay", "teacher_consistency", "uncertified"):
        raise ConfigError(f"flex.preservation_exception={exc!r} invalid")
    if not f.require_all_modes and exc == "none":
        raise ConfigError("flex.require_all_modes=false is not allowed without a preservation_exception")
    ok_modes = (share.get("itn", 0) >= f.itn_replay_min_ratio
                and share.get("romanized", 0) >= f.romanized_replay_min_ratio
                and share.get("itn", 0) + share.get("romanized", 0) >= f.mode_replay_min_ratio)
    if exc == "uncertified":
        return ["flex_modes_unverified"]
    if exc == "teacher_consistency":
        return []  # v1.1 mechanism; accepted as declared, certification still required downstream
    if exc == "frozen_decoder_with_replay":
        if cfg.regime.trains_decoder:
            raise PreflightError("frozen_decoder_with_replay requires a regime that does not train the decoder "
                                 f"(regime {cfg.regime.name} does)")
        if not ok_modes:
            raise PreflightError("frozen_decoder_with_replay still requires ITN/romanized replay "
                                 f"(>= {f.itn_replay_min_ratio}/{f.romanized_replay_min_ratio}); got mode_share={share}")
        return []
    if not ok_modes:
        raise PreflightError(
            "native-only (or insufficient mode replay) fine-tuning of Flex would erase the ITN/romanized "
            f"modes (D-18). mode_share={share}; need itn>={f.itn_replay_min_ratio}, "
            f"romanized>={f.romanized_replay_min_ratio}, itn+romanized>={f.mode_replay_min_ratio}. "
            "Add replay data, use a decoder-frozen regime with replay, or set "
            "flex.preservation_exception=uncertified (export is stamped flex_modes_unverified).")
    return []


def check_modes(cfg: DictConfig) -> None:
    known = contracts.modes()
    for m in (cfg.data.get("mode_share") or {}):
        if m not in known:
            raise ConfigError(f"data.mode_share has unknown mode {m!r}; public modes: {sorted(known)}")
        if m not in contracts.model_modes(cfg.base_model.family) and cfg.get("data").mode_share[m]:
            raise ConfigError(f"mode {m!r} is not supported by base model family {cfg.base_model.family}")
    bad_langs = [l for l in cfg.data.get("languages") or [] if l not in contracts.languages(cfg.base_model.family)]
    if bad_langs:
        raise ConfigError(f"data.languages not supported by {cfg.base_model.family} (registry source={contracts.SOURCE}): {bad_langs}")


def validate(cfg: DictConfig) -> dict:
    """Run all config-level preflight checks. Returns {'data_source':..., 'flags':[...], 'warnings':[...]}."""
    missing = [k for k in ("base_model", "regime", "preset") if OmegaConf.is_missing(cfg, k)]
    if OmegaConf.is_missing(cfg.run, "name"):
        missing.append("run.name")
    if missing:
        raise ConfigError(f"missing required config values: {missing}")
    warnings = []
    if cfg.tokenizer.extension.enabled:
        raise ConfigError("tokenizer.extension.enabled=true: automatic extension is not available in v1 (D-19; v1.1)")
    if cfg.lora.enabled:
        raise ConfigError("lora.enabled=true: LoRA is not shipped in v1 (D-20); use regime adapter_linear")
    if cfg.security.hydra_target_policy != "registry_only":
        raise ConfigError("security.hydra_target_policy must be registry_only")
    if cfg.tokenizer.expected_vocab_size != cfg.base_model.vocab_size:
        raise ConfigError("tokenizer.expected_vocab_size differs from base_model.vocab_size")
    check_targets(cfg)
    src = check_data_source(cfg.data)
    vm = cfg.data.get("validation_manifest")
    if not vm or (OmegaConf.is_config(vm) and len(vm) == 0):
        raise PreflightError("data.validation_manifest is required: a non-empty DEV/validation manifest (never a TEST split); "
                             "it drives the monitored checkpoint (val_wer / val_wer_avg)")
    check_modes(cfg)
    flags = check_flex_preflight(cfg)
    if cfg.regime.name == "adapter_linear" and not cfg.adapter.enabled:
        raise ConfigError("regime adapter_linear requires adapter.enabled=true")
    if cfg.preset.regime_hint != cfg.regime.name:
        warnings.append(f"preset {cfg.preset.name} is tuned for regime {cfg.preset.regime_hint}, "
                        f"not {cfg.regime.name}; run `itf profile-oom` before long runs")
    if not cfg.preset.get("verified", False):
        warnings.append(f"preset {cfg.preset.name} is unverified on real hardware (conservative start)")
    if cfg.optim.lr is None:
        raise ConfigError("optim.lr unresolved")
    return {"data_source": src, "flags": flags, "warnings": warnings}
