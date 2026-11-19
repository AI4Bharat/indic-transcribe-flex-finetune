"""Compose, default, hash and redact run configs (OmegaConf; no Hydra runtime needed)."""
from __future__ import annotations

import hashlib
import json
import re
from importlib import resources
from pathlib import Path
from typing import Iterable

from omegaconf import DictConfig, OmegaConf

from ..errors import ConfigError

ALLOWED_TOP = {"run", "runtime", "base_model", "regime", "preset", "recipe", "recipe_table", "data",
               "flex", "tokenizer", "adapter", "lora", "optim", "train", "spec_augment", "trainer",
               "model_overrides", "security", "logging", "cluster", "_meta"}
_SECRET = re.compile(r"(token|secret|password|api_?key|passwd|credential)", re.I)


def _cfg_dir() -> Path:
    return Path(str(resources.files("indic_transcribe_finetune") / "configs"))


def _group(group: str, name: str) -> DictConfig:
    p = _cfg_dir() / group / f"{name}.yaml"
    if not p.is_file():
        avail = sorted(x.stem for x in (_cfg_dir() / group).glob("*.yaml"))
        raise ConfigError(f"unknown {group} {name!r}; available: {avail}")
    return OmegaConf.load(p)


def load_config(base: str, regime: str, preset: str, recipe: str = "mid", cluster: str | None = None,
                files: Iterable[str | Path] = (), sets: Iterable[str] = ()) -> DictConfig:
    parts = [OmegaConf.load(_cfg_dir() / "config.yaml"), _group("base_model", base), _group("regime", regime),
             _group("preset", preset), _group("recipe", recipe)]
    if cluster:
        parts.append(_group("cluster", cluster))
    parts += [OmegaConf.load(f) for f in files]
    if sets:
        parts.append(OmegaConf.from_dotlist(list(sets)))
    cfg = OmegaConf.merge(*parts)
    unknown = sorted(set(cfg.keys()) - ALLOWED_TOP)
    if unknown:
        raise ConfigError(f"unknown top-level config keys {unknown}; allowed: {sorted(ALLOWED_TOP)}")
    bad = _unknown_nested(OmegaConf.load(_cfg_dir() / "config.yaml"), cfg)
    if bad:
        raise ConfigError(f"unknown config key(s) {bad} (a typo would be silently ignored); see docs/finetune/configuration.md")
    return apply_recipe_defaults(cfg)


def _unknown_nested(default, cfg, path="") -> list[str]:
    """Keys present in ``cfg`` but absent from the defaults, recursively, where the default is a non-empty mapping
    (empty / null defaults such as ``data.gate.manifest_files`` or ``model_overrides`` are free-form)."""
    out = []
    if not (OmegaConf.is_dict(default) and len(default) and OmegaConf.is_dict(cfg)):
        return out
    known = set(default.keys())
    for k in cfg.keys():
        if k not in known:
            if path:          # top-level group sections (base_model, regime, preset, recipe_table, cluster) are checked by their own files
                out.append(f"{path}{k}")
        elif not OmegaConf.is_missing(default, k):
            out += _unknown_nested(default[k], cfg[k], f"{path}{k}.")
    return out


def apply_recipe_defaults(cfg: DictConfig) -> DictConfig:
    """Fill optim.lr / warmup / max_steps / val interval from the recipe table when left null."""
    tbl = cfg.get("recipe_table")
    name = cfg.regime.name
    if tbl is None:
        return cfg
    if cfg.optim.lr is None:
        cfg.optim.lr = tbl.lr[name]
    if cfg.optim.sched.warmup_ratio is None:
        cfg.optim.sched.warmup_ratio = tbl.warmup_ratio
    if cfg.train.max_steps is None and cfg.train.max_epochs is None:
        cfg.train.max_steps = tbl.max_steps
    if cfg.train.val_check_interval is None:
        # Lightning counts val_check_interval in BATCHES per epoch (not optimizer steps, and one step is accum_grad_batches
        # batches), so max_steps // 10 batches is always <= max_steps // 10 steps: short runs validate (and keep a best
        # checkpoint) at least once; long runs keep the recipe-table cadence.
        interval = int(tbl.val_check_interval)
        if cfg.train.max_steps:
            interval = min(interval, max(1, int(cfg.train.max_steps) // 10))
        cfg.train.val_check_interval = interval
    return cfg


def to_plain(cfg: DictConfig) -> dict:
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)


def config_hash(cfg: DictConfig) -> str:
    """sha256 of the canonical redacted resolved config (run.name/output_dir included on purpose)."""
    plain = redact(to_plain(cfg))
    plain.pop("_meta", None)
    return hashlib.sha256(json.dumps(plain, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def redact(obj):
    if isinstance(obj, dict):
        return {k: ("<redacted>" if _SECRET.search(str(k)) and v else redact(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v) for v in obj]
    return obj


def compute_model_overrides(cfg: DictConfig) -> dict:
    """Mutable NeMo model-config sections derived from the run config (user model_overrides win)."""
    d, p = cfg.data, cfg.preset
    train_ds = {"use_lhotse": True, "prompt_format": cfg.base_model.prompt_format, "lang_field": "target_lang",
                "text_field": "text", "max_duration": p.max_duration, "batch_duration": p.batch_duration,
                "batch_size": p.max_cuts, "shuffle": True, "num_workers": 4, "seed": cfg.run.seed,
                "bucketing_strategy": "fully_randomized", "pretokenize": True}
    if d.manifest_filepath is not None:
        train_ds["manifest_filepath"] = d.manifest_filepath
    if d.tarred.tarred_audio_filepaths is not None:  # NeMo tarred = manifest + tar paths
        train_ds["tarred_audio_filepaths"] = d.tarred.tarred_audio_filepaths
        train_ds["manifest_filepath"] = d.tarred.manifest_filepath
    if d.shar_path is not None:
        train_ds["shar_path"] = d.shar_path
    if d.input_cfg is not None:
        train_ds["input_cfg"] = d.input_cfg
    # the released config's own train_ds may say is_tarred: true; the lhotse tarred path needs both keys
    train_ds["is_tarred"] = d.tarred.tarred_audio_filepaths is not None
    if not train_ds["is_tarred"]:
        train_ds["tarred_audio_filepaths"] = None
    train_ds = {k: (OmegaConf.to_container(v) if OmegaConf.is_config(v) else v) for k, v in train_ds.items()}
    val = {"use_lhotse": True, "prompt_format": cfg.base_model.prompt_format, "lang_field": "target_lang",
           "manifest_filepath": OmegaConf.to_container(d.validation_manifest)
           if OmegaConf.is_config(d.validation_manifest) else d.validation_manifest,
           "batch_duration": p.batch_duration, "batch_size": p.max_cuts, "shuffle": False, "num_workers": 2}
    ov = {
        "train_ds": train_ds, "validation_ds": val,
        "optim": {"name": cfg.optim.name, "lr": cfg.optim.lr, "betas": list(cfg.optim.betas), "eps": cfg.optim.eps,
                  "weight_decay": cfg.optim.weight_decay,
                  "sched": {"name": cfg.optim.sched.name, "warmup_ratio": cfg.optim.sched.warmup_ratio, "warmup_steps": None,
                            "min_lr": cfg.optim.lr * cfg.optim.sched.min_lr_ratio,
                            "max_steps": cfg.train.max_steps}},
        "spec_augment": OmegaConf.to_container(cfg.spec_augment),
    }
    user = OmegaConf.to_container(cfg.model_overrides) if cfg.get("model_overrides") else {}
    return OmegaConf.to_container(OmegaConf.merge(OmegaConf.create(ov), OmegaConf.create(user)))
