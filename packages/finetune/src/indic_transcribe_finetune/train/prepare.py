"""CPU-only preflight for a training run: validate, verify model + gate, write run files."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from .. import __version__, run_manifest as rm
from ..config.resolve import compute_model_overrides, config_hash, redact, to_plain
from ..config.validate import validate
from ..data.gate import check_gate
from ..errors import PreflightError
from ..models.loader import derive_train_cfg, inspect_nemo, validate_model


@dataclass
class RunContext:
    cfg: DictConfig
    run_dir: Path
    model_info: object
    model_cfg: dict
    flags: list = field(default_factory=list)
    gate_state: str = "PASS"
    gate: object = None
    resume_ckpt: Path | None = None
    warnings: list = field(default_factory=list)


def resolve_model_path(cfg: DictConfig, model_path: str | None) -> str:
    p = model_path or cfg.base_model.get("local_path")
    if not p:
        raise PreflightError("no model file: pass --model or set base_model.local_path to the .nemo")
    return str(p)


def prepare_run(cfg: DictConfig, model_path: str | None = None, world_size: int | None = None,
                write: bool = True) -> RunContext:
    v = validate(cfg)
    warnings = list(v["warnings"])
    flags = list(v["flags"])
    info = inspect_nemo(resolve_model_path(cfg, model_path), family=cfg.base_model.family)
    warnings += validate_model(info, cfg.base_model)
    if not cfg.base_model.get("sha256"):
        flags.append("model_unverified")
    gate = check_gate(cfg.data.gate, family=cfg.base_model.family, tokenizer_hash=info.tokenizer_hash, prompt_schema_hash=info.prompt_schema_hash)
    if not gate.verified:
        flags.append("data_gate_unverified")
        warnings += [f"gate: {r}" for r in gate.reasons]
    model_cfg = derive_train_cfg(info.model_config, compute_model_overrides(cfg))

    run_dir = Path(cfg.run.output_dir) / cfg.run.name
    ws = world_size or rm.detect_world_size(
        int(cfg.get("cluster", {}).get("nodes", 1) * cfg.get("cluster", {}).get("gpus_per_node", 1))
        if cfg.get("cluster") and cfg.cluster.get("kind") == "slurm" else 1)
    resume = None
    manifest_path = run_dir / rm.FILES["state"]
    if cfg.run.resume != "never" and manifest_path.is_file():
        prev = rm.read(run_dir)
        if prev.get("resolved_config_sha256") != config_hash(cfg):
            raise PreflightError(f"run {cfg.run.name!r} exists with a different resolved config "
                                 f"({prev.get('resolved_config_sha256','?')[:12]} vs {config_hash(cfg)[:12]}); "
                                 "use a new run.name or restore the original config")
        if prev.get("world_size") != ws and not cfg.run.allow_world_size_change:
            raise PreflightError(f"resume refused: world size changed {prev.get('world_size')} -> {ws} "
                                 "(set run.allow_world_size_change=true only for a tested resharding path)")
        resume = rm.find_resume_ckpt(run_dir)
    elif cfg.run.resume not in ("auto", "never"):
        resume = Path(cfg.run.resume)
        if not resume.is_file():
            raise PreflightError(f"run.resume checkpoint not found: {resume}")
    ctx = RunContext(cfg, run_dir, info, model_cfg, flags, gate.state, gate, resume, warnings)
    ctx.world_size, ctx.data_source = ws, v["data_source"]
    if write and rm.is_rank_zero():
        write_run_files(ctx, gate, ws, v["data_source"])
    return ctx


def write_run_files(ctx: RunContext, gate, world_size: int, data_source: str) -> None:
    cfg, d = ctx.cfg, ctx.run_dir
    (d / rm.FILES["checkpoints"]).mkdir(parents=True, exist_ok=True)
    if cfg.run.save_resolved_config:
        (d / rm.FILES["config"]).write_text(OmegaConf.to_yaml(OmegaConf.create(redact(to_plain(cfg)))))
    (d / rm.FILES["model_config"]).write_text(OmegaConf.to_yaml(OmegaConf.create(ctx.model_cfg)))
    rm.write_json_atomic(d / rm.FILES["inputs"], {
        "gate_state": gate.state, "gate_reasons": gate.reasons, "attestation": gate.attestation,
        "model": ctx.model_info.summary()})
    sf = d / rm.FILES["state"]
    prev = rm.read(d) if sf.is_file() else {}
    rm.write_json_atomic(sf, {
        "schema": rm.STATE_SCHEMA, "layout": rm.LAYOUT, "run_name": cfg.run.name,
        "status": prev.get("status", "prepared"), "created_at": prev.get("created_at", rm.now_iso()),
        "updated_at": rm.now_iso(), "itf_version": __version__,
        "resolved_config_sha256": config_hash(cfg), "world_size": world_size,
        "regime": cfg.regime.name, "preset": cfg.preset.name, "data_source": data_source,
        "base_model_family": cfg.base_model.family, "flags": sorted(set(ctx.flags)), "warnings": ctx.warnings,
        "data_gate": {"state": gate.state, "reasons": gate.reasons, "attestation_sha256": gate.sha256},
        "parameter_report": prev.get("parameter_report"), "contract_valid": prev.get("contract_valid"),
        "contract_problems": prev.get("contract_problems"),
        "resume_from": str(ctx.resume_ckpt) if ctx.resume_ckpt else None, "files": rm.FILES,
    })


def output_modes(cfg) -> list[str]:
    from ..adapters import contracts
    share = [m for m, v in (cfg.data.get("mode_share") or {}).items() if v]
    if share:
        return share
    return ["native"] if cfg.base_model.family == "core" else list(contracts.model_modes("flex"))


def write_contract_manifest(ctx: RunContext, runtime: dict, gate, finalise: bool = False) -> list[str]:
    from ..adapters import contracts
    cfg = ctx.cfg
    return rm.write_manifest(ctx.run_dir, rm.build_manifest(
        run_name=cfg.run.name, config_sha256=config_hash(cfg), family=cfg.base_model.family,
        revision=cfg.base_model.get("revision"), nemo_sha256=ctx.model_info.sha256,
        tokenizer_hash=ctx.model_info.tokenizer_hash, prompt_schema_hash=ctx.model_info.prompt_schema_hash,
        runtime=runtime, gate=gate, regime=cfg.regime.name, output_modes=output_modes(cfg),
        flex_modes_unverified="flex_modes_unverified" in ctx.flags,
        checkpoints=rm.list_checkpoints(ctx.run_dir, with_sha256=finalise),
        contracts_sha256=cfg.runtime.get("contracts_sha256") or contracts.contracts_sha256(),
        created_at=rm.read(ctx.run_dir).get("created_at")))
