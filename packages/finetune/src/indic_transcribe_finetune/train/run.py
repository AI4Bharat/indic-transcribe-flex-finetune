"""Training entry point wrapping NeMo ``speech_to_text_aed.py`` semantics.

Semantics kept from the lab script: init from a released .nemo (weights restored, tokenizer
embedded), lhotse dataloading, exp_manager checkpointing/resume, ``val_wer_avg`` macro callback
sorted so ModelCheckpoint runs last, Lightning reading the launcher's env (torchrun or Slurm).
All NeMo / torch / lightning imports are lazy: only this module's ``main`` needs them.

NEEDS NeMo/GPU verification: see tests/nemo and tests/gpu.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

from .. import run_manifest as rm
from ..config.resolve import load_config
from ..models.freezing import apply_regime
from .prepare import RunContext, prepare_run, write_contract_manifest


def make_macro_wer_callback():
    """Callback publishing ``val_wer_avg`` = mean of per-loader ``<name>_val_wer`` (lab behaviour)."""
    import lightning.pytorch as pl

    class MacroAvgWER(pl.Callback):
        def on_validation_end(self, trainer, pl_module):
            cm = trainer.callback_metrics
            vals = [float(v) for k, v in cm.items() if k.endswith("_val_wer")]   # one per named loader
            if not vals and "val_wer" in cm:                                     # single validation loader
                vals = [float(cm["val_wer"])]
            if vals:
                import torch   # self.log() is illegal in on_validation_end; ModelCheckpoint reads callback_metrics
                trainer.callback_metrics["val_wer_avg"] = torch.tensor(sum(vals) / len(vals))

    return MacroAvgWER()


def build_trainer(ctx: RunContext):
    import lightning.pytorch as pl
    from nemo.utils.exp_manager import exp_manager

    cfg = ctx.cfg
    t = cfg.trainer
    trainer = pl.Trainer(
        devices=t.devices, num_nodes=t.num_nodes, accelerator=t.accelerator, strategy=t.strategy,
        precision=cfg.preset.precision, max_steps=cfg.train.max_steps or -1,
        max_epochs=cfg.train.max_epochs or -1, accumulate_grad_batches=cfg.preset.accum_grad_batches,
        gradient_clip_val=cfg.optim.grad_clip, val_check_interval=cfg.train.val_check_interval,
        log_every_n_steps=t.log_every_n_steps, enable_checkpointing=False, logger=False,
        use_distributed_sampler=False)
    exp = OmegaConf.create({
        "explicit_log_dir": str(ctx.run_dir), "exp_dir": None, "name": cfg.run.name, "version": "",
        "create_wandb_logger": bool(cfg.logging.wandb.enabled),
        "wandb_logger_kwargs": {"project": cfg.logging.wandb.project, "entity": cfg.logging.wandb.entity},
        "resume_if_exists": cfg.run.resume != "never", "resume_ignore_no_checkpoint": True,
        "checkpoint_callback_params": {"dirpath": str(ctx.run_dir / "checkpoints"), "monitor": cfg.train.monitor,
                                      "mode": cfg.train.monitor_mode, "save_top_k": cfg.train.save_top_k,
                                      "always_save_nemo": False, "save_last": True},
        "max_time_per_run": None,
    })
    exp_manager(trainer, exp)
    # exp_manager moves pre-existing files of a fresh (non-resumed) log dir into run_N/: re-write run files
    if rm.is_rank_zero() and not (ctx.run_dir / rm.FILES["state"]).is_file():
        from .prepare import write_run_files
        write_run_files(ctx, ctx.gate, ctx.world_size, ctx.data_source)
    # lab behaviour: ModelCheckpoint must run after the callback that publishes val_wer_avg
    trainer.callbacks.append(make_macro_wer_callback())
    if cfg.train.monitor == "val_macro_wer":   # macro over (language, mode) validation loaders named <lang>-<mode>
        from ..guards.selection import make_selection_callback
        base = cfg.train.get("baseline_cell_wer")
        trainer.callbacks.append(make_selection_callback(OmegaConf.to_container(base) if base else None))
    trainer.callbacks.sort(key=lambda c: isinstance(c, pl.callbacks.ModelCheckpoint))   # NeMoModelCheckpoint subclasses it
    return trainer


def build_model(ctx: RunContext, trainer):
    from nemo.collections.asr.models import EncDecMultiTaskModel

    from ..compat.patches import set_max_token_len

    cfg = ctx.cfg
    model = EncDecMultiTaskModel.restore_from(ctx.model_info.path, trainer=trainer,
                                              strict=bool(cfg.base_model.strict))
    set_max_token_len(model)
    if cfg.adapter.enabled:
        add_adapters(model, cfg.adapter)
    report = apply_regime(model.named_parameters(), cfg.regime)
    report.write(ctx.run_dir / rm.FILES["params"])
    print(report.text())
    print(f"pinned {pin_frozen_batchnorm(model)} frozen BatchNorm modules to eval (running stats must not drift)")
    rm.update(ctx.run_dir, parameter_report={k: getattr(report, k) for k in ("total", "trainable", "fraction")})
    d = OmegaConf.create(ctx.model_cfg)
    model.setup_training_data(d.train_ds)
    model.setup_multiple_validation_data(d.validation_ds)
    model.setup_optimization(d.optim)
    return model


def pin_frozen_batchnorm(model) -> int:
    """BatchNorm running statistics are buffers: freezing parameters does not stop train-mode updates. Keep every
    BatchNorm whose parameters are all frozen in eval mode, surviving later ``model.train()`` calls."""
    from torch.nn.modules.batchnorm import _BatchNorm
    n = 0
    for m in model.modules():
        if isinstance(m, _BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()
            m.train = lambda mode=True, _m=m: _m
            n += 1
    return n


def add_adapters(model, acfg) -> None:
    """Residual bottleneck adapters on encoder and/or decoder layers (D-20); see models/itf_adapters.py
    (NeMo 3.1.0 Canary modules have no native adapter mixin)."""
    from ..models import itf_adapters
    n = itf_adapters.add_adapters(model, acfg)
    print(f"added {n} itf adapters ({list(acfg.locations)}, dim={acfg.dim})")


def run_training(ctx: RunContext):
    from ..compat import plugin

    cfg = ctx.cfg
    runtime = plugin.apply(allow_untested=cfg.runtime.allow_untested, flags=tuple(cfg.runtime.capabilities),
                           canonical=str(cfg.runtime.canonical.nemo), compatible=tuple(cfg.runtime.compatible_nemo))
    rt = rm.collect_runtime(runtime.nemo_version, cfg.runtime.allow_untested)
    rm.update(ctx.run_dir, status="running", runtime_status=runtime.status, capabilities=runtime.flags())
    write_contract_manifest(ctx, rt, ctx.gate)
    import lightning.pytorch as pl
    pl.seed_everything(cfg.run.seed, workers=True)
    trainer = build_trainer(ctx)
    model = build_model(ctx, trainer)
    try:
        trainer.fit(model, ckpt_path=str(ctx.resume_ckpt) if ctx.resume_ckpt else None)
    except BaseException:
        rm.update(ctx.run_dir, status="failed")
        write_contract_manifest(ctx, rt, ctx.gate)
        raise
    rm.update(ctx.run_dir, status="completed")
    write_contract_manifest(ctx, rt, ctx.gate, finalise=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m indic_transcribe_finetune.train.run")
    ap.add_argument("--config", required=True, help="resolved_config.yaml produced by `itf train`/`itf resolve`")
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    cfg = OmegaConf.load(a.config)
    ctx = prepare_run(cfg, a.model)
    run_training(ctx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
