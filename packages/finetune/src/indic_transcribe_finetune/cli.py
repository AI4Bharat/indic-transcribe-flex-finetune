"""``itf`` command line. Subcommands needing NeMo import it lazily."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

from . import __version__
from indic_transcribe_contracts.hub import ModelFetchError

from .errors import ItfError

#: Single-model repositories set this to "core" or "flex" (written by the generator); it becomes the default of every
#: `--base` / `--family` / `--model` option. In the repository it is None and those options are required.
DEFAULT_FAMILY = "flex"


_MODEL_HELP = "path to a .nemo, `core` / `flex`, or `hf:bodhan-ai/indic-transcribe-core|flex` (downloaded + sha256-verified)"


def _model_opt(p, what, flag="--model", dest="model"):
    p.add_argument(flag, dest=dest, default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None,
                   help=f"{what}: " + _MODEL_HELP + (f" (default: {DEFAULT_FAMILY})" if DEFAULT_FAMILY else ""))


def _resolve(spec):
    """A --model value to a local .nemo path: `core` / `flex` / `hf:...` are fetched from the Hub, a path passes through."""
    from indic_transcribe_contracts.hub import resolve_model
    return resolve_model(spec)


def cmd_fetch_model(a):
    from indic_transcribe_contracts.hub import MODEL_PINS, fetch_model
    p = fetch_model(a.family, revision=a.revision, cache_dir=a.cache_dir)
    pin = MODEL_PINS[a.family]
    note = "sha256 verified against the pin" if (a.revision in (None, pin["revision"])) else "custom revision: not checked against the pin"
    print(p)
    print(f"# {a.family}: {pin['repo']} @ {a.revision or pin['revision']}; {note}", file=sys.stderr)


def _add_cfg_args(p):
    p.add_argument("--base", default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None, choices=["core", "flex"])
    p.add_argument("--regime", required=True)
    p.add_argument("--preset", required=True)
    p.add_argument("--recipe", default="mid")
    p.add_argument("--cluster", default=None)
    p.add_argument("--config", action="append", default=[], help="user YAML (repeatable)")
    p.add_argument("--set", action="append", default=[], dest="sets", metavar="KEY=VAL")


def _load(a):
    from .config.resolve import load_config
    return load_config(a.base, a.regime, a.preset, a.recipe, a.cluster, a.config, a.sets)


def cmd_resolve(a):
    from .config.resolve import config_hash, redact, to_plain
    cfg = _load(a)
    print(OmegaConf.to_yaml(OmegaConf.create(redact(to_plain(cfg)))))
    print(f"# resolved_config_sha256: {config_hash(cfg)}")


def cmd_validate(a):
    from .config.validate import validate
    cfg = _load(a)
    print(json.dumps(validate(cfg), indent=2))


def cmd_train(a):
    from .config.resolve import redact, to_plain
    from .launch.render import render
    from .train.prepare import prepare_run
    cfg = _load(a)
    from .compat import env
    model = _resolve(a.model or cfg.base_model.get("local_path") or cfg.base_model.family)
    if not a.dry_run and not a.launch:      # fail early, before anything is written
        env.require_nemo(cfg.runtime.get("allow_untested", False))
        env.require_gpu("training")
    ctx = prepare_run(cfg, model, write=True)
    for w in ctx.warnings:
        print("warning:", w, file=sys.stderr)
    print(f"run dir: {ctx.run_dir}  flags: {ctx.flags or 'none'}  gate: {ctx.gate_state}")
    if a.dry_run:
        return
    cfg_path = ctx.run_dir / "resolved_config.yaml"
    if a.launch and not cfg.get("cluster"):
        from .errors import ConfigError
        raise ConfigError("--launch needs --cluster {local,torchrun,slurm}")
    if a.launch:                         # only --launch writes a launcher; --cluster alone just sets cluster options
        kind = cfg.cluster.kind
        script = render(cfg.cluster, cfg.run.name, str(cfg_path), ctx.model_info.path)
        out = ctx.run_dir / ("train.sbatch" if kind == "slurm" else "train.sh")
        out.write_text(script)
        print(f"launcher written: {out}  ({'sbatch' if kind == 'slurm' else 'bash'} {out})")
        return
    from .train.run import run_training
    run_training(ctx)


def cmd_gate(a):
    from .data.gate import check_gate
    g = check_gate(OmegaConf.create({"attestation_path": a.attestation, "max_age_hours": a.max_age_hours,
                                     "required": False, "override_unverified": True}), bind_source=False)
    print(json.dumps({"state": g.state, "reasons": g.reasons}, indent=2))
    return 0 if g.verified else 2


def cmd_doctor(a):
    from .adapters import contracts
    from .compat import capabilities as cap
    from .models.loader import inspect_nemo
    print(f"itf {__version__}; contracts source: {contracts.SOURCE}")
    v = cap.installed_nemo_version()
    print(f"nemo: {v}")
    if a.model:
        a.model = _resolve(a.model)
        fams = [a.family] if a.family else ["core", "flex"]
        info = None
        for fam in fams:                      # no --family: report the family whose tokenizer lock the model matches
            info = inspect_nemo(a.model, family=fam)
            if not info.tokenizer_problems:
                break
        summary = info.summary()
        summary["family_checked"] = fam
        print(json.dumps(summary, indent=2))
    if v is None:
        print("NeMo not installed: runtime probes skipped")
        return 0
    from .compat import plugin
    r = plugin.apply(allow_untested=a.allow_untested)
    print(json.dumps({"status": r.status, "capabilities": r.flags()}, indent=2))
    return 0


def cmd_extend_tokenizer(a):
    print("tokenizer extension is not available in v1 (D-19); planned for v1.1. "
          "See the manual procedure in the docs once published.", file=sys.stderr)
    return 3


def cmd_eval(a):
    from .compat import env
    from .eval.run import evaluate
    a.model = _resolve(a.model)
    env.require_nemo(a.allow_untested)
    if not env.cuda_available():
        print("warning: no CUDA GPU visible; decoding on CPU will be very slow", file=sys.stderr)
    rep = evaluate(a.model, a.manifest, a.out, batch_size=a.batch_size, limit=a.limit,
                   ruler_status=a.ruler_status, allow_untested=a.allow_untested)
    m = rep["aggregate"]["macro"]
    print(f"cells={m['n_cells']} macro normalised WER={m['norm_wer']} raw WER={m['raw_wer']}; report: {a.out}/eval_report.md")
    for w in rep["warnings"]:
        print("warning:", w, file=sys.stderr)


def _read_rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def cmd_certify(a):
    from .guards.forgetting import ForgettingConfig, certify
    from .guards.publish import publish_state, write
    from .eval.metrics import score_row
    from .eval.safety import safety_metrics
    base, ft = _read_rows(a.base_results), _read_rows(a.ft_results)
    for r in base + ft:
        score_row(r)
    cfg = ForgettingConfig(target_langs=tuple(a.target_lang), new_language=a.new_language, seed=a.seed,
                           min_utterances_per_cell=a.min_utterances, min_minutes_per_cell=a.min_minutes)
    flex_unverified = False
    gates = {}
    if a.run_dir:
        from . import run_manifest as rm
        st = rm.read(a.run_dir)
        flex_unverified = "flex_modes_unverified" in (st.get("flags") or [])
        gates["run_manifest_valid"] = {"state": "pass" if st.get("contract_valid") else "fail",
                                       "reasons": st.get("contract_problems", [])}
    res = certify(base, ft, safety_metrics(base), safety_metrics(ft), cfg, family=a.family,
                  flex_modes_unverified=flex_unverified)
    gates.update(res["gates"])
    for g in a.gate_file:
        gates.update(json.loads(Path(g).read_text()))
    doc = publish_state(gates, override=a.override, family=a.family)
    doc["warnings"] = res["warnings"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "forgetting.json").write_text(json.dumps(res, indent=2, sort_keys=True))
    write(doc, out / "publish_state.json")
    print(f"publish state: {doc['state']}  ({len(doc['reasons'])} reason(s)); written to {out}/publish_state.json")
    for r in doc["reasons"][:20]:
        print("  -", r)
    return 0 if doc["state"] == "pass" else 2


def cmd_average(a):
    from .checkpoints.average import average_run
    from .models.loader import inspect_nemo
    info = inspect_nemo(_resolve(a.model), family=a.family)
    scores = json.loads(Path(a.scores).read_text())
    meta = average_run(a.run_dir, scores, a.out, k=a.k, min_step_separation=a.min_step_separation,
                       tokenizer_hash=info.tokenizer_hash, prompt_schema_hash=info.prompt_schema_hash)
    print(json.dumps({"k": meta["k"], "sources": [s["name"] for s in meta["sources"]], "out": a.out}, indent=2))


def cmd_export(a):
    from .errors import ConfigError
    from .export.api import export_model, run_context
    from .export.provenance import PACKAGED_LICENSE_DIR
    a.model = _resolve(a.model)
    if a.no_provenance:
        if a.run_dir or not a.weights:
            raise ConfigError("--no-provenance is only for a bare --weights export (no --run-dir); the export is stamped UNVERIFIED")
        ctx = {"run": {"flags": ["no_provenance_unverified"]}}
    elif not a.run_dir:
        raise ConfigError("--run-dir is required (it pins revision, adapter spec, flags and publish state). "
                          "For a bare checkpoint use --weights together with --no-provenance (stamps the export UNVERIFIED).")
    else:
        ctx = run_context(a.run_dir, a.model, a.family)
    weights = a.weights or ctx.get("weights")
    if not weights:
        raise ConfigError("pass --weights, or --run-dir with a finished checkpoint in <run>/checkpoints/")
    prov = export_model(a.format, a.model, weights, a.out, family=a.family, revision=a.revision or ctx.get("revision"),
                        license_dir=a.license_dir or PACKAGED_LICENSE_DIR,
                        allow_missing_licenses=a.allow_missing_licenses,
                        run=ctx.get("run"), adapter_cfg=ctx.get("adapter_cfg"))
    print(f"exported {a.format} to {a.out}; provenance status: {prov['status']}")
    if a.format != "nemo":
        print("note: only .nemo exports are decode-verified in v1; safetensors/adapter parity is tensor/hash level only", file=sys.stderr)


def cmd_parity(a):
    from .export.parity import parity_report
    a.source = _resolve(a.source)
    spec = json.loads(Path(a.adapter_spec).read_text()) if a.adapter_spec else None
    rep = parity_report(a.source, a.exported, a.kind, a.family, a.fixtures, a.precision,
                        source_weights=a.source_weights, adapter_spec=spec)
    print(json.dumps(rep, indent=2))
    return {"pass": 0, "insufficient_evidence": 2}.get(rep["state"], 1)


def cmd_scan(a):
    from .release.scan import scan_tree
    rep = scan_tree(a.path, a.require_license_files)
    for r in rep["reasons"]:
        print(r, file=sys.stderr)
    print(f"scan {rep['state']}: {rep['files_scanned']} files, {len(rep['findings'])} finding(s)")
    return 0 if rep["state"] == "pass" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="itf")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("resolve", cmd_resolve), ("validate", cmd_validate)):
        p = sub.add_parser(name)
        _add_cfg_args(p)
        p.set_defaults(fn=fn)
    p = sub.add_parser("train", help="preflight, then train (or write a launcher with --launch)")
    _add_cfg_args(p)
    p.add_argument("--model", default=None, help=_MODEL_HELP + " (default: the --base model, fetched)")
    p.add_argument("--dry-run", action="store_true", help="preflight and write run files only")
    p.add_argument("--launch", action="store_true", help="write torchrun/sbatch launcher instead of training")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("fetch-model", help="download the released .nemo from the Hugging Face Hub (gated; sha256-verified) and print its path")
    p.add_argument("--family", choices=["core", "flex"], default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--revision", default=None, help="Hub revision (default: the pinned commit)")
    p.add_argument("--cache-dir", default=None, help="Hugging Face cache directory (default: the standard HF cache)")
    p.set_defaults(fn=cmd_fetch_model)
    p = sub.add_parser("data-gate", help="verify a data-gate attestation")
    p.add_argument("attestation")
    p.add_argument("--max-age-hours", type=float, default=168)
    p.set_defaults(fn=cmd_gate)
    p = sub.add_parser("doctor")
    p.add_argument("--model", default=None, help=_MODEL_HELP)
    p.add_argument("--family", choices=["core", "flex"], default=None,
                   help="inspect against this contract family (default: whichever tokenizer lock the model matches)")
    p.add_argument("--allow-untested", action="store_true")
    p.set_defaults(fn=cmd_doctor)
    p = sub.add_parser("extend-tokenizer")
    p.set_defaults(fn=cmd_extend_tokenizer)
    p = sub.add_parser("eval", help="transcribe a manifest with a .nemo; WER/CER/safety/RTFx report")
    _model_opt(p, "model to evaluate")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--ruler-status", default="unspecified", help="e.g. 'TEST split, nothing selected on it'")
    p.add_argument("--allow-untested", action="store_true")
    p.set_defaults(fn=cmd_eval)
    p = sub.add_parser("certify", help="forgetting certification + publish-state JSON (exit 0 only on pass)")
    p.add_argument("--base-results", required=True, help="utterances.jsonl from `itf eval` of the base model")
    p.add_argument("--ft-results", required=True, help="utterances.jsonl from `itf eval` of the fine-tuned model")
    p.add_argument("--family", choices=["core", "flex"], default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--target-lang", action="append", default=[])
    p.add_argument("--new-language", action="store_true")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--gate-file", action="append", default=[], help="JSON {gate: {state, reasons}} (scan/parity/licence)")
    p.add_argument("--override", default=None, help="stamp UNVERIFIED with this reason instead of failing")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--min-utterances", type=int, default=500)
    p.add_argument("--min-minutes", type=float, default=60.0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_certify)
    p = sub.add_parser("average", help="guarded FP32 top-k checkpoint averaging")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--scores", required=True, help="JSON {checkpoint filename: selection score (lower better)}")
    _model_opt(p, "base .nemo (tokenizer/prompt identity)")
    p.add_argument("--family", choices=["core", "flex"], default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--min-step-separation", type=int, default=200)
    p.set_defaults(fn=cmd_average)
    p = sub.add_parser("export", help="export .nemo | safetensors package | adapter-only package")
    p.add_argument("--format", choices=["nemo", "safetensors", "adapter"], required=True)
    _model_opt(p, "base .nemo")
    p.add_argument("--weights", default=None, help="Lightning .ckpt or averaged state file (default with --run-dir: the run's last checkpoint)")
    p.add_argument("--run-dir", default=None, help="REQUIRED (unless --weights --no-provenance): training run dir; pins revision, adapter spec, flags, publish state; refuses a mismatched base")
    p.add_argument("--no-provenance", action="store_true", help="export a bare --weights file without a run dir; stamps the export UNVERIFIED")
    p.add_argument("--family", choices=["core", "flex"], default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--revision", default=None)
    p.add_argument("--license-dir", default=None, help="default: the licence texts packaged with itf (licenses/)")
    p.add_argument("--allow-missing-licenses", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_export)
    p = sub.add_parser("parity", help="clean-process reload parity of an export")
    _model_opt(p, "BASE .nemo (architecture/tokenizer authority)", "--source", "source")
    p.add_argument("--source-weights", default=None,
                   help="trained PRE-EXPORT state (Lightning .ckpt / averaged state) that was exported; required for pass")
    p.add_argument("--adapter-spec", default=None, help="JSON {dim,norm,dropout,locations} when --source-weights has adapters")
    p.add_argument("--exported", required=True)
    p.add_argument("--kind", choices=["nemo", "safetensors", "adapter"], required=True)
    p.add_argument("--family", choices=["core", "flex"], default=DEFAULT_FAMILY, required=DEFAULT_FAMILY is None)
    p.add_argument("--fixtures", default=None, help="JSONL of >=20 parity fixtures (needs NeMo + GPU)")
    p.add_argument("--precision", choices=["fp32", "bf16"], default="fp32")
    p.set_defaults(fn=cmd_parity)
    p = sub.add_parser("scan", help="secret / internal-path / licence-file scan (repo or export)")
    p.add_argument("path")
    p.add_argument("--require-license-files", action="store_true")
    p.set_defaults(fn=cmd_scan)
    a = ap.parse_args(argv)
    try:
        return a.fn(a) or 0
    except ItfError as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    except ModelFetchError as e:
        print(f"error: model download ({e.kind}): {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
