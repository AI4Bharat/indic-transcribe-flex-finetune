"""End-to-end back half: ``final/`` of a front-half run -> dedup -> split -> leakage -> mix -> pack ->
read-back -> report -> attestation. Each step is also usable on its own (see the package modules).

Wiring into WP2's runner: this function is a plain processor ``run_dir -> out_dir``; register
``itdb.processors.BackHalf`` against :func:`run_backhalf` when the stage registry is open.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..dedup import DedupConfig, run_dedup
from ..mix import MixConfig, build_mix, emit_input_cfg, simulate
from ..mix.input_cfg import write_input_cfg
from ..pack.build import PackConfig, pack_dataset
from ..pack.common import (is_training_eligible, partition_rows, read_canonical_parquet, read_sidecars,
                           write_canonical_parquet)
from ..pack.readback import readback
from ..report import build_report
from ..split import SplitConfig, SplitRegistry, assign_splits, check_leakage, eval_adequacy
from .export import check_public_export
from .final import load_verified_final
from .gate import build_attestation, write_attestation


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def run_backhalf(run_dir, out_dir, *, model=None, registry_path=None, tokenizer_dir=None,
                 dedup_cfg: DedupConfig | None = None, split_cfg: SplitConfig | None = None,
                 mix_cfg: MixConfig | None = None, pack_cfg: PackConfig | None = None, near_dedup=True,
                 formats=("flat", "nemo_tar", "shar"), lhotse_readback=False, created_at=None,
                 export_profile="internal", license_registry=None, budgets=None, nemo_python=None) -> dict:
    """``model=None`` -> taken from FINAL.json (a contradicting explicit model is an error). The split registry is only
    committed when the attestation is PASS (otherwise ``split_registry.candidate.json`` stays beside the outputs)."""
    run_dir, out = Path(run_dir), Path(out_dir)
    vf = load_verified_final(run_dir, model)
    model = vf["model"]
    final = run_dir / "final"
    out.mkdir(parents=True, exist_ok=True)
    rows = read_canonical_parquet(final / "canonical.parquet")
    quarantine_in = read_canonical_parquet(final / "quarantine.parquet") if (final / "quarantine.parquet").exists() else []
    sidecars = read_sidecars(final / "qa_sidecar.parquet") if (final / "qa_sidecar.parquet").exists() else None
    rejects = None
    if (final / "rejects.parquet").exists():
        import pyarrow.parquet as pq
        rejects = pq.read_table(str(final / "rejects.parquet")).to_pylist()

    predither = {}
    try:
        import pyarrow.parquet as _pq
        t = _pq.read_table(str(final / "canonical.parquet"), columns=["segment_id", "predither_pcm_sha256"]).to_pylist()
        predither = {r["segment_id"]: r["predither_pcm_sha256"] for r in t if r["predither_pcm_sha256"]}
    except Exception:   # older front halves have no such column
        pass
    dd = run_dedup(rows, run_dir, dedup_cfg, enable_near=near_dedup, predither=predither)
    _dump(out / "dedup.json", dd.to_json())
    reg_path = Path(registry_path) if registry_path else out / "split_registry.json"
    sp = assign_splits(dd.rows, SplitRegistry.load(reg_path), split_cfg, clusters=dd.clusters)
    cand_path = out / "split_registry.candidate.json"
    sp.registry.save(cand_path)
    _dump(out / "split_report.json", sp.report)
    keep, dropped = partition_rows(sp.rows)
    write_canonical_parquet(out / "canonical.parquet", keep)
    write_canonical_parquet(out / "quarantine.parquet", quarantine_in + dropped)
    leak = check_leakage(keep, dd.edges)
    _dump(out / "leakage.json", leak.to_json())
    _dump(out / "eval_adequacy.json", eval_adequacy(keep))

    mc = mix_cfg or MixConfig(model=model)
    mix = build_mix(keep, mc)
    _dump(out / "mix.json", mix)
    if mix["buckets"]:
        _dump(out / "mix_simulation.json", simulate(mix))

    pc = pack_cfg or PackConfig(model=model, formats=tuple(formats))
    pack_dir = out / "packed"
    idx = pack_dataset(keep, run_dir, pack_dir, pc)
    rb = readback(pack_dir)
    _dump(out / "readback.json", rb.to_json())
    if lhotse_readback and "shar" in pc.formats:
        from ..pack.readback import readback_lhotse
        lr = readback_lhotse(pack_dir)
        _dump(out / "readback_lhotse.json", lr.to_json())
        rb.errors += lr.errors
    for fmt in ("shar", "nemo_tar"):
        if fmt in pc.formats and mix["buckets"]:
            write_input_cfg(emit_input_cfg(mix, pack_dir, fmt, root_prefix="packed"), out / f"input_cfg.{fmt}.yaml")
    nemo_status = None
    if "nemo_tar" in pc.formats:
        from ..pack.readback import readback_nemo
        icfg = out / "input_cfg.nemo_tar.yaml"
        nr, nemo_status = readback_nemo(pack_dir, nemo_python, input_cfg=icfg if icfg.exists() else None)
        _dump(out / "readback_nemo.json", {"status": nemo_status, **nr.to_json()})
        rb.errors += nr.errors

    all_rows = keep + quarantine_in + [r for r in dropped]
    build_report(out / "report" / "index.html", all_rows, sidecars=sidecars, rejects=rejects, mix=mix, leakage=leak,
                 readback=rb, audio_root=run_dir, dataset_hash=idx["dataset_hash"])
    att, ev = build_attestation(keep, pack_dir, model=model, readback=rb, leakage=leak, sidecars=sidecars,
                                tokenizer_dir=tokenizer_dir, created_at=created_at, budgets=budgets,
                                final_json=vf["final"], final_json_sha256=vf["final_json_sha256"],
                                export_profile=export_profile, nemo_status=nemo_status, formats=pc.formats,
                                export_check=check_public_export(keep, license_registry) if export_profile == "public" else None)
    write_attestation(out, att, ev)
    if att["status"] == "PASS":   # commit the split registry only for a released dataset
        import shutil
        Path(reg_path).parent.mkdir(parents=True, exist_ok=True)   # `registry: work/x.json` need not exist yet
        shutil.move(str(cand_path), str(reg_path))
    return {"status": att["status"], "dataset_hash": att["dataset_hash"], "readback_ok": rb.ok,
            "leakage_hard": len(leak.hard), "rows_packed": idx["totals"]["examples"],
            "unverified": ev["unverified"], "false": ev["false"]}
