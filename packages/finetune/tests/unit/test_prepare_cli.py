import json

import pytest

from conftest import make_nemo
from indic_transcribe_finetune import cli, run_manifest as rm
from indic_transcribe_finetune.errors import PreflightError
from indic_transcribe_finetune.launch.render import render
from indic_transcribe_finetune.train.prepare import prepare_run


def gate_sets(att, m):
    return [f"data.gate.attestation_path={att}", f"data.gate.manifest_files.train={m}"]


def test_prepare_writes_layout_and_manifest(make_cfg, nemo_file, attestation):
    att, m = attestation()  # tokenizer hash mismatches the fixture model -> use override
    cfg = make_cfg(sets=gate_sets(att, m) + ["data.gate.override_unverified=true"])
    ctx = prepare_run(cfg, str(nemo_file), world_size=8)
    man = rm.read(ctx.run_dir)
    assert man["schema"] == rm.STATE_SCHEMA and man["world_size"] == 8 and man["data_gate"]["state"] == "UNVERIFIED"
    assert {"data_gate_unverified", "model_unverified"} <= set(man["flags"])
    for f in ("resolved_config.yaml", "inputs.lock.json", "model_config.derived.yaml"):
        assert (ctx.run_dir / f).is_file()
    assert (ctx.run_dir / "checkpoints").is_dir() and len(man["resolved_config_sha256"]) == 64


def test_gate_required_refuses(make_cfg, nemo_file):
    from indic_transcribe_finetune.errors import GateError
    with pytest.raises(GateError):
        prepare_run(make_cfg(), str(nemo_file))


def test_resume_guards(make_cfg, nemo_file, attestation):
    att, m = attestation()
    sets = gate_sets(att, m) + ["data.gate.override_unverified=true"]
    ctx = prepare_run(make_cfg(sets=sets), str(nemo_file), world_size=8)
    (ctx.run_dir / "checkpoints" / "x-last.ckpt").write_bytes(b"1")
    again = prepare_run(make_cfg(sets=sets), str(nemo_file), world_size=8)
    assert again.resume_ckpt.name == "x-last.ckpt"
    with pytest.raises(PreflightError, match="world size"):
        prepare_run(make_cfg(sets=sets), str(nemo_file), world_size=16)
    with pytest.raises(PreflightError, match="different resolved config"):
        prepare_run(make_cfg(sets=sets + ["optim.lr=0.123"]), str(nemo_file), world_size=8)


def test_cli_train_dry_run_and_slurm_launcher(tmp_path, nemo_file, attestation, capsys):
    from importlib import resources
    if not (resources.files("indic_transcribe_finetune") / "configs" / "base_model" / "core.yaml").is_file():
        pytest.skip("core base config is not part of this single-model repository")
    att, m = attestation()
    out = tmp_path / "o"
    rc = cli.main(["train", "--base", "core", "--regime", "decoder_only", "--preset", "quickstart_80gb",
                   "--cluster", "slurm", "--model", str(nemo_file), "--dry-run",
                   "--set", "run.name=r", "--set", f"run.output_dir={out}", "--set", "data.manifest_filepath=t.json", "--set", "data.validation_manifest=d.json",
                   "--set", "base_model.allow_unpinned=true", "--set", "base_model.sha256=null", "--set", "base_model.revision=null", "--set", "base_model.verify_tokenizer_lock=false", "--set", "data.gate.override_unverified=true",
                   "--set", f"data.gate.attestation_path={att}"])
    assert rc == 0 and (out / "r" / "run_state.json").is_file()


def test_cli_errors_are_exit_1(capsys):
    rc = cli.main(["validate", "--base", "flex", "--regime", "full_ft", "--preset", "quickstart_80gb",
                   "--set", "run.name=r", "--set", "data.manifest_filepath=a", "--set", "data.validation_manifest=d", "--set", "data.mode_share.native=1"])
    assert rc == 1 and "D-18" in capsys.readouterr().err


def test_extend_tokenizer_notice(capsys):
    assert cli.main(["extend-tokenizer"]) == 3


def test_launchers_render_no_internal_paths(make_cfg):
    cfg = make_cfg(sets=["cluster.kind=slurm", "cluster.nodes=2", "cluster.gpus_per_node=8",
                         "cluster.time_limit=01:00:00", "cluster.job_name=j", "cluster.partition=gpu"])
    s = render(cfg.cluster, "r", "cfg.yaml", "m.nemo")
    assert "--nodes=2" in s and "--partition=gpu" in s and "train.run" in s and "/projects" not in s
    from omegaconf import OmegaConf
    t = render(OmegaConf.create({"kind": "torchrun", "nnodes": 2, "nproc_per_node": 8}), "r", "cfg.yaml", "m.nemo")
    assert "torchrun --nnodes=2 --nproc_per_node=8" in t


def test_contract_manifest_is_schema_valid(make_cfg, nemo_file, attestation):
    pytest.importorskip("indic_transcribe_contracts")
    from indic_transcribe_finetune.train.prepare import write_contract_manifest
    att, m = attestation()
    sets = gate_sets(att, m) + ["base_model.revision=" + "a" * 40]
    cfg = make_cfg(sets=sets + ["data.gate.override_unverified=true"])
    ctx = prepare_run(cfg, str(nemo_file), world_size=1)
    # UNVERIFIED-without-valid-tokenizer: manifest is written but contract problems are recorded, never hidden
    rt = rm.collect_runtime("3.1.0", False)
    problems = write_contract_manifest(ctx, rt, ctx.gate)
    st = rm.read(ctx.run_dir)
    assert st["contract_valid"] == (not problems)
    doc = __import__("json").loads((ctx.run_dir / "run_manifest.json").read_text())
    assert doc["run_id"].endswith(st["resolved_config_sha256"][:12])
    assert doc["resolved_config_sha256"] == st["resolved_config_sha256"]


def test_contract_manifest_valid_when_inputs_are_real():
    pytest.importorskip("indic_transcribe_contracts")
    from indic_transcribe_contracts.testing.fixtures import golden_run_manifest, golden_attestation
    from indic_transcribe_finetune.data.gate import GateResult
    g = golden_attestation()
    gate = GateResult("PASS", g, "e" * 64, [])
    doc = rm.build_manifest(run_name="run", config_sha256="c" * 64, family="flex", revision="a" * 40,
                            nemo_sha256="b" * 64, tokenizer_hash="d" * 64, prompt_schema_hash="f" * 64,
                            runtime=golden_run_manifest()["runtime"], gate=gate, regime="adapter_linear",
                            output_modes=["native", "itn", "romanized"], flex_modes_unverified=False,
                            checkpoints=[], contracts_sha256="9" * 64)
    from indic_transcribe_finetune.adapters import contracts
    assert contracts.validate_run_manifest(doc) == []


def test_fallback_mode_never_validates_run_manifest(monkeypatch):
    from indic_transcribe_finetune.adapters import contracts
    monkeypatch.setattr(contracts, "_c", None)
    assert contracts.validate_run_manifest({}) and "not installed" in contracts.validate_run_manifest({})[0]
