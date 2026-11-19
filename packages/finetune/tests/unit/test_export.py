import dataclasses
import io
import json
import tarfile

import pytest
import yaml

from indic_transcribe_finetune.errors import ModelValidationError
from indic_transcribe_finetune.export import nemo_export, packages, parity, provenance as prov, safetensors_io as sio
from indic_transcribe_finetune.export.api import export_model
from indic_transcribe_finetune.models.loader import inspect_nemo, sha256_file

T = sio.RawTensor


def state(scale=1.0, adapters=True):
    st = {"encoder.w": T.f32([1 * scale, 2, 3, 4], (2, 2)), "transf_decoder.emb": T.f32([5, 6 * scale], (2,)),
          "log_softmax.b": T.f32([0.5], (1,))}
    if adapters:
        st["encoder.adapter_layer.itf_adapter.module.0.weight"] = T.f32([9, 8], (2,))
    return st


@pytest.fixture
def licenses(tmp_path, monkeypatch):
    d = tmp_path / "lic"
    d.mkdir()
    for n in prov.REQUIRED_LICENSES:
        (d / n).write_text(f"verbatim text of {n}")
    # test-only approval of these placeholder texts (the real registry is empty until counsel pins hashes)
    monkeypatch.setattr(prov, "APPROVED_LICENSE_SHA256",
                        {n: frozenset({prov.sha256_bytes((d / n).read_bytes())}) for n in prov.REQUIRED_LICENSES})
    return d


@pytest.fixture
def info(nemo_file):
    i = inspect_nemo(nemo_file, family="core")
    return dataclasses.replace(i, tokenizer_problems=[])      # fake tokenizer bytes: bypass the real lock only here


def test_safetensors_roundtrip_and_header_validation(tmp_path):
    p = tmp_path / "a.safetensors"
    sio.save_state(p, state(), metadata={"k": "v"})
    out = sio.read_state(p)
    assert out["encoder.w"].floats() == [1, 2, 3, 4] and out["encoder.w"].shape == (2, 2)
    assert sio.read_header(p)["__metadata__"] == {"k": "v"}
    assert set(sio.tensor_hashes(p)) == set(state())
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(p.read_bytes()[:-3])
    with pytest.raises(sio.SafetensorsError):
        sio.read_header(bad)
    with pytest.raises(sio.SafetensorsError):
        (tmp_path / "t.safetensors").write_bytes(b"\x01")
        sio.read_header(tmp_path / "t.safetensors")


def test_sharding_respects_limit_and_writes_index(tmp_path):
    st = {f"t{i}": T.f32([float(i)] * 4, (4,)) for i in range(6)}          # 16 B each
    idx = sio.save_sharded(tmp_path / "o", st, 40)
    files = sorted({v for v in idx["weight_map"].values()})
    assert len(files) == 3 and files[0].startswith("model-00001-of-00003")
    assert idx["metadata"]["total_size"] == 96
    assert (tmp_path / "o" / "model.safetensors.index.json").is_file()
    for f in files:
        assert (tmp_path / "o" / f).stat().st_size <= 40 + 8 + 2000          # header overhead only


def test_repack_nemo_is_deterministic_and_changes_only_weights(nemo_file, tmp_path):
    a = nemo_export.repack_nemo(nemo_file, tmp_path / "a.nemo", b"NEWWEIGHTS")
    b = nemo_export.repack_nemo(nemo_file, tmp_path / "b.nemo", b"NEWWEIGHTS")
    assert sha256_file(a) == sha256_file(b)
    assert nemo_export.extract_member(a, "model_weights.ckpt") == b"NEWWEIGHTS"
    for n in ("model_config.yaml", "spl.model", "ml.model"):
        assert nemo_export.extract_member(a, n) == nemo_export.extract_member(nemo_file, n)
    i0, i1 = inspect_nemo(nemo_file), inspect_nemo(a)
    assert (i0.tokenizer_hash, i0.prompt_schema_hash) == (i1.tokenizer_hash, i1.prompt_schema_hash)


def test_repack_requires_single_weights_member(tmp_path, nemo_file):
    from conftest import make_nemo
    bad = tmp_path / "bad.nemo"
    with tarfile.open(bad, "w") as tf:
        ti = tarfile.TarInfo("model_config.yaml")
        ti.size = 2
        tf.addfile(ti, io.BytesIO(b"{}"))
    with pytest.raises(ModelValidationError, match="exactly one"):
        nemo_export.repack_nemo(bad, tmp_path / "o.nemo", b"x")


def test_export_nemo_with_licences(nemo_file, tmp_path, licenses):
    out = tmp_path / "ex"
    p = export_model("nemo", nemo_file, "unused", out, family="core", license_dir=licenses, state=state(), adapter_cfg={"dim": 8, "norm": "pre", "dropout": 0.0, "locations": ["encoder"]})
    assert (out / "model.nemo").is_file() and (out / "NOTICE").is_file()
    assert (out / "LICENSES" / "INDIC_OPEN_MODEL_LICENSE.txt").read_text().startswith("verbatim")
    assert p["licences"]["closure"] == "complete" and p["counsel_approval"] == "required_before_publication"
    assert "model.nemo" in p["file_sha256"]
    from indic_transcribe_finetune.export.nemo_export import extract_member
    import yaml
    assert yaml.safe_load(extract_member(out / "model.nemo", "model_config.yaml"))["itf_adapters"]["dim"] == 8
    notice = (out / "NOTICE").read_text()
    assert "CC-BY-4.0" in notice and "Indic Open Model License" in notice


def test_export_refuses_missing_licences_unless_allowed(nemo_file, tmp_path):
    with pytest.raises(prov.LicenseClosureError, match="closure incomplete"):
        export_model("nemo", nemo_file, "x", tmp_path / "a", family="core", license_dir=None, state=state(), adapter_cfg={"dim": 8, "norm": "pre", "dropout": 0.0, "locations": ["encoder"]})
    p = export_model("nemo", nemo_file, "x", tmp_path / "b", family="core", allow_missing_licenses=True, state=state(), adapter_cfg={"dim": 8, "norm": "pre", "dropout": 0.0, "locations": ["encoder"]})
    assert p["status"] == "UNVERIFIED" and p["licences"]["closure"] == "incomplete"


def test_safetensors_package_contents_and_hashes(nemo_file, tmp_path, licenses, info):
    out = tmp_path / "pkg"
    p = packages.export_safetensors(nemo_file, out, state(), family="core", revision="a" * 40, license_dir=licenses,
                                    training_args={"lr": 1e-5}, metrics={"macro": 0.1}, info=info)
    for n in ("config.json", "nemo_config.yaml", "model.safetensors", "model.safetensors.index.json",
              "tokenizer_spl_tokens.model", "tokenizer_multilingual.model", "generation_config.json",
              "training_args.yaml", "metrics.json", "README.md", "hashes.json", "NOTICE", "MODEL_PROVENANCE.json"):
        assert (out / n).is_file(), n
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["model_type"] == "indic_transcribe_canary_aed" and cfg["transformers_native"] is False
    assert "trust_remote_code" not in json.dumps(cfg) and "auto_map" not in cfg
    h = json.loads((out / "hashes.json").read_text())
    assert h["config.json"] == prov.sha256_bytes((out / "config.json").read_bytes())
    assert p["base_model"]["revision"] == "a" * 40
    assert (out / "tokenizer_spl_tokens.model").read_bytes() == b"spl-bytes"


def test_adapter_package_only_adapter_tensors(nemo_file, tmp_path, licenses, info):
    out = tmp_path / "ad"
    packages.export_adapter(nemo_file, out, state(), family="core", revision="b" * 40, license_dir=licenses,
                            adapter_cfg={"dim": 128}, info=info)
    names = set(sio.read_state(out / "adapter_model.safetensors"))
    assert names == {"encoder.adapter_layer.itf_adapter.module.0.weight"}
    base = json.loads((out / "base_model.json").read_text())
    assert base["nemo_sha256"] == info.sha256 and base["revision"] == "b" * 40
    assert json.loads((out / "adapter_config.json").read_text())["dim"] == 128
    with pytest.raises(packages.ExportError, match="no adapter parameters"):
        packages.export_adapter(nemo_file, tmp_path / "x", state(adapters=False), family="core", license_dir=licenses, info=info)


def test_export_refuses_tokenizer_not_matching_lock(nemo_file, tmp_path, licenses):
    from indic_transcribe_finetune.adapters import contracts
    if contracts.SOURCE != "contracts":
        pytest.skip("needs the contracts lock")
    with pytest.raises(ModelValidationError, match="contract lock"):
        packages.export_safetensors(nemo_file, tmp_path / "p", state(), family="core", license_dir=licenses)


# ---------------------------------------------------------------- parity
def _pkg(nemo_file, tmp_path, licenses, info, st, name="pkg"):
    out = tmp_path / name
    packages.export_safetensors(nemo_file, out, st, family="core", license_dir=licenses, info=info)
    return out


def test_parity_identical_passes_and_detects_changes(nemo_file, tmp_path, licenses, info, monkeypatch):
    monkeypatch.setattr(parity.contracts, "tokenizer_identity",
                        lambda fam, files: (info.tokenizer_hash, []))             # fake tokenizer bytes only
    a = _pkg(nemo_file, tmp_path, licenses, info, state(), "a")
    fa = parity.fingerprint(a, "safetensors", "core")
    assert parity.compare_fingerprints(fa, parity.fingerprint(a, "safetensors", "core")) == []
    changed = _pkg(nemo_file, tmp_path, licenses, info, state(scale=2.0), "c")
    probs = parity.compare_fingerprints(fa, parity.fingerprint(changed, "safetensors", "core"))
    assert any("tensor bytes differ" in p for p in probs)
    miss = state()
    del miss["log_softmax.b"]
    probs = parity.compare_fingerprints(fa, parity.fingerprint(_pkg(nemo_file, tmp_path, licenses, info, miss, "m"),
                                                               "safetensors", "core"))
    assert any("missing after reload" in p for p in probs)


def test_parity_detects_reordered_tokenizer(nemo_file, tmp_path, licenses, info, monkeypatch):
    monkeypatch.setattr(parity.contracts, "tokenizer_identity",
                        lambda fam, files: (parity._sha(json.dumps(files, sort_keys=True).encode()), []))
    a = _pkg(nemo_file, tmp_path, licenses, info, state(), "a")
    fa = parity.fingerprint(a, "safetensors", "core")
    (a / "tokenizer_multilingual.model").write_bytes(b"reordered")
    probs = parity.compare_fingerprints(fa, parity.fingerprint(a, "safetensors", "core"))
    assert any("tokenizer_hash differs" in p for p in probs)


def test_parity_clean_process_nemo_kind(nemo_file, tmp_path):
    out = nemo_export.repack_nemo(nemo_file, tmp_path / "e.nemo", b"W")
    rep = parity.parity_report(nemo_file, out, "nemo", "core",
                               expected_weights_sha256=parity._sha(b"W"))
    assert rep["state"] == "insufficient_evidence"                    # structural parity ok, decode parity not run
    assert any("decode parity" in r for r in rep["reasons"]) and not any("differ" in r for r in rep["reasons"])
    rep = parity.parity_report(nemo_file, out, "nemo", "core", expected_weights_sha256=parity._sha(b"other"))
    assert rep["state"] == "fail"


def test_parity_clean_process_detects_lock_deviation_for_safetensors(nemo_file, tmp_path, licenses, info, monkeypatch):
    from indic_transcribe_finetune.adapters import contracts
    if contracts.SOURCE != "contracts":
        pytest.skip("needs the contracts lock")
    monkeypatch.setattr(parity.contracts, "tokenizer_identity", lambda fam, files: (info.tokenizer_hash, []))
    a = _pkg(nemo_file, tmp_path, licenses, info, state(), "a")
    rep = parity.parity_report(nemo_file, a, "safetensors", "core")
    assert rep["state"] == "fail" and any("contract lock" in r for r in rep["reasons"])   # fake tokenizer files


def test_compare_decodes_exact_and_tolerance():
    a = {"f1": {"token_ids": [1, 2], "text": "x", "logits": [[1.0, 2.0]]}}
    assert parity.compare_decodes(a, json.loads(json.dumps(a))) == []
    b = {"f1": {"token_ids": [1, 2], "text": "x", "logits": [[1.0 + 1e-6, 2.0]]}}
    assert parity.compare_decodes(a, b) == []
    b["f1"]["logits"] = [[1.01, 2.0]]
    assert parity.compare_decodes(a, b, "fp32") and parity.compare_decodes(a, b, "bf16") == []
    b["f1"]["token_ids"] = [1, 3]
    b["f1"]["text"] = "y"
    probs = parity.compare_decodes(a, b, "bf16")
    assert any("token ids" in p for p in probs) and any("transcript" in p for p in probs)
    assert parity.compare_decodes(a, {}) 


def test_fixture_coverage_rule():
    assert parity.check_fixture_coverage([{"lang": "hi"}] * 5)
    fx = [{"lang": l} for l in ("hi", "ta", "bn") * 7]
    assert parity.check_fixture_coverage(fx) == []


def test_parity_compares_trained_source_not_base_and_needs_fixtures(nemo_file, tmp_path):
    torch = pytest.importorskip("torch")
    trained = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3), "b": torch.ones(3)}
    ck = tmp_path / "t.ckpt"
    torch.save({"state_dict": trained}, ck)
    out = nemo_export.repack_nemo(nemo_file, tmp_path / "e.nemo", nemo_export.checkpoint_to_weights_bytes(ck))
    rep = parity.parity_report(nemo_file, out, "nemo", "core", source_weights=ck)
    assert rep["state"] == "insufficient_evidence"                    # tensors match the TRAINED state; no fixtures -> never pass
    assert not any("differ" in r or "missing" in r for r in rep["reasons"])
    # exported artefact that is NOT the trained state fails (previously only base-vs-export was compared)
    other = tmp_path / "o.ckpt"
    torch.save({"state_dict": {"w": trained["w"] + 1, "b": trained["b"]}}, other)
    out2 = nemo_export.repack_nemo(nemo_file, tmp_path / "e2.nemo", nemo_export.checkpoint_to_weights_bytes(other))
    rep = parity.parity_report(nemo_file, out2, "nemo", "core", source_weights=ck)
    assert rep["state"] == "fail" and any("tensor bytes differ" in r for r in rep["reasons"])


def test_parity_without_trained_source_is_never_pass(nemo_file, tmp_path):
    out = nemo_export.repack_nemo(nemo_file, tmp_path / "e.nemo", b"W")
    rep = parity.parity_report(nemo_file, out, "nemo", "core")
    assert rep["state"] == "insufficient_evidence" and any("pre-export" in r for r in rep["reasons"])


def test_safetensors_save_handles_tied_weights(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    w = torch.randn(4, 3)
    sio.save_state(tmp_path / "t.safetensors", {"emb": w, "head": w, "x": torch.ones(2)})
    assert set(sio.read_header(tmp_path / "t.safetensors")) - {"__metadata__"} == {"emb", "head", "x"}


def test_placeholder_licence_text_is_not_closure(tmp_path):
    d = tmp_path / "lic"
    d.mkdir()
    for n in prov.REQUIRED_LICENSES:
        (d / n).write_text("anything")
    with pytest.raises(prov.LicenseClosureError, match="not counsel-approved"):
        prov.copy_licenses(d, tmp_path / "o")
    rec = prov.copy_licenses(d, tmp_path / "o2", allow_missing=True)
    assert rec["closure"] == "incomplete" and set(rec["unapproved"]) == set(prov.REQUIRED_LICENSES)


def test_run_context_refuses_family_mismatch(tmp_path, nemo_file):
    import json
    from indic_transcribe_finetune.export.api import run_context
    from indic_transcribe_finetune.errors import ItfError
    (tmp_path / "run_state.json").write_text(json.dumps({"base_model_family": "flex", "run_name": "r", "flags": ["data_gate_unverified"]}))
    with pytest.raises(ItfError, match="family"):
        run_context(tmp_path, nemo_file, "core")
    ctx = run_context(tmp_path, nemo_file, "flex")
    assert ctx["run"]["flags"] == ["data_gate_unverified"] and ctx["weights"] is None


def test_packaged_licences_are_approved_and_default_for_cli(tmp_path):
    from indic_transcribe_finetune import cli
    d = prov.PACKAGED_LICENSE_DIR
    for n in prov.REQUIRED_LICENSES:
        assert (d / n).is_file() and prov.sha256_bytes((d / n).read_bytes()) in prov.APPROVED_LICENSE_SHA256[n]
    rec = prov.copy_licenses(d, tmp_path / "o")          # real registry, no monkeypatch: closure complete
    assert rec["closure"] == "complete" and not rec["unapproved"] and not rec["missing"]
    # a modified text is not approved
    bad = tmp_path / "bad"
    bad.mkdir()
    for n in prov.REQUIRED_LICENSES:
        (bad / n).write_bytes((d / n).read_bytes() + b"\n")
    with pytest.raises(prov.LicenseClosureError):
        prov.copy_licenses(bad, tmp_path / "o2")
    # CLI: --license-dir defaults to the packaged dir; --run-dir is required unless --weights --no-provenance
    from indic_transcribe_finetune.errors import ConfigError
    import argparse
    ns = dict(format="nemo", model="m", weights=None, run_dir=None, no_provenance=False, family="core", revision=None,
              license_dir=None, allow_missing_licenses=False, out=str(tmp_path / "x"))
    with pytest.raises(ConfigError, match="--run-dir is required"):
        cli.cmd_export(argparse.Namespace(**ns))
    with pytest.raises(ConfigError, match="--no-provenance is only for"):
        cli.cmd_export(argparse.Namespace(**dict(ns, no_provenance=True)))


def test_no_provenance_export_is_unverified(nemo_file, tmp_path, monkeypatch):
    from indic_transcribe_finetune import cli
    import argparse
    from indic_transcribe_finetune.export import api
    seen = {}
    monkeypatch.setattr(api, "export_model", lambda *a, **k: seen.update(k) or {"status": "UNVERIFIED"})
    ns = argparse.Namespace(format="nemo", model="m", weights="w.ckpt", run_dir=None, no_provenance=True, family="core",
                            revision=None, license_dir=None, allow_missing_licenses=False, out=str(tmp_path / "x"))
    cli.cmd_export(ns)
    assert seen["license_dir"] == prov.PACKAGED_LICENSE_DIR
    assert any(str(f).endswith("unverified") for f in seen["run"]["flags"])
