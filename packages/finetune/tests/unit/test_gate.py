import datetime as dt

import pytest
from omegaconf import OmegaConf

from indic_transcribe_finetune.data.gate import check_gate, verify_attestation
from indic_transcribe_finetune.errors import GateError


def gcfg(p, m=None, **kw):
    d = {"attestation_path": str(p), "required": True, "max_age_hours": 168, "override_unverified": False,
         "manifest_files": {"train": str(m)} if m else {}}
    d.update(kw)
    return OmegaConf.create(d)


def test_pass(attestation):
    p, m = attestation()
    att = __import__("json").loads(p.read_text())
    g = check_gate(gcfg(p, m), family="core", tokenizer_hash=att["tokenizer_hash"],
                   prompt_schema_hash=att["model_prompt_schema_hash"])
    assert g.verified and g.sha256 and len(g.sha256) == 64


def test_wrong_family_refuses(attestation):
    p, m = attestation(family="flex")
    with pytest.raises(GateError, match="model_family"):
        check_gate(gcfg(p, m), family="core")


def test_missing_and_failed_refuse(tmp_path, attestation):
    with pytest.raises(GateError, match="no attestation_path"):
        check_gate(OmegaConf.create({"attestation_path": None, "required": True}))
    p, m = attestation(status="FAIL")
    with pytest.raises(GateError, match="not PASS|schema"):
        check_gate(gcfg(p, m))


def test_stale_refuses(attestation):
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=500)).isoformat()
    p, m = attestation(created_at=old)
    with pytest.raises(GateError, match="stale"):
        check_gate(gcfg(p, m))


def test_changed_manifest_after_qa_refuses(attestation):
    p, m = attestation()
    m.write_text('{"a":2}\n')
    with pytest.raises(GateError, match="differs from the attested"):
        check_gate(gcfg(p, m))


def test_hash_and_version_and_schema(attestation):
    p, m = attestation(minimum_finetune_version="9.0.0")
    with pytest.raises(GateError) as e:
        check_gate(gcfg(p, m), tokenizer_hash="X", prompt_schema_hash="Y")
    assert "tokenizer_hash" in str(e.value) and "prompt_schema_hash" in str(e.value) and "requires finetune" in str(e.value)
    assert verify_attestation({"status": "pass"})[0].startswith("schema:")


def test_override_yields_unverified_never_pass(attestation):
    p, m = attestation(status="FAIL")
    g = check_gate(gcfg(p, m, override_unverified=True))
    assert g.state == "UNVERIFIED" and g.reasons and not g.verified


def _data(att_manifest, gate, **src):
    return OmegaConf.create({"gate": gate, **src})


def test_attestation_bound_to_configured_source(attestation, tmp_path):
    p, m = attestation()
    other = tmp_path / "other_train.jsonl"
    other.write_text('{"audio_filepath":"x.wav","duration":1.0,"text":"y"}\n')
    gate = {"attestation_path": str(p), "required": True, "max_age_hours": 168, "override_unverified": False,
            "manifest_files": {}}                                  # empty map used to be enough to keep PASS
    ok = _data(m, gate, manifest_filepath=str(m))
    assert check_gate(ok.gate, family="core").verified
    bad = _data(m, gate, manifest_filepath=str(other))
    with pytest.raises(GateError, match="not covered by the attestation"):
        check_gate(bad.gate, family="core")
    # unrelated entry in manifest_files does not rescue a different consumed source
    gate2 = dict(gate, manifest_files={"train": str(m)})
    with pytest.raises(GateError, match="not covered by the attestation"):
        check_gate(_data(m, gate2, manifest_filepath=str(other)).gate, family="core")
    # tarred and SHAR sources: tarred manifest is bound; SHAR dir must be listed explicitly
    assert check_gate(_data(m, gate, tarred={"manifest_filepath": str(m), "tarred_audio_filepaths": "a"}).gate,
                      family="core").verified
    with pytest.raises(GateError, match="source not bound"):
        check_gate(_data(m, gate, shar_path=str(tmp_path)).gate, family="core")


def test_validation_manifest_is_bound(attestation, tmp_path):
    p, m = attestation()
    other = tmp_path / "val_other.jsonl"
    other.write_text('{"audio_filepath":"v.wav","duration":1.0,"text":"z"}\n')
    gate = {"attestation_path": str(p), "required": True, "max_age_hours": 168, "override_unverified": False,
            "manifest_files": {}}
    assert check_gate(_data(m, gate, manifest_filepath=str(m), validation_manifest=str(m)).gate, family="core").verified
    with pytest.raises(GateError, match="val_other.jsonl is not covered"):
        check_gate(_data(m, gate, manifest_filepath=str(m), validation_manifest=str(other)).gate, family="core")
    with pytest.raises(GateError, match="val_other.jsonl is not covered"):
        check_gate(_data(m, gate, manifest_filepath=str(m), validation_manifest=[str(m), str(other)]).gate, family="core")


def test_shar_listed_files_inside_dir_and_cover_index(attestation, tmp_path):
    p, m = attestation()
    shar = tmp_path / "shar"
    shar.mkdir()
    idx = shar / "cuts.000000.jsonl"
    idx.write_bytes(m.read_bytes())                    # same bytes as the attested train manifest
    base = {"attestation_path": str(p), "required": True, "max_age_hours": 168, "override_unverified": False}
    ok = dict(base, manifest_files={"train": str(idx)})
    assert check_gate(_data(m, ok, shar_path=str(shar)).gate, family="core").verified
    (shar / "cuts.000001.jsonl").write_text("{}\n")        # an index file the listing does not cover
    with pytest.raises(GateError, match="cuts.000001.jsonl is not listed"):
        check_gate(_data(m, ok, shar_path=str(shar)).gate, family="core")
    other = tmp_path / "shar2"
    other.mkdir()
    (other / "cuts.000000.jsonl").write_bytes(m.read_bytes())
    outside = dict(base, manifest_files={"train": str(other / "cuts.000000.jsonl")})
    with pytest.raises(GateError, match="is not listed"):
        check_gate(_data(m, outside, shar_path=str(shar)).gate, family="core")
