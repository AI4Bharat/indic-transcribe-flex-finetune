"""WP6 NeMo-dependent checks. Run on a host with NeMo 3.1.0:  pytest -m nemo tests/nemo
Env: ITF_CORE_NEMO / ITF_FLEX_NEMO (released .nemo), ITF_PARITY_FIXTURES (>= 20-row JSONL), ITF_EVAL_MANIFEST,
ITF_LICENSE_DIR. Everything here is UNVERIFIED until it has been run (see docs/finetune/evaluation.md, docs/finetune/export.md)."""
import json
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.nemo


def _need(*names):
    vals = [os.environ.get(n) for n in names]
    if not all(vals):
        pytest.skip(f"set {', '.join(names)}")
    return vals


def test_nemo_transcriber_runs_on_manifest(tmp_path):
    model, manifest = _need("ITF_CORE_NEMO", "ITF_EVAL_MANIFEST")
    from indic_transcribe_finetune.eval.run import evaluate
    rep = evaluate(model, manifest, str(tmp_path), batch_size=4, limit=8)
    assert rep["aggregate"]["macro"]["n_cells"] >= 1 and rep["rtfx"]["rtfx"]


def test_nemo_export_reload_decode_parity(tmp_path):
    model, fixtures, lic = _need("ITF_CORE_NEMO", "ITF_PARITY_FIXTURES", "ITF_LICENSE_DIR")
    from indic_transcribe_finetune.export import nemo_export
    from indic_transcribe_finetune.export.parity import parity_report
    # re-pack the base weights unchanged: reload must be byte/decode-identical
    wts = tmp_path / "pre_export.ckpt"
    wts.write_bytes(nemo_export.extract_member(model, "model_weights.ckpt"))      # the "trained" pre-export state
    out = nemo_export.repack_nemo(model, tmp_path / "e.nemo", wts.read_bytes())
    rep = parity_report(model, out, "nemo", "core", fixtures, "fp32", source_weights=wts)
    assert rep["state"] == "pass", rep["reasons"]


def test_safetensors_package_reloads_and_decodes_identically(tmp_path):
    model, fixtures, lic = _need("ITF_CORE_NEMO", "ITF_PARITY_FIXTURES", "ITF_LICENSE_DIR")
    pytest.skip("needs the IndicTranscribeModel safetensors loader decode path on NeMo 3.1.0 (not yet run)")


def test_adapter_export_apply_decode_parity(tmp_path):
    _need("ITF_CORE_NEMO", "ITF_PARITY_FIXTURES")
    pytest.skip("needs a trained adapter checkpoint from the Core adapter smoke (GPU)")
