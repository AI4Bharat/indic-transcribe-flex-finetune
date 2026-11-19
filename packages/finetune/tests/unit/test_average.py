import json
import math

import pytest

from helpers import PyTensor
from indic_transcribe_finetune.checkpoints.average import (AveragingError, Candidate, average_run, average_states,
                                                           check_compatible, select_top_k)


def cand(name, step, score, w=1.0, tok="T", prm="P", extra=None, shape=(2,), dtype="torch.bfloat16"):
    st = {"enc.w": PyTensor([w, w * 2], shape, dtype), "dec.w": PyTensor([w], (1,), "torch.float32"),
          "bn.num_batches_tracked": PyTensor([5], (1,), "torch.int64")}
    st.update(extra or {})
    return Candidate(name, step, score, st, tok, prm)


def test_select_top_k_with_step_separation_and_inf_filter():
    cs = [cand("a", 1000, 0.30), cand("b", 1100, 0.20), cand("c", 1400, 0.25), cand("d", 2000, 0.10),
          cand("e", 3000, math.inf), cand("f", 4000, 0.5)]
    top = select_top_k(cs, k=3, min_step_separation=200)
    assert [c.path for c in top] == ["d", "b", "c"]               # a is within 200 steps of b? 100 apart: dropped
    assert "e" not in [c.path for c in select_top_k(cs, k=6, min_step_separation=0)]
    with pytest.raises(AveragingError):
        select_top_k([cand("x", 1, math.inf)])


def test_average_fp32_and_excludes_counters():
    out = average_states([cand("a", 1, 0.1, 1.0), cand("b", 2, 0.2, 3.0)])
    assert out["enc.w"].values == [2.0, 4.0] and out["enc.w"].dtype == "torch.float32"
    assert "bn.num_batches_tracked" not in out


def test_refuses_mismatches():
    a = cand("a", 1, 0.1)
    with pytest.raises(AveragingError, match="tokenizer hash"):
        check_compatible([a, cand("b", 2, 0.1, tok="OTHER")])
    with pytest.raises(AveragingError, match="prompt schema"):
        check_compatible([a, cand("b", 2, 0.1, prm="OTHER")])
    with pytest.raises(AveragingError, match="parameter names differ"):
        check_compatible([a, cand("b", 2, 0.1, extra={"adapter.w": PyTensor([1.0])})])
    with pytest.raises(AveragingError, match="shape mismatch"):
        check_compatible([a, cand("b", 2, 0.1, shape=(3,))])
    with pytest.raises(AveragingError, match="at least 2"):
        check_compatible([a])


def test_average_run_writes_provenance(tmp_path):
    d = tmp_path / "run" / "checkpoints"
    d.mkdir(parents=True)
    states = {}
    for i, w in enumerate((1.0, 3.0, 5.0)):
        n = f"m--step={1000*(i+1)}.ckpt"
        (d / n).write_bytes(b"x" * (i + 1))
        states[n] = {"enc.w": PyTensor([w, w], (2,), "torch.float32")}
    saved = {}
    meta = average_run(tmp_path / "run", {n: 0.1 * (i + 1) for i, n in enumerate(states)}, tmp_path / "avg.pt",
                       k=2, tokenizer_hash="T", prompt_schema_hash="P",
                       loader=lambda p: states[p.name], saver=lambda sd, p: saved.update(sd) or open(p, "w").write("ok"))
    assert meta["k"] == 2 and meta["precision"] == "fp32" and len(meta["sources"][0]["sha256"]) == 64
    assert saved["enc.w"].values == [2.0, 2.0]                     # top-2 by score = steps 1000, 2000
    assert json.loads((tmp_path / "avg.pt.average.json").read_text())["k"] == 2
    with pytest.raises(AveragingError, match="not found"):
        average_run(tmp_path / "run", {"nope.ckpt": 0.1}, tmp_path / "x", tokenizer_hash="T", prompt_schema_hash="P")
