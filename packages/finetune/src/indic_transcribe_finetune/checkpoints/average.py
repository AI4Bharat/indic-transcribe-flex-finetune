"""Guarded FP32 top-k checkpoint averaging (D-17 merge-back, default k=5).

Refuses to average checkpoints whose architecture or tokenizer differ: identical parameter names, shapes,
dtype families, ``tokenizer_hash`` and ``prompt_schema_hash`` are required. Optimiser/scheduler state and
``num_batches_tracked`` buffers are excluded. Accumulation is FP32 (inputs are upcast); the result keeps
FP32 and records the source checkpoint hashes. No SLERP and no EMA in v1.

State dicts are duck-typed: anything with ``shape``, ``dtype``, ``float()``, ``+`` and ``/`` (torch
tensors; the CPU tests use a pure-Python fake). Loading ``.ckpt`` files imports torch lazily and uses
``weights_only=True`` (no arbitrary unpickling).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from ..errors import ItfError
from ..models.loader import sha256_file

EXCLUDE_SUBSTR = ("num_batches_tracked",)


class AveragingError(ItfError):
    pass


@dataclass
class Candidate:
    path: str
    step: int
    score: float                  # lower is better (selection score)
    state: dict = field(repr=False, default_factory=dict)
    tokenizer_hash: str = ""
    prompt_schema_hash: str = ""
    sha256: str = ""


def select_top_k(cands: list[Candidate], k: int = 5, min_step_separation: int = 200) -> list[Candidate]:
    """Best ``k`` by score (finite only), greedily enforcing a minimum step separation (D-17 / design 3.4)."""
    chosen: list[Candidate] = []
    for c in sorted((c for c in cands if c.score == c.score and c.score != float("inf")), key=lambda c: c.score):
        if all(abs(c.step - o.step) >= min_step_separation for o in chosen):
            chosen.append(c)
        if len(chosen) == k:
            break
    if not chosen:
        raise AveragingError("no finite-score checkpoints to average (every candidate tripped the guard?)")
    return chosen


def _dtype_family(dt) -> str:
    s = str(dt)
    return "float" if ("float" in s or "bfloat" in s or "half" in s) else s


def check_compatible(cands: list[Candidate]) -> None:
    if len(cands) < 2:
        raise AveragingError("need at least 2 checkpoints to average")
    a = cands[0]
    for c in cands[1:]:
        if c.tokenizer_hash != a.tokenizer_hash:
            raise AveragingError(f"tokenizer hash mismatch: {c.path} vs {a.path}; refusing to average")
        if c.prompt_schema_hash != a.prompt_schema_hash:
            raise AveragingError(f"prompt schema hash mismatch: {c.path} vs {a.path}; refusing to average")
        ka = {k for k in a.state if not any(x in k for x in EXCLUDE_SUBSTR)}
        kc = {k for k in c.state if not any(x in k for x in EXCLUDE_SUBSTR)}
        if ka != kc:
            diff = sorted(ka ^ kc)[:5]
            raise AveragingError(f"parameter names differ ({len(ka ^ kc)} keys, e.g. {diff}): architectures differ")
        for k in ka:
            if tuple(a.state[k].shape) != tuple(c.state[k].shape):
                raise AveragingError(f"shape mismatch for {k}: {tuple(a.state[k].shape)} vs {tuple(c.state[k].shape)}")
            if _dtype_family(a.state[k].dtype) != _dtype_family(c.state[k].dtype):
                raise AveragingError(f"dtype family mismatch for {k}")


def average_states(cands: list[Candidate]) -> dict:
    """Uniform FP32 mean of float tensors; non-float tensors (ints, e.g. counters) are taken from the best one."""
    check_compatible(cands)
    out = {}
    n = len(cands)
    for k in cands[0].state:
        if any(x in k for x in EXCLUDE_SUBSTR):
            continue
        v0 = cands[0].state[k]
        if _dtype_family(v0.dtype) != "float":
            out[k] = v0
            continue
        acc = v0.float()
        for c in cands[1:]:
            acc = acc + c.state[k].float()
        out[k] = acc / n
    return out


def load_ckpt_state(path: str | Path) -> dict:
    import torch
    obj = torch.load(str(path), map_location="cpu", weights_only=True)
    return obj.get("state_dict", obj)


def average_run(run_dir: str | Path, scores: dict[str, float], out_path: str | Path, *, k: int = 5,
                min_step_separation: int = 200, tokenizer_hash: str, prompt_schema_hash: str,
                loader=load_ckpt_state, saver=None) -> dict:
    """Average the top-k checkpoints of a run directory. ``scores``: checkpoint filename -> selection score."""
    from .. import run_manifest as rm
    d = Path(run_dir) / rm.FILES["checkpoints"]
    cands = []
    for name, score in scores.items():
        p = d / name
        if not p.is_file():
            raise AveragingError(f"checkpoint {name} not found in {d}")
        cands.append(Candidate(str(p), rm.checkpoint_step(name), score, loader(p), tokenizer_hash,
                               prompt_schema_hash, sha256_file(p)))
    top = select_top_k(cands, k, min_step_separation)
    avg = average_states(top)
    if saver is None:
        def saver(sd, path):
            import torch
            torch.save({"state_dict": sd}, str(path))
    saver(avg, out_path)
    meta = {"schema": "itf.average/v1", "k": len(top), "precision": "fp32", "min_step_separation": min_step_separation,
            "sources": [{"name": Path(c.path).name, "step": c.step, "score": c.score, "sha256": c.sha256} for c in top],
            "tokenizer_hash": tokenizer_hash, "prompt_schema_hash": prompt_schema_hash}
    Path(str(out_path) + ".average.json").write_text(json.dumps(meta, indent=2))
    return meta
