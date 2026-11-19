"""Run-directory interface for downstream packages (eval / average / export).

Layout (``itf.run_layout/v1``)::

    <output_dir>/<run.name>/
        run_manifest.json          contract record (itf.run-manifest/v1.0, validated by the contracts
                                   package); written when the runtime is known, finalised with checkpoints.
                                   ``run_id`` = "<run.name>-<first 12 hex of resolved_config_sha256>".
        run_state.json             our own operational state (itf.run-state/v1): status, FULL
                                   resolved_config_sha256, world_size, flags, warnings, resume point,
                                   parameter-report summary, contract_valid + problems.
        resolved_config.yaml       redacted resolved config (its sha256 == resolved_config_sha256)
        inputs.lock.json           verified gate attestation (or UNVERIFIED reasons) + model identity
        parameter_report.json      trainable-parameter report
        model_config.derived.yaml  model config derived from the .nemo
        checkpoints/               Lightning .ckpt files; ``*-last.ckpt`` is the resume point

The contracts run-manifest schema (>= 1.0.1) carries the optional ``resolved_config_sha256``; the manifest
written here always sets it. ``run_id`` embeds its first 12 hex digits.
"""
from __future__ import annotations

import datetime as dt
import importlib.metadata as md
import os
import platform
import re
import json
from pathlib import Path

from .adapters import contracts

STATE_SCHEMA = "itf.run-state/v1"
MANIFEST_SCHEMA = "itf.run-manifest/v1.0"
LAYOUT = "itf.run_layout/v1"
FILES = {"manifest": "run_manifest.json", "state": "run_state.json", "config": "resolved_config.yaml",
         "inputs": "inputs.lock.json", "params": "parameter_report.json",
         "model_config": "model_config.derived.yaml", "checkpoints": "checkpoints"}


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def detect_world_size(default: int = 1) -> int:
    for k in ("WORLD_SIZE", "SLURM_NTASKS"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return default


def is_rank_zero() -> bool:
    for k in ("RANK", "SLURM_PROCID"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k]) == 0
    return True


def write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))
    os.replace(tmp, path)


# ------------------------------------------------------------------ run_state.json
def read(run_dir: str | Path) -> dict:
    return json.loads((Path(run_dir) / FILES["state"]).read_text())


def update(run_dir: str | Path, **fields) -> dict:
    m = read(run_dir)
    m.update(fields)
    m["updated_at"] = now_iso()
    write_json_atomic(Path(run_dir) / FILES["state"], m)
    return m


# ------------------------------------------------------------------ checkpoints
def checkpoint_step(name: str) -> int:
    m = re.search(r"step=(\d+)", name)
    return int(m.group(1)) if m else 0


def list_checkpoints(run_dir: str | Path, with_sha256: bool = False) -> list[dict]:
    d = Path(run_dir) / FILES["checkpoints"]
    if not d.is_dir():
        return []
    out = []
    for p in sorted(d.glob("*.ckpt")):
        e = {"path": f"{FILES['checkpoints']}/{p.name}", "step": checkpoint_step(p.name)}
        if with_sha256:
            from .models.loader import sha256_file
            e["sha256"] = sha256_file(p)
        out.append(e)
    return out


def find_resume_ckpt(run_dir: str | Path) -> Path | None:
    d = Path(run_dir) / FILES["checkpoints"]
    if not d.is_dir():
        return None
    last = sorted(d.glob("*-last.ckpt")) + sorted(d.glob("last.ckpt"))
    return last[-1] if last else None


# ------------------------------------------------------------------ run_manifest.json
def _ver(dist: str) -> str:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return "unknown"


def collect_runtime(nemo_version: str | None, allow_untested: bool) -> dict:
    cuda = cudnn = "unknown"
    try:
        import torch
        cuda = str(torch.version.cuda or "unknown")
        cudnn = str(torch.backends.cudnn.version() or "unknown")
    except Exception:  # noqa: BLE001
        pass
    env = os.environ.get
    return {"nemo": nemo_version or "unknown", "python": platform.python_version(), "torch": _ver("torch"),
            "cuda": cuda, "cudnn": cudnn, "lightning": _ver("lightning"), "lhotse": _ver("lhotse"),
            "sentencepiece": _ver("sentencepiece"), "ffmpeg_build": env("ITF_FFMPEG_BUILD", "unknown"),
            "soxr_build": env("ITF_SOXR_BUILD", "unknown"),
            "container_digest": env("ITF_CONTAINER_DIGEST", "unknown"),
            "shim_commit": env("ITF_SHIM_COMMIT", "unknown"), "allow_untested": bool(allow_untested)}


def build_manifest(*, run_name: str, config_sha256: str, family: str, revision: str | None, nemo_sha256: str,
                   tokenizer_hash: str, prompt_schema_hash: str, runtime: dict, gate, regime: str,
                   output_modes: list[str], flex_modes_unverified: bool, checkpoints: list[dict],
                   contracts_sha256: str | None, created_at: str | None = None) -> dict:
    att = gate.attestation or {}
    splits = att.get("split_manifest_hashes", {})
    data = {"attestation_sha256": gate.sha256 or "", "attestation_status": gate.state,
            "dataset_hash": att.get("dataset_hash", ""),
            "train_manifest_hashes": [splits["train"]] if "train" in splits else []}
    if "dev" in splits:
        data["dev_manifest_hashes"] = [splits["dev"]]
    doc = {"schema_version": MANIFEST_SCHEMA, "contract_version": contracts.CONTRACT_VERSION,
           "contracts_dependency": contracts.CONTRACTS_DEPENDENCY, "contracts_sha256": contracts_sha256 or "",
           "run_id": f"{run_name}-{config_sha256[:12]}", "created_at": created_at or now_iso(),
           "model": {"family": family, "revision": revision or "", "nemo_sha256": nemo_sha256,
                     "tokenizer_hash": tokenizer_hash, "prompt_schema_hash": prompt_schema_hash},
           "runtime": runtime, "data": data, "regime": regime, "recipe_status": "starting_default",
           "output_modes": output_modes, "flex_modes_unverified": flex_modes_unverified,
           "resolved_config_sha256": config_sha256}
    if checkpoints:
        doc["checkpoints"] = checkpoints
    return doc


def write_manifest(run_dir: str | Path, doc: dict) -> list[str]:
    """Write run_manifest.json; return contract problems (also recorded in run_state.json)."""
    problems = contracts.validate_run_manifest(doc)
    write_json_atomic(Path(run_dir) / FILES["manifest"], doc)
    update(run_dir, contract_valid=not problems, contract_problems=problems)
    return problems
