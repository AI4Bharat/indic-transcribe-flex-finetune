"""Consume the data builder's gate attestation (DESIGN 2.6). Schema comes from the adapter.

``itf train`` refuses a missing/failed/stale attestation, recomputes the cheap hashes it can
(manifest files, tokenizer hash, prompt schema hash) and writes the verified attestation to the
run's ``inputs.lock.json``. An explicit override yields ``UNVERIFIED``, never ``PASS``.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

from .. import __version__
from ..adapters import contracts
from ..errors import GateError
from ..models.loader import sha256_bytes, sha256_file


@dataclass
class GateResult:
    state: str                      # PASS | UNVERIFIED
    attestation: dict | None
    sha256: str | None = None       # sha256 of the attestation file bytes
    reasons: list = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.state == "PASS"


def _ver(v: str) -> tuple:
    out = []
    for x in v.split("+")[0].split("."):
        digits = "".join(c for c in x if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _parse_time(s: str) -> dt.datetime:
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def verify_attestation(att: dict, *, family: str | None = None, manifest_files: dict | None = None, tokenizer_hash: str | None = None,
                       prompt_schema_hash: str | None = None, max_age_hours: float = 168,
                       now: dt.datetime | None = None) -> list[str]:
    """Return a list of failure reasons (empty = verified)."""
    why = contracts.validate_attestation(att)
    if why:
        return [f"schema: {w}" for w in why]
    out = []
    if att["status"] != "PASS":
        out.append(f"gate status is {att['status']!r}, not PASS")
    if family is not None and att["model_family"] != family:
        out.append(f"attestation is for model_family {att['model_family']!r}, run is {family!r}")
    if att["contract_version"] != contracts.CONTRACT_VERSION:
        out.append(f"contract_version {att['contract_version']!r} != {contracts.CONTRACT_VERSION!r}")
    if _ver(att["minimum_finetune_version"]) > _ver(__version__):
        out.append(f"attestation requires finetune >= {att['minimum_finetune_version']} (have {__version__})")
    now = now or dt.datetime.now(dt.timezone.utc)
    age = (now - _parse_time(att["created_at"])).total_seconds() / 3600
    if age > max_age_hours:
        out.append(f"attestation is stale: {age:.1f} h old (> {max_age_hours} h)")
    if age < -0.1:
        out.append("attestation created_at is in the future")
    if tokenizer_hash is not None and att["tokenizer_hash"] != tokenizer_hash:
        out.append("tokenizer_hash differs from the loaded model's tokenizer hash")
    if prompt_schema_hash is not None and att["model_prompt_schema_hash"] != prompt_schema_hash:
        out.append("model_prompt_schema_hash differs from the loaded model's prompt schema hash")
    hashes = att["split_manifest_hashes"]
    for split, path in (manifest_files or {}).items():
        if split not in hashes:
            out.append(f"split {split!r} is not covered by the attestation")
        elif not Path(path).is_file():
            out.append(f"manifest for split {split!r} not found: {path}")
        elif sha256_file(path) != hashes[split]:
            out.append(f"manifest hash for split {split!r} differs from the attested one (data changed after QA)")
    return out


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, (str, Path)):
        return [str(v)]
    try:
        return [str(x) for x in v]
    except TypeError:
        return [str(v)]


def _flat_paths(v) -> list:
    """str | path | list | dict(values) | OmegaConf container -> flat list of path strings."""
    if v is None:
        return []
    if hasattr(v, "_get_node"):
        from omegaconf import OmegaConf
        v = OmegaConf.to_container(v, resolve=True)
    if isinstance(v, dict):
        return [p for x in v.values() for p in _flat_paths(x)]
    return _as_list(v)


def _input_entries(data_cfg, files: list | None = None):
    ic = data_cfg.get("input_cfg")
    if not ic:
        return []
    if isinstance(ic, (str, Path)):
        if Path(str(ic)).is_file():
            import yaml
            if files is not None:
                files.append(str(ic))       # the input_cfg file itself is part of what is consumed
            return yaml.safe_load(Path(str(ic)).read_text()) or []
        return []
    from omegaconf import OmegaConf
    return (OmegaConf.to_container(ic, resolve=True) if hasattr(ic, "_get_node") else ic) or []


def shar_dirs(data_cfg) -> list[str]:
    """Every SHAR directory the run consumes (data.shar_path and input_cfg shar_path entries)."""
    if data_cfg is None:
        return []
    out = _flat_paths(data_cfg.get("shar_path"))
    for e in _input_entries(data_cfg):
        if isinstance(e, dict) and e.get("shar_path"):
            out += _flat_paths(e["shar_path"])
    return out


def _is_index_file(p: Path) -> bool:
    n = p.name
    return n in ("shar_index.json", "manifest.json") or n.endswith((".jsonl", ".jsonl.gz", ".jsonl.zst"))


def verify_shar_binding(shar_dir: str, listed: list[str]) -> list[str]:
    """Listed files must lie inside ``shar_dir`` and cover every index/manifest file of that directory."""
    d = Path(shar_dir)
    if not d.is_dir():
        return [f"SHAR directory not found: {shar_dir}"]
    root = d.resolve()
    inside = {Path(f).resolve() for f in listed if root in Path(f).resolve().parents}
    index = {p.resolve() for p in root.rglob("*") if p.is_file() and _is_index_file(p)}
    out = [] if index else [f"SHAR directory {shar_dir} contains no index/manifest files to bind"]
    for p in sorted(index - inside):
        out.append(f"SHAR index file {p} is not listed in data.gate.manifest_files (listed files must cover the directory's index)")
    return out


def consumed_manifests(data_cfg) -> tuple[list[str], list[str]]:
    """(manifest files the run will consume, reasons the source cannot be bound automatically)."""
    files, why = [], []
    if data_cfg is None:
        return files, ["no data config supplied: the attestation cannot be bound to the training source"]
    files += _flat_paths(data_cfg.get("manifest_filepath"))
    files += _flat_paths(data_cfg.get("validation_manifest"))      # validation data is consumed too: bind it
    tarred = data_cfg.get("tarred") or {}
    files += _flat_paths(tarred.get("manifest_filepath"))
    entries = _input_entries(data_cfg, files)
    found = False
    for e in entries:
        if isinstance(e, dict):
            for key in ("manifest_filepath", "shar_path"):
                if e.get(key):
                    found = True
                    if key == "manifest_filepath":
                        files += _flat_paths(e[key])
    if data_cfg.get("input_cfg") and not found and not files:
        why.append("input_cfg lists no manifest_filepath entries that can be bound")
    return files, why


def verify_source_binding(att: dict, data_cfg, manifest_files: dict) -> list[str]:
    """Every consumed manifest (train AND validation) must be covered by an attested split hash; every SHAR
    directory must be covered by listed files that lie inside it."""
    files, why = consumed_manifests(data_cfg)
    attested = set((att.get("split_manifest_hashes") or {}).values())
    covered = {str(v) for v in manifest_files.values()}
    out = []
    for w in why:
        if not covered:
            out.append(f"source not bound: {w}")
    sdirs = shar_dirs(data_cfg)
    for sd in sdirs:
        if not covered:
            out.append(f"source not bound: SHAR directory {sd}: list its index/manifest files in data.gate.manifest_files")
        else:
            out += verify_shar_binding(sd, sorted(covered))
    if not files and not covered and not sdirs:
        out.append("source not bound: no consumed manifest could be identified")
    for f in files:
        if not Path(f).is_file():
            out.append(f"consumed manifest not found: {f}")
        elif sha256_file(f) not in attested:
            out.append(f"consumed manifest {f} is not covered by the attestation (hash matches no attested split)")
    return out


def check_gate(gate_cfg, *, family=None, tokenizer_hash=None, prompt_schema_hash=None, now=None,
               data_cfg=None, bind_source: bool = True) -> GateResult:
    """Apply the run's ``data.gate`` policy. ``data_cfg`` (default: the parent ``data`` node of ``gate_cfg``)
    binds the attestation to the configured training source: every manifest the run consumes must hash to
    a split in the attestation."""
    if data_cfg is None and hasattr(gate_cfg, "_get_parent"):
        data_cfg = gate_cfg._get_parent()
    path = gate_cfg.get("attestation_path")
    reasons: list[str] = []
    att = None
    digest = None
    if not path:
        reasons.append("no attestation_path configured")
    elif not Path(path).is_file():
        reasons.append(f"attestation file not found: {path}")
    else:
        try:
            raw = Path(path).read_bytes()
            digest = sha256_bytes(raw)
            att = json.loads(raw)
        except json.JSONDecodeError as e:
            reasons.append(f"attestation is not valid JSON: {e}")
    if att is not None:
        reasons += verify_attestation(
            att, family=family, manifest_files=dict(gate_cfg.get("manifest_files") or {}), tokenizer_hash=tokenizer_hash,
            prompt_schema_hash=prompt_schema_hash, max_age_hours=gate_cfg.get("max_age_hours", 168), now=now)
        if bind_source:
            reasons += verify_source_binding(att, data_cfg, dict(gate_cfg.get("manifest_files") or {}))
    if not reasons:
        return GateResult("PASS", att, digest, [])
    if gate_cfg.get("required", True) and not gate_cfg.get("override_unverified", False):
        raise GateError("data gate refused training: " + "; ".join(reasons) +
                        ". Re-run the data builder (itdb) gate, or set data.gate.override_unverified=true "
                        "(run is then stamped UNVERIFIED).")
    return GateResult("UNVERIFIED", att, digest, reasons)
