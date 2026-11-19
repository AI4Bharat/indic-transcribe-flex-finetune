"""Publish-state machine. Publishable only if EVERY gate passes; a gate that was not evaluated is
``insufficient_evidence``, never ``pass``. An explicit override yields ``unverified`` metadata (model-card
warning), never ``pass``."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

REQUIRED_GATES = ("run_manifest_valid", "licence_closure", "secret_path_scan", "benchmark_usage_declared",
                  "exact_overlap_zero", "forgetting", "flex_modes", "safety", "tokenizer_parity",
                  "export_roundtrip")
SCHEMA = "itf.publish-state/v1"
# how a gate that `itf certify` cannot compute itself gets evaluated (shown instead of a bare "gate not evaluated")
GATE_HINTS = {
    "licence_closure": "run `itdb doctor --repo <your repo>` / `itf scan` and pass the result with --gate-file",
    "secret_path_scan": "run `itf scan <export dir>` and pass the result with --gate-file",
    "benchmark_usage_declared": "declare benchmark usage in a --gate-file JSON {gate: {state, reasons}}",
    "exact_overlap_zero": "needs the train/eval overlap check result via --gate-file",
    "tokenizer_parity": "run `itf parity` on the export and pass the result with --gate-file",
    "export_roundtrip": "run `itf export` then `itf parity` and pass the result with --gate-file",
    "flex_modes": "Flex only: per-mode evaluation",
}


def publish_state(gates: dict[str, dict], override: str | None = None, family: str = "core") -> dict:
    """``gates``: name -> {"state": pass|fail|insufficient_evidence|not_applicable, "reasons": [...]}."""
    reasons, states = [], []
    for g in REQUIRED_GATES:
        v = gates.get(g)
        if v is None:
            v = {"state": "insufficient_evidence", "reasons": [f"gate not evaluated by this command: {GATE_HINTS.get(g, 'supply it with --gate-file')}"]}
        s = v["state"]
        if s == "not_applicable":
            continue
        states.append(s)
        reasons += [f"{g}: {s}: {r}" for r in v.get("reasons", [])] if s != "pass" else []
        if s != "pass" and not v.get("reasons"):
            reasons.append(f"{g}: {s}")
    state = "fail" if "fail" in states else "insufficient_evidence" if "insufficient_evidence" in states else "pass"
    doc = {"schema": SCHEMA, "state": state, "publishable": state == "pass", "reasons": reasons,
           "gates": {g: gates.get(g, {"state": "insufficient_evidence", "reasons": ["gate not evaluated"]})
                     for g in REQUIRED_GATES}, "unverified_override": None,
           "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if override:
        doc.update(state="unverified", publishable=False, unverified_override=override)
        doc["model_card_warning"] = ("UNVERIFIED: published with an explicit override of failed or missing "
                                     f"gates ({override}). Do not present as certified.")
    return doc


def write(doc: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(doc, indent=2, sort_keys=True))
