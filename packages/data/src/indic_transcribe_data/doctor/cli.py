"""CLI for the back half: ``itdb-back`` (stand-alone) and ``register(subparsers)`` for the main ``itdb`` CLI.

Commands: run (whole back half), pack, readback, attest, verify-attestation, doctor.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def register(sub: argparse._SubParsersAction) -> None:
    r = sub.add_parser("backhalf", help="dedup, split, mix, pack, read-back, report, attest a front-half run directory")
    r.add_argument("run_dir")
    r.add_argument("out_dir")
    r.add_argument("--model", choices=["core", "flex"], default=None, help="default: from FINAL.json; a contradicting value is an error")
    r.add_argument("--registry", help="split registry JSON (reuse it across appends to keep splits stable)")
    r.add_argument("--tokenizer-dir", help="locked tokenizer directory (without it the attestation is UNVERIFIED)")
    r.add_argument("--no-near-dedup", action="store_true")
    r.add_argument("--lhotse-readback", action="store_true")
    r.add_argument("--export-profile", choices=["internal", "public"], default="internal")
    r.add_argument("--license-registry")
    r.add_argument("--nemo-python", help="NeMo 3.x interpreter for the NeMo-tar read-back (default $ITDB_NEMO_PYTHON)")
    r.set_defaults(fn=_run)
    b = sub.add_parser("readback", help="full read-back of a packed directory")
    b.add_argument("pack_dir")
    b.set_defaults(fn=_readback)
    v = sub.add_parser("verify-attestation", help="check an attestation against a packed directory")
    v.add_argument("attestation")
    v.add_argument("pack_dir")
    v.set_defaults(fn=_verify)
    d = sub.add_parser("doctor", help="environment, ffmpeg, licence closure, secret/path scan")
    d.add_argument("--repo", default=None, help="repository root to scan")
    d.add_argument("--json", action="store_true")
    d.set_defaults(fn=_doctor)


def _run(a) -> int:
    from ..attest.final import FinalError
    from ..attest.pipeline import run_backhalf
    try:
        s = run_backhalf(a.run_dir, a.out_dir, model=a.model, registry_path=a.registry, tokenizer_dir=a.tokenizer_dir,
                         near_dedup=not a.no_near_dedup, lhotse_readback=a.lhotse_readback, export_profile=a.export_profile,
                         license_registry=a.license_registry, nemo_python=a.nemo_python)
    except FinalError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 3
    print(json.dumps(s, indent=1))
    return 0 if s["status"] == "PASS" else (2 if s["status"] == "UNVERIFIED" else 1)


def _readback(a) -> int:
    from ..pack.readback import readback
    rep = readback(a.pack_dir)
    print(json.dumps(rep.to_json(), indent=1))
    return 0 if rep.ok else 1


def _verify(a) -> int:
    from ..attest.gate import verify_attestation
    errs = verify_attestation(json.loads(Path(a.attestation).read_text(encoding="utf-8")), a.pack_dir)
    print("\n".join(errs) if errs else "attestation fresh and valid")
    return 1 if errs else 0


def _doctor(a) -> int:
    from .checks import run_doctor
    rep = run_doctor(a.repo)
    if a.json:
        print(json.dumps(rep.to_json(), indent=1))
    else:
        for c in rep.checks:
            print(f"[{c.status:>4}] {c.name}: {c.detail}")
    return 0 if rep.ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="itdb-back")
    sub = p.add_subparsers(dest="cmd", required=True)
    register(sub)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
