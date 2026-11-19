"""Validators: JSON Schema (structure) plus semantic checks (cross-field contract rules)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from jsonschema import Draft202012Validator, FormatChecker

from . import policy
from .languages import LANGUAGES, MODEL_LANGUAGES, MODELS
from .modes import MODEL_MODES, mode_from_nemo_flags
from .reason_codes import severity
from .schemas import load_schema
from .text_checks import check_target_text
from .version import is_compatible

_FORMATS = FormatChecker()
_VALIDATORS: dict[str, Draft202012Validator] = {}


class ContractError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__("; ".join(errors[:8]) + (f" (+{len(errors) - 8} more)" if len(errors) > 8 else ""))


def _validator(name: str) -> Draft202012Validator:
    if name not in _VALIDATORS:
        _VALIDATORS[name] = Draft202012Validator(load_schema(name), format_checker=_FORMATS)
    return _VALIDATORS[name]


def _has_nonfinite(x) -> bool:
    if isinstance(x, float):
        return math.isnan(x) or math.isinf(x)
    if isinstance(x, dict):
        return any(_has_nonfinite(v) for v in x.values())
    if isinstance(x, list):
        return any(_has_nonfinite(v) for v in x)
    return False


def schema_errors(name: str, row) -> list[str]:
    errs = []
    if _has_nonfinite(row):
        errs.append("non-finite number (NaN/Inf)")
    # bool is an int subclass in Python; JSON Schema already treats it as boolean, never integer.
    for e in sorted(_validator(name).iter_errors(row), key=lambda e: list(map(str, e.absolute_path))):
        loc = "/".join(map(str, e.absolute_path)) or "<root>"
        errs.append(f"{loc}: {e.message[:200]}")
    return errs


def _check_model(model: str | None, lang: str, mode: str, errs: list[str]) -> None:
    if model is None:
        return
    if model not in MODELS:
        errs.append(f"unknown model {model!r}")
        return
    if lang not in MODEL_LANGUAGES[model]:
        errs.append(f"language {lang!r} unsupported by {model} [language_unsupported_for_model]")
    if mode not in MODEL_MODES[model]:
        errs.append(f"mode {mode!r} unsupported by {model} [mode_unsupported_for_model]")


# --------------------------------------------------------------------- NeMo row
def validate_nemo_row(row, model: str | None = None) -> list[str]:
    """Errors for one NeMo AED manifest row ([] = valid). With ``model`` the
    language and mode must also be supported by that released model."""
    errs = schema_errors("nemo_manifest_row", row)
    if errs:
        return errs
    if not (row["lang"] == row["source_lang"] == row["target_lang"]):
        errs.append("lang, source_lang and target_lang must be equal for ASR [lang_mismatch]")
    try:
        mode = mode_from_nemo_flags(row["itn"], row["romanized"])
    except ValueError as exc:  # unreachable after schema, kept for defence in depth
        errs.append(f"{exc} [mode_tuple_invalid]")
        return errs
    _check_model(model, row["lang"], mode.name, errs)
    # A training manifest holds only rows that survived QA: hard failures and the
    # script-purity quarantine (D-8) are errors. The unexpected-run rule needs the
    # source's code-switch allowlist, which lives on the canonical row, not here.
    for r in check_target_text(row["text"], row["lang"], mode.name, code_switch_allowed=True).reasons:
        if severity(r) == "hard_fail" or r == "script_purity_quarantine":
            errs.append(f"text: {r}")
    return errs


# ---------------------------------------------------------------- canonical row
_DECISION_RANK = {"pass": 0, "warn": 1, "review": 2, "quarantine": 3, "fail": 4}
_SEV_TO_MIN_DECISION = {"warn": "warn", "review": "review", "quarantine": "quarantine", "hard_fail": "fail"}


def validate_canonical_row(row, model: str | None = None) -> list[str]:
    errs = schema_errors("canonical_manifest_row", row)
    if errs:
        return errs
    if not is_compatible(row["contract_version"]):
        errs.append("contract_version not readable [contract_version_mismatch]")
    lg, aud, txt, q = row["language"], row["audio"], row["text"], row["quality"]
    mode = row["output_mode"]
    if lg["source_lang"] != lg["target_lang"]:
        errs.append("source_lang != target_lang for ASR [lang_mismatch]")
    lang = LANGUAGES[lg["target_lang"]]
    accepted = ("Latn",) if mode == "romanized" else lang.scripts   # 1.0.2: secondary scripts (sd-Arab) stay readable
    if lg["script"] not in accepted:
        errs.append(f"script {lg['script']!r} not in {accepted} for {lang.code}/{mode} [script_mismatch_hard]")
    if lg["bcp47"] != f"{lang.code}-{lg['script']}":
        errs.append("bcp47 does not equal <lang>-<script>")
    if abs(aud["duration"] - aud["num_samples"] / aud["sample_rate"]) > 0.5 / aud["sample_rate"]:
        errs.append("duration != num_samples/sample_rate [duration_mismatch]")
    if aud["duration"] < policy.DURATION["structural_min_sec"]:
        errs.append("duration below structural minimum [duration_below_structural_min]")
    _check_model(model, lang.code, mode, errs)
    if mode not in txt["targets"]:
        errs.append(f"text.targets lacks the {mode!r} target selected by output_mode")
    derived: set[str] = set()
    for tmode, tgt in txt["targets"].items():
        for r in check_target_text(tgt["text"], lang.code, tmode).reasons:
            derived.add(r)
    codes = set(q["reason_codes"])
    if q["decision"] in ("pass", "warn") and any(severity(c) in ("hard_fail", "quarantine") for c in codes):
        errs.append("decision pass/warn carries quarantine/hard_fail reason codes")
    if q["decision"] == "pass" and codes:
        errs.append("decision pass must not carry reason codes (use warn)")
    for c in codes:
        need = _SEV_TO_MIN_DECISION[severity(c)]
        if _DECISION_RANK[q["decision"]] < _DECISION_RANK[need]:
            errs.append(f"reason code {c} requires decision >= {need}")
    for r in derived:
        if severity(r) == "hard_fail" and not (q["decision"] == "fail" and r in codes):
            errs.append(f"text defect {r} must be recorded with decision=fail")
        elif severity(r) in ("quarantine", "review") and r not in codes:
            errs.append(f"text defect {r} not recorded in quality.reason_codes")
    if row["label"]["kind"] == "pseudo" and row["grouping"]["split"] != "train":
        errs.append("pseudo-labelled rows are train-only [pseudo_label_in_eval_split]")
    if row["provenance"]["contract_version"] != row["contract_version"]:
        errs.append("provenance.contract_version != contract_version")
    if row["audio"]["start_sample"] + row["audio"]["num_samples"] < 1:
        errs.append("empty sample span")
    return errs


def is_training_eligible(row: dict) -> bool:
    return not validate_canonical_row(row) and row["quality"]["decision"] in ("pass", "warn")


# -------------------------------------------------------------------- QA sidecar
def validate_qa_sidecar(doc) -> list[str]:
    errs = schema_errors("qa_sidecar", doc)
    if errs:
        return errs
    ids = set()
    codes_seen = set()
    for c in doc["checks"]:
        if c["check_id"] in ids:
            errs.append(f"duplicate check_id {c['check_id']!r}")
        ids.add(c["check_id"])
        if c["learned"] and c["status"] == "fail":
            errs.append(f"learned check {c['check_id']!r} may not fail (annotate or review only) [learned_metric_review]")
        if c["status"] in ("fail", "warn", "review") and "reason_code" not in c:
            errs.append(f"check {c['check_id']!r} has status {c['status']} without reason_code")
        if c["status"] == "skip" and not c.get("detail"):
            errs.append(f"skipped check {c['check_id']!r} must record a reason in detail")
        if "reason_code" in c:
            codes_seen.add(c["reason_code"])
            if c["learned"] and severity(c["reason_code"]) in ("hard_fail", "quarantine"):
                errs.append(f"learned check {c['check_id']!r} uses a rejecting reason code")
    if not codes_seen <= set(doc["reason_codes"]):
        errs.append("reason_codes must include every check reason_code")
    dec = doc["decision"]
    worst = max((_DECISION_RANK[_SEV_TO_MIN_DECISION[severity(c)]] for c in doc["reason_codes"]), default=0)
    if _DECISION_RANK[dec] < worst:
        errs.append("decision is milder than the worst reason code")
    if dec == "pass" and doc["reason_codes"]:
        errs.append("decision pass must not carry reason codes")
    return errs


# ------------------------------------------------------------------- attestation
def validate_attestation(doc) -> list[str]:
    errs = schema_errors("gate_attestation", doc)
    if errs:
        return errs
    if doc["status"] == "PASS":
        bad = [k for k, v in doc["invariants"].items() if not v]
        if bad:
            errs.append(f"status PASS but invariants false: {bad}")
        over = [k for k, v in doc["warning_budgets"].items() if not v["within"]]
        if over:
            errs.append(f"status PASS but warning budgets exceeded: {over}")
    for k, v in doc["warning_budgets"].items():
        if v["within"] != (v["observed"] <= v["budget"]):
            errs.append(f"warning budget {k!r}: 'within' disagrees with observed/budget")
    return errs


def validate_run_manifest(doc) -> list[str]:
    errs = schema_errors("run_manifest", doc)
    if errs:
        return errs
    fam = doc["model"]["family"]
    for m in doc["output_modes"]:
        if m not in MODEL_MODES[fam]:
            errs.append(f"output mode {m!r} unsupported by {fam}")
    if fam == "core" and doc["flex_modes_unverified"]:
        errs.append("flex_modes_unverified is meaningless for core")
    if fam == "flex" and set(doc["output_modes"]) != set(MODEL_MODES["flex"]) and not doc["flex_modes_unverified"]:
        errs.append("flex fine-tuning must cover all three modes unless flex_modes_unverified is stamped (D-18)")
    return errs


def validate_license_registry(doc) -> list[str]:
    return schema_errors("license_registry", doc)


VALIDATORS = {
    "nemo_manifest_row": validate_nemo_row,
    "canonical_manifest_row": validate_canonical_row,
    "qa_sidecar": validate_qa_sidecar,
    "gate_attestation": validate_attestation,
    "run_manifest": validate_run_manifest,
    "license_registry": validate_license_registry,
}


def validate(name: str, doc, **kw) -> list[str]:
    return VALIDATORS[name](doc, **kw) if kw else VALIDATORS[name](doc)


def assert_valid(name: str, doc, **kw) -> None:
    errs = validate(name, doc, **kw)
    if errs:
        raise ContractError(errs)
