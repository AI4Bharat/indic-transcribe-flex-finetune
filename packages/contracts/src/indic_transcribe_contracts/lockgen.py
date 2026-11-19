"""Generation and verification of ``contracts.lock.json``.

The lock freezes everything other packages pin: contract version, schema
digests, language and mode inventories, prompt tuples, tokenizer file hashes and
(when the released spl tokenizers are available) the language/prompt token ids.
"""
from __future__ import annotations

import hashlib
import json
from importlib import resources
from pathlib import Path

from . import policy
from .languages import CORE_LANGUAGES, FLEX_LANGUAGES, LANGUAGES
from .modes import MODEL_MODES, mode_tuple_table, prompt_tokens
from .reason_codes import REASON_CODE_ENUM
from .schemas import SCHEMA_NAMES, render
from .tokenizer_lock import TOKENIZER_LOCK, VOCAB_SIZE, tokenizer_hash
from .version import CONTRACT_VERSION, CONTRACTS_DEPENDENCY, PACKAGE_VERSION

LOCK_NAME = "contracts.lock.json"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_schema_hash(model: str) -> str:
    """Hash of the model's prompt schema: layout template + supported modes + tuples + language list."""
    doc = {
        "model": model,
        "modes": {m: list(mode_tuple_table()[m]) for m in MODEL_MODES[model]},
        "languages": list(CORE_LANGUAGES if model == "core" else FLEX_LANGUAGES),
        "native_prompts": {l: list(prompt_tokens(l, "native", model))
                           for l in (CORE_LANGUAGES if model == "core" else FLEX_LANGUAGES)},
    }
    return _sha(json.dumps(doc, sort_keys=True, ensure_ascii=False))


def build_lock(spl_token_ids: dict[str, dict[str, int]] | None = None) -> dict:
    lock = {
        "contract_version": CONTRACT_VERSION,
        "package": {"name": "indic-transcribe-contracts", "version": PACKAGE_VERSION,
                    "dependency": CONTRACTS_DEPENDENCY},
        "schemas": {n: {"sha256": _sha(render(n))} for n in SCHEMA_NAMES},
        "reason_codes_sha256": _sha(json.dumps(list(REASON_CODE_ENUM))),
        "languages": {
            "core": list(CORE_LANGUAGES), "flex": list(FLEX_LANGUAGES),
            "registry_sha256": _sha(json.dumps({k: [v.name, v.iso639_3, list(v.scripts), v.group,
                                                    list(v.digit_sets)] for k, v in LANGUAGES.items()},
                                               ensure_ascii=False, sort_keys=True)),
        },
        "modes": {"tuples": mode_tuple_table(), "model_modes": {k: list(v) for k, v in MODEL_MODES.items()}},
        "tokenizer": {
            "vocab_size": VOCAB_SIZE, "files": TOKENIZER_LOCK,
            "tokenizer_hash": {m: tokenizer_hash(m) for m in TOKENIZER_LOCK},
            "prompt_schema_hash": {m: prompt_schema_hash(m) for m in TOKENIZER_LOCK},
        },
        "policy": {k: v for k, v in vars(policy).items() if k.isupper() and not k.startswith("_")},
    }
    if spl_token_ids:
        lock["tokenizer"]["lang_token_ids"] = spl_token_ids
    return lock


def render_lock(lock: dict) -> str:
    return json.dumps(lock, indent=2, ensure_ascii=False, sort_keys=True, default=list) + "\n"


def lock_path() -> Path:
    return Path(str(resources.files("indic_transcribe_contracts").joinpath(LOCK_NAME)))


def load_lock() -> dict:
    return json.loads(lock_path().read_text(encoding="utf-8"))


def lang_token_ids_from_dirs(dirs: dict[str, Path]) -> dict[str, dict[str, int]]:
    import sentencepiece as spm

    out = {}
    for model, d in dirs.items():
        spl = spm.SentencePieceProcessor(model_file=str(Path(d) / "tokenizer_spl_tokens.model"))
        langs = CORE_LANGUAGES if model == "core" else FLEX_LANGUAGES
        out[model] = {l: spl.piece_to_id(f"<|{l}|>") for l in langs}
    return out


def verify_lock() -> list[str]:
    """Problems between the committed lock and what this code would generate."""
    committed = load_lock()
    fresh = build_lock(committed.get("tokenizer", {}).get("lang_token_ids"))
    return [] if render_lock(committed) == render_lock(fresh) else ["contracts.lock.json is stale; regenerate"]
