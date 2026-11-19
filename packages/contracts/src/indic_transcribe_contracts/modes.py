"""Output-mode registry and prompt-slot tuples (D-10).

The released prompt is a fixed 10-token layout; only slots 6 (itn) and 7
(romanized) vary::

    <|startofcontext|><|startoftranscript|><|emo:undefined|><|LANG|><|LANG|>
    <|pnc|><|noitn|>|<|itn|> <|noromanized|>|<|romanized|> <|notimestamp|><|nodiarize|>
"""
from __future__ import annotations

from dataclasses import dataclass

from .languages import MODELS, is_supported, languages_for


@dataclass(frozen=True)
class Mode:
    name: str
    itn: bool
    romanized: bool

    @property
    def flags(self) -> tuple[bool, bool]:
        return (self.itn, self.romanized)

    @property
    def nemo_flags(self) -> tuple[str, str]:
        """The exact strings the training manifests carry."""
        return ("true" if self.itn else "false", "true" if self.romanized else "false")


MODES: dict[str, Mode] = {
    "native": Mode("native", False, False),
    "itn": Mode("itn", True, False),
    "romanized": Mode("romanized", False, True),
}
MODE_NAMES: tuple[str, ...] = tuple(MODES)

# core = native only; flex = all three (exclusive).
MODEL_MODES: dict[str, tuple[str, ...]] = {"core": ("native",), "flex": ("native", "itn", "romanized")}

# Documentation/search alias only; never valid as stored data.
DOC_ALIASES: dict[str, str] = {"mixed_itn": "itn", "mixed": "itn", "mixed-script": "itn"}

PROMPT_LENGTH = 10
SLOT_LANG = (3, 4)
SLOT_ITN = 6
SLOT_ROMANIZED = 7

PROMPT_TEMPLATE: tuple[str, ...] = (
    "<|startofcontext|>", "<|startoftranscript|>", "<|emo:undefined|>",
    "<|{lang}|>", "<|{lang}|>", "<|pnc|>", "{itn}", "{romanized}",
    "<|notimestamp|>", "<|nodiarize|>",
)
ITN_TOKENS = {False: "<|noitn|>", True: "<|itn|>"}
ROMANIZED_TOKENS = {False: "<|noromanized|>", True: "<|romanized|>"}


def resolve_doc_alias(name: str) -> str:
    """Map a documentation alias (e.g. ``mixed_itn``) to a mode name. For docs and
    search UIs only: stored data must use the canonical name."""
    return DOC_ALIASES.get(name, name)


def get_mode(name: str) -> Mode:
    try:
        return MODES[name]
    except KeyError:
        raise ValueError(f"invalid output mode {name!r}; expected one of {MODE_NAMES}") from None


def mode_from_flags(itn: bool, romanized: bool) -> Mode:
    if itn and romanized:
        raise ValueError("itn=true and romanized=true is not a valid mode tuple")
    return MODES["itn"] if itn else MODES["romanized"] if romanized else MODES["native"]


def mode_from_nemo_flags(itn: str, romanized: str) -> Mode:
    """Parse the manifest strings ``"true"``/``"false"`` (no coercion of anything else)."""
    vals = {"true": True, "false": False}
    if itn not in vals or romanized not in vals:
        raise ValueError(f"itn/romanized must be the strings 'true'/'false', got {itn!r}/{romanized!r}")
    return mode_from_flags(vals[itn], vals[romanized])


def modes_for(model: str) -> tuple[str, ...]:
    try:
        return MODEL_MODES[model]
    except KeyError:
        raise ValueError(f"unknown model {model!r}; expected one of {MODELS}") from None


def prompt_tokens(lang: str, mode: str, model: str = "flex") -> tuple[str, ...]:
    """The ten prompt token strings for (lang, mode) on ``model``."""
    if not is_supported(lang, model):
        raise ValueError(f"language {lang!r} is not supported by {model}")
    if mode not in modes_for(model):
        raise ValueError(f"mode {mode!r} is not supported by {model}")
    m = MODES[mode]
    return tuple(
        t.format(lang=lang, itn=ITN_TOKENS[m.itn], romanized=ROMANIZED_TOKENS[m.romanized])
        for t in PROMPT_TEMPLATE
    )


def prompt_ids(lang: str, mode: str, model: str, piece_to_id) -> list[int]:
    """Prompt ids using ``piece_to_id`` (a callable over the model's spl tokenizer)."""
    ids = [int(piece_to_id(t)) for t in prompt_tokens(lang, mode, model)]
    if 0 in ids:
        raise ValueError("a prompt token resolved to <unk>")
    return ids


def mode_tuple_table() -> dict[str, list[str]]:
    return {n: list(m.nemo_flags) for n, m in MODES.items()}


def supported_cells(model: str) -> list[tuple[str, str]]:
    """Every (language, mode) cell the model supports."""
    return [(lang, mode) for lang in languages_for(model) for mode in modes_for(model)]
