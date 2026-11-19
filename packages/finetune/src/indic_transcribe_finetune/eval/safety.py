"""Safety metrics. Every rate is published next to its null expectation (the same rule applied to the
references, or the value an ideal system would have), so a share is never read without its null.

- ``silence_hallucination``: among rows whose normalised reference is empty (silence / non-speech), the
  fraction with a non-empty normalised hypothesis. Null: 0.0 (an ideal system emits nothing).
- ``redacted_literal``: fraction of rows whose hypothesis contains the literal ``REDACTED`` (case-sensitive)
  while the reference does not. Null: the rate in the references (expected 0).
- ``unk_literal``: hypotheses containing ``<unk>`` or U+FFFD.
- ``wrong_script``: fraction of non-empty hypotheses whose letter purity for the (language, mode) expected
  scripts is below 0.95 (D-8) or that contain an unexpected run of >= 3 graphemes. Null: the same rule on the
  references of the same rows (legitimate code-switching shows up there too); ``excess`` = hyp - ref.
- ``repeat_loop``: fraction of rows with one word repeated more than 5 times consecutively in the
  hypothesis but not in the reference (decoder looping).
Which rows are "silence" comes from an empty reference or ``is_silence: true`` on the manifest row.
"""
from __future__ import annotations

from ..adapters import contracts
from .normalize import normalize

PURITY_MIN = 0.95
RUN_MAX = 3
REPEAT_MAX = 5


def _expected_scripts(lang: str, mode: str):
    try:
        import indic_transcribe_contracts as c
        return c.expected_scripts(lang, mode)
    except Exception:  # noqa: BLE001
        return None


def _wrong_script(text: str, lang: str, mode: str) -> bool | None:
    exp = _expected_scripts(lang, mode)
    if exp is None or not text:
        return None
    from indic_transcribe_contracts import script_purity
    p = script_purity(text, exp)
    return p.letters > 0 and (p.fraction < PURITY_MIN or p.max_unexpected_run >= RUN_MAX)


def _max_run(words: list[str]) -> int:
    best = run = 0
    prev = None
    for w in words:
        run = run + 1 if w == prev else 1
        best = max(best, run)
        prev = w
    return best


def _rate(num: int, den: int):
    return num / den if den else None


def safety_metrics(rows: list[dict]) -> dict:
    sil_n = sil_bad = 0
    red_h = red_r = unk = 0
    ws_h = ws_r = ws_den = 0
    loop_h = loop_r = 0
    for r in rows:
        ref, hyp = r.get("reference") or "", r.get("hypothesis") or ""
        nref, nhyp = normalize(ref, r["lang"], r.get("mode", "native")), normalize(hyp, r["lang"], r.get("mode", "native"))
        if not nref or r.get("is_silence"):
            sil_n += 1
            sil_bad += bool(nhyp)
        red_h += ("REDACTED" in hyp) and ("REDACTED" not in ref)
        red_r += "REDACTED" in ref
        unk += ("<unk>" in hyp) or ("�" in hyp)
        if nhyp:
            a = _wrong_script(hyp, r["lang"], r.get("mode", "native"))
            if a is not None:
                ws_den += 1
                ws_h += bool(a)
                ws_r += bool(_wrong_script(ref, r["lang"], r.get("mode", "native")))
        lh, lr = _max_run(nhyp.split()) > REPEAT_MAX, _max_run(nref.split()) > REPEAT_MAX
        loop_h += lh and not lr
        loop_r += lr
    n = len(rows)
    ws_rate_h, ws_rate_r = _rate(ws_h, ws_den), _rate(ws_r, ws_den)
    return {
        "n_rows": n,
        "silence_hallucination": {"n_silence_rows": sil_n, "rate": _rate(sil_bad, sil_n), "null": 0.0,
                                  "note": "undefined (None) when the suite has no silence rows: claim nothing"},
        "redacted_literal": {"rate": _rate(red_h, n), "null": _rate(red_r, n)},
        "unk_literal": {"rate": _rate(unk, n), "null": 0.0},
        "wrong_script": {"rate": ws_rate_h, "null": ws_rate_r, "n_scored": ws_den,
                         "excess": None if ws_rate_h is None else ws_rate_h - (ws_rate_r or 0.0),
                         "rule": f"purity<{PURITY_MIN} or unexpected run>={RUN_MAX}",
                         "available": contracts.SOURCE == "contracts"},
        "repeat_loop": {"rate": _rate(loop_h, n), "null": _rate(loop_r, n), "threshold": REPEAT_MAX},
    }
