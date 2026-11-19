"""Manifest reading and the (lazy-NeMo) transcriber.

``Transcriber`` is a protocol so the evaluation pipeline is testable on CPU with fakes. The NeMo
implementation imports NeMo only when constructed. NEEDS NeMo/GPU verification (tests/nemo, tests/gpu).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Protocol

from ..adapters import contracts
from ..errors import ConfigError


class Transcriber(Protocol):
    def __call__(self, entries: list[dict]) -> list[str]: ...


def row_mode(row: dict, default: str = "native") -> str:
    if row.get("mode"):
        return str(row["mode"])
    if "itn" in row or "romanized" in row:
        def b(v):
            return str(v).lower() == "true"
        try:
            return contracts.mode_name_from_flags(b(row.get("itn", False)), b(row.get("romanized", False)))
        except ValueError as e:
            raise ConfigError(f"row {row.get('id')}: {e}") from e
    return default


def read_manifest(path: str | Path, limit: int | None = None) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as e:
                raise ConfigError(f"{path}:{ln}: invalid JSON ({e})") from e
            lang = r.get("target_lang") or r.get("lang") or r.get("source_lang")
            if not lang or "audio_filepath" not in r:
                raise ConfigError(f"{path}:{ln}: needs audio_filepath and a language (target_lang|lang)")
            refs = r.get("references") or []
            dur = float(r.get("duration") or 0.0)
            if dur <= 0:   # a plain id/audio/text/lang manifest has no duration column: read it from the audio header
                try:
                    import soundfile as sf
                    dur = float(sf.info(r["audio_filepath"]).duration)
                except Exception:
                    dur = 0.0
            rows.append({"id": r.get("id", f"row{ln}"), "audio_filepath": r["audio_filepath"],
                         "duration": dur, "lang": lang, "mode": row_mode(r),
                         "reference": r.get("text", ""), "references": list(refs),
                         "is_silence": bool(r.get("is_silence", False)), "pnc": r.get("pnc", "yes")})
            if limit and len(rows) >= limit:
                break
    return rows


def prompt_entry(r: dict) -> dict:
    """Prompt fields for one row; ``source_lang == target_lang`` always (no translation at inference)."""
    itn, rom = contracts.mode_prompt_tuple(r["mode"])
    return {"audio_filepath": r["audio_filepath"], "duration": r["duration"], "taskname": "asr",
            "source_lang": r["lang"], "target_lang": r["lang"], "pnc": r.get("pnc", "yes"),
            "itn": "true" if itn else "false", "romanized": "true" if rom else "false", "text": ""}


class NemoTranscriber:
    """Greedy decode of a ``.nemo`` (or a Lightning .ckpt restored into the base architecture)."""

    def __init__(self, model_path: str, batch_size: int = 16, device: str = "cuda", allow_untested: bool = False,
                 workdir: str | Path = "."):
        from ..compat import plugin
        plugin.apply(allow_untested=allow_untested)
        from nemo.collections.asr.models import EncDecMultiTaskModel
        self.model = EncDecMultiTaskModel.restore_from(model_path, map_location=device)
        self.model.eval()
        self.batch_size = batch_size
        self.workdir = Path(workdir)

    def __call__(self, entries: list[dict]) -> list[str]:
        import tempfile
        self.workdir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", dir=self.workdir, delete=False,
                                         encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
            mf = f.name
        try:
            out = self.model.transcribe(audio=mf, batch_size=self.batch_size, return_hypotheses=False,
                                        verbose=False)
        finally:
            Path(mf).unlink(missing_ok=True)
        if isinstance(out, tuple):  # older NeMo returns (best, all)
            out = out[0]
        return [getattr(h, "text", h) for h in out]


def run_transcription(rows: list[dict], transcriber: Callable[[list[dict]], list[str]],
                      clock: Callable[[], float] = time.perf_counter) -> tuple[list[dict], float]:
    t0 = clock()
    hyps = transcriber([prompt_entry(r) for r in rows])
    wall = clock() - t0
    if len(hyps) != len(rows):
        raise ConfigError(f"transcriber returned {len(hyps)} hypotheses for {len(rows)} rows")
    out = []
    for r, h in zip(rows, hyps):
        out.append({**r, "hypothesis": h or ""})
    return out, wall
