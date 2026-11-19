"""Deterministic log-mel sub-fingerprints (Philips-style) for near-duplicate audio retrieval.

No external fingerprinting dependency (D-22): 16 kHz mono int16 PCM -> 33-band log-mel energies ->
one 32-bit sub-fingerprint per frame (sign of the time/band second difference). The bit pattern is
invariant to gain, DC offset and mild re-encoding noise. Pure numpy; bit-for-bit deterministic on a
given numpy build (float64 throughout; comparisons use only sign bits).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

SR = 16000
FP_PARAMS = {"version": "logmel-fp-v1", "sr": SR, "n_fft": 512, "hop": 256, "n_mels": 33,
             "fmin": 300.0, "fmax": 7500.0, "bits": 32}
HOP_SEC = FP_PARAMS["hop"] / SR


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


_FB_CACHE: dict = {}


def _mel_filterbank() -> np.ndarray:
    if "fb" in _FB_CACHE:
        return _FB_CACHE["fb"]
    p = FP_PARAMS
    n_bins = p["n_fft"] // 2 + 1
    pts = _mel_to_hz(np.linspace(_hz_to_mel(p["fmin"]), _hz_to_mel(p["fmax"]), p["n_mels"] + 2))
    freqs = np.linspace(0, SR / 2, n_bins)
    fb = np.zeros((p["n_mels"], n_bins))
    for i in range(p["n_mels"]):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        up = (freqs - lo) / (c - lo)
        dn = (hi - freqs) / (hi - c)
        fb[i] = np.maximum(0.0, np.minimum(up, dn))
    _FB_CACHE["fb"] = fb
    return fb


def fingerprint_pcm(pcm: np.ndarray) -> np.ndarray:
    """int16/float PCM at 16 kHz -> uint32 array, one sub-fingerprint per frame (len 0 if too short)."""
    x = np.asarray(pcm)
    x = x.astype(np.float64) / 32768.0 if x.dtype.kind == "i" else x.astype(np.float64)
    n_fft, hop = FP_PARAMS["n_fft"], FP_PARAMS["hop"]
    if x.shape[0] < n_fft + 2 * hop:
        return np.zeros(0, dtype=np.uint32)
    n_frames = 1 + (x.shape[0] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = x[idx] * np.hanning(n_fft)[None, :]
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    mel = power @ _mel_filterbank().T
    e = np.log(mel + 1e-10)
    d = e[:, :-1] - e[:, 1:]                      # band difference
    dd = d[1:] - d[:-1]                           # time difference of band difference
    bits = (dd > 0).astype(np.uint64)             # (n_frames-1, 32)
    weights = (1 << np.arange(32, dtype=np.uint64))[None, :]
    return (bits * weights).sum(axis=1).astype(np.uint32)


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount32(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint32)
    return (_POP[a & 0xFF].astype(np.int32) + _POP[(a >> 8) & 0xFF] + _POP[(a >> 16) & 0xFF] + _POP[(a >> 24) & 0xFF])


def bit_similarity(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    return 1.0 - float(_popcount32(a[:n] ^ b[:n]).sum()) / (32.0 * n)


@dataclass(frozen=True)
class Match:
    offset: int            # frames: b[i] aligns with a[i + offset]
    overlap_frames: int
    similarity: float
    overlap_sec: float
    overlap_fraction: float  # of the shorter fingerprint


def match_fingerprints(a: np.ndarray, b: np.ndarray, *, max_shift: int | None = None) -> Match | None:
    """Best alignment of ``b`` against ``a`` by sub-fingerprint voting then full bit-similarity.
    Returns None when no common 16-bit half-fingerprints exist."""
    if len(a) == 0 or len(b) == 0:
        return None
    votes: dict[int, int] = defaultdict(int)
    for half_shift in (0, 16):
        ka = ((a >> half_shift) & 0xFFFF).astype(np.int64)
        kb = ((b >> half_shift) & 0xFFFF).astype(np.int64)
        pos_a = defaultdict(list)
        for i, k in enumerate(ka.tolist()):
            pos_a[k].append(i)
        for j, k in enumerate(kb.tolist()):
            for i in pos_a.get(k, ()):
                votes[i - j] += 1
    if not votes:
        return None
    best_off = sorted(votes.items(), key=lambda kv: (-kv[1], abs(kv[0]), kv[0]))[:3]
    best: Match | None = None
    for off, _ in best_off:
        if max_shift is not None and abs(off) > max_shift:
            continue
        lo_a, lo_b = max(off, 0), max(-off, 0)
        n = min(len(a) - lo_a, len(b) - lo_b)
        if n <= 0:
            continue
        sim = bit_similarity(a[lo_a:lo_a + n], b[lo_b:lo_b + n])
        m = Match(off, n, sim, n * HOP_SEC, n / min(len(a), len(b)))
        if best is None or (m.similarity, m.overlap_frames) > (best.similarity, best.overlap_frames):
            best = m
    return best


class FingerprintIndex:
    """Inverted index over 16-bit half sub-fingerprints for candidate retrieval.

    ``candidates(i)`` yields ids sharing at least ``min_hits`` half-fingerprints with ``i`` (vote count is
    cheap but noisy; every candidate is confirmed with :func:`match_fingerprints`)."""

    def __init__(self, min_hits: int = 8, max_posting: int = 2000):
        self.min_hits, self.max_posting = min_hits, max_posting
        self.postings: dict[int, list[str]] = defaultdict(list)
        self.fps: dict[str, np.ndarray] = {}

    def add(self, key: str, fp: np.ndarray) -> None:
        self.fps[key] = fp
        for half in (0, 1):
            ks = ((fp >> (16 * half)) & 0xFFFF).astype(np.int64)
            for k in np.unique(ks).tolist():
                self.postings[(half << 16) | k].append(key)

    def candidate_pairs(self) -> list[tuple[str, str]]:
        counts: dict[tuple[str, str], int] = defaultdict(int)
        for ids in self.postings.values():
            if len(ids) < 2 or len(ids) > self.max_posting:   # skip degenerate (silence) postings
                continue
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    a, b = ids[x], ids[y]
                    counts[(a, b) if a < b else (b, a)] += 1
        return sorted(p for p, c in counts.items() if c >= self.min_hits)
