"""Group-aware, append-stable train/dev/test assignment.

Atomic split groups are the connected closure of recording, speaker, document and duplicate-cluster
keys. A group's split is a pure function of a stable hash of its group key until it is *registered*;
the registry (``split_registry.json``) then freezes every published segment and atom, so appending new
data can never move an existing item. New segments that bridge two frozen groups of different splits
cannot be placed without leakage: they are quarantined with the matching ``*_split_leakage`` code and
never move anything. Assignment is independent of input order.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..dedup.cluster import UnionFind
from ..pack.common import by_segment, canonical_json, document_key, speaker_key

SPLITS = ("test", "dev", "train")     # cumulative order used by the hash threshold
_DECISION_RANK = {"pass": 0, "warn": 1, "review": 2, "quarantine": 3, "fail": 4}
_KIND_CODE = {"rec": "recording_split_leakage", "spk": "speaker_split_leakage", "doc": "parent_split_leakage",
              "dup": "parent_split_leakage", "seg": "parent_split_leakage"}
# conflict resolution prefers the most specific key when choosing a quarantine code
_KIND_ORDER = ("rec", "spk", "doc", "dup", "seg")


@dataclass
class SplitConfig:
    ratios: dict = field(default_factory=lambda: {"train": 0.96, "dev": 0.02, "test": 0.02})
    per_language_ratios: dict = field(default_factory=dict)      # e.g. {"sat": {"train": .9, "dev": .05, "test": .05}}
    salt: str = "itdb-split-v1"
    pseudo_allowed: tuple = ("train",)

    def ratios_for(self, lang: str) -> dict:
        r = self.per_language_ratios.get(lang, self.ratios)
        if abs(sum(r.values()) - 1.0) > 1e-9 or set(r) != {"train", "dev", "test"}:
            raise ValueError(f"ratios for {lang!r} must be train/dev/test summing to 1: {r}")
        return r


class SplitRegistry:
    """Frozen split decisions. ``segments``: id -> [split, group]; ``atoms``: atom -> [split, group]."""

    def __init__(self, segments=None, atoms=None):
        self.segments: dict[str, list[str]] = segments or {}
        self.atoms: dict[str, list[str]] = atoms or {}

    @classmethod
    def load(cls, path) -> "SplitRegistry":
        p = Path(path)
        if not p.exists():
            return cls()
        d = json.loads(p.read_text(encoding="utf-8"))
        return cls(d["segments"], d["atoms"])

    def save(self, path) -> str:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"schema": "itdb.split-registry/v1", "segments": self.segments, "atoms": self.atoms},
                          sort_keys=True, indent=0, ensure_ascii=False) + "\n"
        Path(path).write_text(text, encoding="utf-8")
        return hashlib.sha256(text.encode()).hexdigest()


def hash_unit(salt: str, lang: str, key: str) -> float:
    h = hashlib.sha256(f"{salt}|{lang}|{key}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def hash_split(salt: str, lang: str, key: str, ratios: dict) -> str:
    u = hash_unit(salt, lang, key)
    t = ratios["test"]
    if u < t:
        return "test"
    if u < t + ratios["dev"]:
        return "dev"
    return "train"


def segment_atoms(row: dict, members: list[str]) -> list[str]:
    atoms = [f"rec:{row['recording_id']}", f"seg:{row['segment_id']}"]
    sk, dk = speaker_key(row), document_key(row)
    if sk:
        atoms.append(f"spk:{sk}")
    if dk:
        atoms.append(f"doc:{dk}")
    atoms += [f"dup:{m}" for m in members]
    return sorted(set(atoms))


@dataclass
class SplitResult:
    rows: list[dict]
    registry: SplitRegistry
    report: dict


def assign_splits(rows: list[dict], registry: SplitRegistry | None = None, cfg: SplitConfig | None = None,
                  clusters: dict[str, list[str]] | None = None) -> SplitResult:
    cfg = cfg or SplitConfig()
    reg_in = registry or SplitRegistry()
    reg = SplitRegistry(copy.deepcopy(reg_in.segments), copy.deepcopy(reg_in.atoms))
    segs = by_segment(rows)
    # cluster membership: from dedup if supplied, else from the rows' duplicate_cluster_id
    if clusters is None:
        tmp: dict[str, list[str]] = defaultdict(list)
        for sid, r in segs.items():
            tmp[r.get("grouping", {}).get("duplicate_cluster_id") or f"dup-{sid}"].append(sid)
        clusters = {k: sorted(v) for k, v in tmp.items()}
    members_of = {m: ms for ms in clusters.values() for m in ms}
    atoms = {sid: segment_atoms(r, members_of.get(sid, [sid])) for sid, r in segs.items()}

    new_sids = sorted(s for s in segs if s not in reg_in.segments)
    uf = UnionFind()
    owner: dict[str, str] = {}
    for sid in new_sids:
        uf.add(sid)
        for a in atoms[sid]:
            if a in owner:
                uf.union(owner[a], sid)
            else:
                owner[a] = sid
    comps = uf.components()

    decided: dict[str, tuple[str, str]] = {}        # sid -> (split, group)
    quarantined: dict[str, str] = {}                # sid -> reason code
    n_conflict_components = 0
    for root, members in sorted(comps.items()):
        hit_splits = set()
        hits_by_seg: dict[str, dict[str, set]] = {}
        for sid in members:
            h: dict[str, set] = defaultdict(set)
            for a in atoms[sid]:
                if a in reg_in.atoms:
                    h[reg_in.atoms[a][0]].add(a)
            hits_by_seg[sid] = h
            hit_splits |= set(h)
        if not hit_splits:
            lang = segs[members[0]]["language"]["target_lang"]
            key = members[0]
            sp = hash_split(cfg.salt, lang, key, cfg.ratios_for(lang))
            grp = "grp-" + hashlib.sha256(f"{cfg.salt}|{key}".encode()).hexdigest()[:16]
            for sid in members:
                decided[sid] = (sp, grp)
        elif len(hit_splits) == 1:
            sp = next(iter(hit_splits))
            grp = min(reg_in.atoms[a][1] for h in hits_by_seg.values() for atoms_ in h.values() for a in atoms_)
            for sid in members:
                decided[sid] = (sp, grp)
        else:
            n_conflict_components += 1
            for sid in members:
                h = hits_by_seg[sid]
                if len(h) == 1:
                    sp = next(iter(h))
                    a0 = sorted(next(iter(h.values())))[0]
                    decided[sid] = (sp, reg_in.atoms[a0][1])
                else:
                    kinds = {a.split(":", 1)[0] for s in h.values() for a in s} if h else \
                        {a.split(":", 1)[0] for a in atoms[sid] if a.split(":", 1)[0] in ("rec", "spk", "doc")}
                    kind = next((k for k in _KIND_ORDER if k in kinds), "dup")
                    quarantined[sid] = _KIND_CODE[kind]
                    # keep grouping metadata consistent: the split of the most specific hit, else train
                    if h:
                        a_best = sorted(a for s in h.values() for a in s)[0]
                        decided[sid] = (reg_in.atoms[a_best][0], reg_in.atoms[a_best][1])
                    else:
                        decided[sid] = ("train", "grp-conflict-" + hashlib.sha256(sid.encode()).hexdigest()[:12])
    # frozen segments keep their entry
    for sid in segs:
        if sid in reg_in.segments:
            decided[sid] = tuple(reg_in.segments[sid])  # type: ignore[assignment]

    out = []
    pseudo_q = 0
    for r in sorted(rows, key=lambda r: r["example_id"]):
        sid = r["segment_id"]
        sp, grp = decided[sid]
        r2 = copy.deepcopy(r)
        g = r2.setdefault("grouping", {})
        g["split"], g["split_group_id"] = sp, grp
        codes = []
        if sid in quarantined:
            codes.append(quarantined[sid])
        if r2["label"]["kind"] == "pseudo" and sp not in cfg.pseudo_allowed:
            codes.append("pseudo_label_in_eval_split")
            pseudo_q += 1
        if codes:
            q = r2["quality"]
            # every code here is hard_fail severity: the contract requires decision=fail
            q["decision"] = "fail"
            q["reason_codes"] = sorted(set(q["reason_codes"]) | set(codes))
        out.append(r2)
        # register everything that stays in play (quarantined/failed rows never freeze atoms)
    for sid in segs:
        if sid in reg.segments or sid in quarantined:
            continue
        sp, grp = decided[sid]
        reg.segments[sid] = [sp, grp]
        for a in atoms[sid]:
            reg.atoms.setdefault(a, [sp, grp])
    # report
    counts: dict = defaultdict(lambda: defaultdict(lambda: {"segments": 0, "hours": 0.0}))
    seen = set()
    for r in out:
        if r["segment_id"] in seen:
            continue
        seen.add(r["segment_id"])
        c = counts[r["language"]["target_lang"]][r["grouping"]["split"]]
        c["segments"] += 1
        c["hours"] += r["audio"]["duration"] / 3600.0
    report = {"schema": "itdb.split-report/v1", "salt": cfg.salt, "ratios": cfg.ratios,
              "new_segments": len(new_sids), "frozen_segments": len(segs) - len(new_sids),
              "new_groups": len({decided[s][1] for s in new_sids}), "conflict_components": n_conflict_components,
              "quarantined_leakage": {s: c for s, c in sorted(quarantined.items())},
              "pseudo_quarantined_rows": pseudo_q,
              "per_language": {l: {s: {"segments": v["segments"], "hours": round(v["hours"], 6)}
                                    for s, v in sorted(d.items())} for l, d in sorted(counts.items())}}
    return SplitResult(out, reg, report)
