"""Emit a Lhotse/NeMo ``input_cfg`` from the resolved mix and the pack index.

One entry per shard family (split=train, language, mode, source). ``weight`` is the *utterance-draw*
probability (``weight_per_utterance`` of the mix) so that sampling by utterance realises the intended
audio-time shares (see ``simulate``). Exactly one input type is emitted per file: mixing ``shar_path``
and manifest sources in one config is the silent-override trap, so it is not generated.

NeMo 3.1 compatibility (verified against ``LazyNeMoTarredIterator`` / ``read_nemo_manifest``): the ``nemo_tarred`` entry uses
``manifest_filepath`` + ``tarred_audio_filepaths`` with the YAML-safe ``_OP_0..N_CL_`` brace escapes; NeMo derives the integer
shard id from ``audio_<k>.tar`` / ``manifest_<k>.json`` and, for a single-shard family, groups manifest rows by an INTEGER
``shard_id`` equal to the tar id. The packer therefore writes ``shard_id: <k>`` (int) in the NeMo-tar manifests and keeps the
string id (``shard-000000``) in ``shards.json``/``pack_index.json`` only.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from ..pack import names


def emit_input_cfg(mix: dict, pack_dir, fmt: str = "shar", *, split: str = "train", root_prefix: str | None = None) -> dict:
    if fmt not in ("shar", "nemo_tar"):
        raise ValueError("fmt must be shar or nemo_tar")
    pack_dir = Path(pack_dir)
    idx = json.loads((pack_dir / "pack_index.json").read_text(encoding="utf-8"))
    prefix = root_prefix if root_prefix is not None else "."
    entries = []
    missing = []
    for b in mix["buckets"]:
        key = names.family_key(split, b["language"], b["mode"], b["source"])
        fam = idx["families"].get(key)
        if fam is None or fmt not in fam:
            missing.append(key)
            continue
        d = f"{prefix}/{fam[fmt]['dir']}"
        tags = {"lang": b["language"], "mode": b["mode"], "source": b["source"], "label_kind": b["label_kind"]}
        if fmt == "shar":
            e = {"type": "lhotse_shar", "shar_path": d, "weight": round(b["weight_per_utterance"], 12), "tags": tags}
        else:
            n = fam["nemo_tar"]["n_shards"]
            e = {"type": "nemo_tarred",
                 "manifest_filepath": f"{d}/sharded_manifests/manifest__OP_0..{n - 1}_CL_.json",
                 "tarred_audio_filepaths": f"{d}/audio__OP_0..{n - 1}_CL_.tar",
                 "weight": round(b["weight_per_utterance"], 12), "tags": tags}
        entries.append(e)
    if missing:
        raise ValueError(f"mix buckets without a packed {fmt} family: {missing[:3]}")
    return {"input_cfg": entries, "metadata": {"weight_semantics": "utterance_draw_probability",
                                               "mass_unit": mix["config"]["mass_unit"], "alpha": mix["config"]["alpha"],
                                               "dataset_hash": idx["dataset_hash"]}}


def write_input_cfg(cfg: dict, path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
