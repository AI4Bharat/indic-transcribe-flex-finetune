"""Run INSIDE a NeMo environment (``python nemo_check.py <pack_dir> <result.json>``): read every packed NeMo-tar family with
NeMo's own Lhotse tarred reader (``read_cutset_from_config``, the code path training uses), and compare ids, text, language,
duration, sample count and PCM hash with the oracle (examples.jsonl). Also parses the emitted ``input_cfg.nemo_tar.yaml``
entries through the same reader. Stdlib + numpy + NeMo only (no itdb import, so it runs in an unmodified NeMo env)."""
import hashlib
import io
import itertools
import json
import os
import sys
from pathlib import Path


def main(pack_dir: str, out: str, input_cfg: str | None = None) -> int:
    from omegaconf import OmegaConf
    from nemo.collections.common.data.lhotse.cutset import read_cutset_from_config
    import numpy as np
    import soundfile as sf
    pack = Path(pack_dir).resolve()
    idx = json.loads((pack / "pack_index.json").read_text(encoding="utf-8"))
    oracle = {}
    for line in (pack / "examples.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        oracle[o["example_id"]] = o
    errors, seen, n_fam = [], set(), 0

    def check_cfg(entry, fam_key, n_members):
        nonlocal n_fam
        n_fam += 1
        cs, tarred = read_cutset_from_config(OmegaConf.create({"input_cfg": [entry], "shuffle": False}))
        if not tarred:
            errors.append(f"{fam_key}: NeMo did not treat the entry as tarred (config key not recognised)")
            return
        # NeMo's tarred reader is an INFINITE epoch iterator: take exactly one epoch (n_members cuts)
        ids = []
        for cut in itertools.islice(cs, n_members):
            ex = (cut.custom or {}).get("id")
            o = oracle.get(ex)
            if o is None:
                errors.append(f"{fam_key}: unexpected example {ex!r}")
                continue
            seen.add(ex)
            ids.append(ex)
            sup = cut.supervisions[0]
            if sup.text != o["text"]:
                errors.append(f"{ex}: text differs")
            if (sup.language or cut.custom.get("lang")) != o["lang"]:
                errors.append(f"{ex}: lang differs")
            # the reader hands us the tar member's bytes in memory: decode them directly (Lhotse's generic backend probing is very slow)
            src = cut.recording.sources[0]
            raw = src.source if src.type == "memory" else None
            if raw is None:
                errors.append(f"{ex}: NeMo reader did not return an in-memory member")
                continue
            pcm, sr = sf.read(io.BytesIO(raw), dtype="int16")
            if sr != 16000 or pcm.ndim != 1 or cut.start != 0:
                errors.append(f"{ex}: not 16 kHz mono / unexpected offset")
            if len(pcm) != o["num_samples"] or abs(cut.duration - o["num_samples"] / 16000) > 1e-3:
                errors.append(f"{ex}: duration/samples differ")
            if hashlib.sha256(np.ascontiguousarray(pcm).tobytes()).hexdigest() != o["pcm_sha256"]:
                errors.append(f"{ex}: PCM differs")
        if len(set(ids)) != n_members:
            errors.append(f"{fam_key}: one NeMo epoch yielded {len(set(ids))} distinct examples, expected {n_members}")

    for key, fam in sorted(idx["families"].items()):
        if "nemo_tar" not in fam:
            continue
        d = pack / fam["nemo_tar"]["dir"]
        n = fam["nemo_tar"]["n_shards"]
        check_cfg({"type": "nemo_tarred", "manifest_filepath": f"{d}/sharded_manifests/manifest__OP_0..{n - 1}_CL_.json",
                   "tarred_audio_filepaths": f"{d}/audio__OP_0..{n - 1}_CL_.tar"}, key, fam["nemo_tar"]["n_members"])
    if input_cfg:    # the emitted config must itself construct the same reader (paths are relative to its directory)
        import yaml
        cfgp = Path(input_cfg).resolve()
        os.chdir(cfgp.parent)
        for e in yaml.safe_load(cfgp.read_text())["input_cfg"]:
            e = {k: v for k, v in e.items() if k not in ("tags", "weight")}
            cs, tarred = read_cutset_from_config(OmegaConf.create({"input_cfg": [e], "shuffle": False}))
            if not tarred:
                errors.append(f"input_cfg entry not tarred: {e.get('manifest_filepath')}")
                continue
            first = next(iter(cs), None)
            if first is None or (first.custom or {}).get("id") not in oracle:
                errors.append(f"input_cfg entry yields no known example: {e.get('manifest_filepath')}")
    missing = len(set(oracle) - seen)
    if missing:
        errors.append(f"{missing} oracle examples were not produced by the NeMo reader")
    import nemo
    Path(out).write_text(json.dumps({"ok": not errors, "nemo_version": getattr(nemo, "__version__", "?"), "families": n_fam,
                                      "examples_read": len(seen), "errors": errors[:100], "n_errors": len(errors)}))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None))
