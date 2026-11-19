# Data back half (WP3): dedup, splits, mixing, packing, report, attestation

Input: the front half's `<run_dir>/final/` (see `interfaces.md`). One command does everything:

```bash
itdb backhalf <run_dir> <out_dir> --model flex --registry splits.json [--tokenizer-dir DIR] [--lhotse-readback]
itdb readback <out_dir>/packed
itdb verify-attestation <out_dir>/gate_attestation.json <out_dir>/packed
itdb doctor --repo .
```

Exit codes of `backhalf`: 0 PASS, 1 FAIL, 2 UNVERIFIED, 3 refused (front half not OK) (insufficient evidence, for example no tokenizer directory).
Keep `--registry` between runs: it freezes every published segment and group so appending data never moves an
existing item between splits.

## Stages (each is a plain function; Parquet/rows in, rows out)

| Stage | Module | Notes |
|---|---|---|
| dedup | `dedup.run_dedup` | exact PCM / span / interval edges; deterministic log-mel fingerprint (33 bands x 32-bit sub-fingerprints, vote-then-verify) for near duplicates; thresholds from D-22; connected components -> `grouping.duplicate_cluster_id`; non-representative near-duplicates get `review` + `near_duplicate_review` and are never deleted; text duplicates are reported, never merged |
| split | `split.assign_splits`, `check_leakage` | atomic groups = closure of recording, speaker, document and duplicate cluster; hash assignment until frozen by the registry; bridging segments are quarantined (`*_split_leakage`), never moved |
| mix | `mix.build_mix`, `simulate`, `emit_input_cfg` | hours mass, temperature on language (alpha 0.5), source cap, flex mode fractions; Lhotse weights are utterance-draw probabilities (audio share / mean duration); `simulate` checks the realised audio shares |
| pack | `pack.pack_dataset`, `readback` | flat JSONL, NeMo tar, Lhotse SHAR; members named `audio/<h2>/<segment_id>.flac` (SHAR: `<example_id>`); shards close at 1 GiB or 5,000 examples |
| report | `report.build_report` | one static HTML file, no scripts or external resources; flagged rows link into the canonical FLAC with `#t=start,end` |
| attest | `attest.build_attestation`, `verify_attestation` | PASS / FAIL / UNVERIFIED with per-invariant evidence in `attestation_evidence.json`; the health score is displayed, never used |

## Output layout

```
<out>/canonical.parquet quarantine.parquet dedup.json split_report.json split_registry.json leakage.json
      eval_adequacy.json mix.json mix_simulation.json readback.json input_cfg.{shar,nemo_tar}.yaml
      gate_attestation.json attestation_evidence.json report/index.html
      packed/pack_index.json examples.jsonl
             flat/<split>.jsonl  flat/audio/<h2>/<segment_id>.flac
             nemo_tar/<split>/<lang>/<mode>/<source-slug>/audio_<k>.tar sharded_manifests/manifest_<k>.json manifest.jsonl shards.json
             shar/<same family dirs>/cuts.<k>.jsonl.gz recording.<k>.tar
```

`examples.jsonl` is derived from the canonical rows and is the read-back oracle: every format must reproduce its ids,
text, sample counts and PCM hashes, and the three formats must agree with each other.

## Verification that needs the cluster

* `pack.readback_nemo`: real NeMo 3.x dataloader batches and the Canary frontend over the packed families.
* NeMo 3.1's tarred reader groups manifest rows by an INTEGER `shard_id` (and derives the shard id from `audio_<k>.tar` /
  `manifest_<k>.json`): NeMo-tar manifests carry `shard_id: <k>` (int); the string id (`shard-000000`) and `nemo_shard_id` live in
  our own `shards.json`. The `input_cfg` leaf key is `tarred_audio_filepaths` (PLURAL): verified against NeMo 3.1.0 source
  (`cutset.py::read_nemo_manifest` reads `tarred_audio_filepaths`; the singular form in its docstring is silently treated as
  non-tarred and fails to load audio).
* **NeMo read-back is required for a NeMo-tar PASS**: used automatically when NeMo is importable in the running interpreter; otherwise set `ITDB_NEMO_PYTHON` (or `--nemo-python`) to a NeMo 3.x interpreter.
  Without it the attestation is UNVERIFIED (`shard_counts_match`), never PASS.
* `itdb backhalf` and the BackHalf stage share `load_verified_final`: FINAL.json status must be OK, every listed hash must match,
  the model is taken from FINAL.json (a contradicting `--model` is refused, exit 3).
* The attestation binds `pack_index.json` and a hash closure of every packed file; `verify-attestation` re-hashes all of them.
  Front-half budget exceedances (FINAL.json) are copied in as `front:<stratum>:<bucket>` entries and fail the gate.
* `--export-profile public` fails closed unless every source has `redistribution_allowed: true` and a registered licence.
* The split registry is committed only on a PASS attestation (`split_registry.candidate.json` otherwise).
* The tokenizer zero-unk gate needs the released tokenizer files (`--tokenizer-dir`); without them the attestation is UNVERIFIED.
