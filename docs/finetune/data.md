# Data

Training data comes from the data builder (`itdb`, [docs/data](../data/)); the fine-tuning toolkit consumes it, it does not rebuild it.

## Exactly one source

Set exactly one of `data.manifest_filepath`, `data.tarred` (`tarred_audio_filepaths` + `manifest_filepath`),
`data.shar_path`, `data.input_cfg`. Zero or several is a `ConfigError` before any GPU is touched.

Manifest rows are NeMo AED rows: `audio_filepath`, `duration`, `text`, `source_lang`, `target_lang`, `taskname: asr`,
`pnc`, `itn`, `romanized` (`"true"`/`"false"` strings). `source_lang == target_lang` always.

## The data gate

`data.gate.attestation_path` must point at the PASS attestation emitted by the data builder (`itdb`). Training
refuses unless it is: schema-valid, `status == PASS`, fresh (`data.gate.max_age_hours`, default 168),
for the same model family, bound to the model's tokenizer hash and prompt-schema hash, and its split manifest
hashes equal the SHA-256 of the files in `data.gate.manifest_files` (recomputed locally).

```bash
itf data-gate gate_attestation.json --max-age-hours 168     # exit 0 only when verified
```

`data.gate.override_unverified=true` lets a run proceed but stamps `attestation_status: UNVERIFIED` in the run
manifest and the flag `data_gate_unverified`; such a run can never reach a `pass` publish state.

## Validation and test splits

Use DEV data for validation. **Never** point `data.validation_manifest` at a TEST split: selection must not
see the ruler. `itf eval` records a `--ruler-status` string in the report so this is auditable.

## What is not here

No data is shipped and none is generated: no pseudo-labels, no automatic ITN or romanization of targets (you
supply human or imported-verified targets), no public stability pack. Certification needs a pack you are
licensed to use ([forgetting](forgetting.md)).
