# Configuration

Configs are YAML composed in this order (later wins): `config.yaml` < `base_model/*` < `regime/*` <
`preset/*` < `recipe/*` < `cluster/*` < your `--config` files < `--set key=value`. Unknown top-level keys are
rejected. `itf resolve` prints the redacted resolved config and its `resolved_config_sha256`.

```bash
itf resolve --regime adapter_linear --preset quickstart_24gb --recipe mid --set run.name=x \
             --set data.manifest_filepath=train.jsonl
itf validate ...same arguments...                      # every preflight rule, no GPU
```

## What you may change

Ordinary overrides can only touch `train_ds, validation_ds, test_ds, optim, spec_augment, decoding` of the
model config (`model_overrides`). `encoder`, `transf_decoder`, `head`, `prompt_format`, the tokenizer and the
vocabulary size come from the `.nemo` itself and cannot be overridden; tokenizer extension is v1.1
(`itf extend-tokenizer` prints a notice). `_target_` is resolved through a static in-package registry only;
unknown or dotted-import targets hard-fail. LoRA is not shipped (`lora.enabled=true` is an error).

## Important keys

| key | meaning |
|---|---|
| `run.name`, `run.output_dir`, `run.seed`, `run.resume` | run directory `<output_dir>/<name>`; resume `auto`/`never`/path; a changed config hash or world size is refused |
| `base_model.sha256`, `base_model.revision` | pin the release; required unless `base_model.allow_unpinned=true` (run stamped `model_unverified`) |
| `data.*` | one source, `languages`, `mode_share`, `validation_manifest`, `gate.*` |
| `flex.*` | mode-replay minimums and `preservation_exception` ([flex modes](flex_modes.md)) |
| `optim.*`, `train.*`, `spec_augment.*` | starting recipe ([hyperparameters](hyperparameters.md)) |
| `train.monitor` | `val_wer_avg` (default) or `val_macro_wer` (macro over `<lang>-<mode>` validation loaders) |
| `cluster.*` | `local`, `torchrun`, `slurm` launchers |

## Run directory

`run_manifest.json` (contract record, includes `resolved_config_sha256`), `run_state.json`,
`resolved_config.yaml` (redacted: keys that look like tokens/secrets are masked), `inputs.lock.json`,
`parameter_report.json`, `model_config.derived.yaml`, `checkpoints/`.
