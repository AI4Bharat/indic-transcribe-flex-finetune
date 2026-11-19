# Troubleshooting

| symptom | cause / fix |
|---|---|
| `UntestedRuntimeError` | NeMo version is not 3.0.0 / 3.1.0. Install the supported version, or `--allow-untested` (not contract-valid) |
| `CapabilityError` naming a flag | a shim patch or probe failed on this NeMo build; `itf doctor` shows which |
| `exactly one data source must be set` | set one of `manifest_filepath` / `tarred` / `shar_path` / `input_cfg` |
| `attestation is stale` / hash mismatch | re-run the data gate, or point `data.gate.manifest_files` at the exact files it covered |
| `native-only ... of Flex would erase the ITN/romanized modes` | add mode replay ([flex modes](flex_modes.md)) or the documented exception |
| `base_model.sha256 is not set` | pin the release hash and revision, or `base_model.allow_unpinned=true` (stamps `model_unverified`) |
| `tokenizer does not match the contract lock` | wrong or modified `.nemo`; never edit the tokenizer files |
| `model_overrides may not change [...]` | architecture/tokenizer changes need tokenizer extension (v1.1) |
| `unsafe member path in .nemo archive` | refused on purpose (traversal/symlink); obtain the release again |
| `resolved config hash changed` on resume | resume needs the identical config; use `run.resume=never` with a new `run.name` |
| `licence closure incomplete` | pass `--license-dir` with the verbatim upstream texts |
| averaging `parameter names differ` | checkpoints from different regimes or architectures; average within one run only |
| `certify` says `insufficient_evidence` | read `reasons`: cell too small (need 500 utt and 60 min), CI straddles the margin, silence rows absent, or a gate not evaluated |
| CUDA out of memory | lower `preset.batch_duration` / `max_duration`, raise `accum_grad_batches`, use `adapter_linear`; a memory profiler is not shipped in v1 |
| WER spikes after a few steps | LR too high for the recipe tier; drop one tier, check warm-up, confirm bf16 loss is finite |
| output in the wrong script or language | check `source_lang == target_lang`, the safety block (`wrong_script`), and Hindi-belt confusion in the per-cell table |
| `scan` finds a path or token | remove it; never allow-list a real secret |
