# Averaging and export

## Averaging

```bash
echo '{"m--step=1000.ckpt": 0.21, "m--step=1400.ckpt": 0.20, ...}' > scores.json     # selection scores, lower is better
itf average --run-dir runs/my-run --scores scores.json --model model.nemo --out avg.pt --k 5
```

Top-k (default 5) finite-score checkpoints at least 200 steps apart, averaged in FP32. It refuses
checkpoints whose parameter names, shapes, dtype families, tokenizer hash or prompt-schema hash differ, drops
`num_batches_tracked`, and loads with `torch.load(weights_only=True)`. The sources and their hashes are
written to `<out>.average.json`. No SLERP and no EMA in v1.

## Export formats

`itf export --format nemo|safetensors|adapter --model <base .nemo> --weights <.ckpt or averaged>|flex --run-dir RUN --out OUT`

`--run-dir` is required (it pins revision, adapter spec, flags and publish state). A bare checkpoint needs
`--weights W --no-provenance`, which stamps the export UNVERIFIED. `--license-dir` defaults to the licence texts
packaged with `itf` (`licenses/`).

**Verification level:** only `.nemo` exports are decode-verified in v1. For `safetensors` and `adapter`
exports parity is tensor/hash level only (no decode check).

- **`nemo`** (canonical): the base archive with only `model_weights.ckpt` replaced, written deterministically.
  Config, tokenizers and prompt metadata are byte-identical to the base, so contract hashes cannot drift.
- **`safetensors`** (not Transformers-native; `config.json` has `model_type: indic_transcribe_canary_aed`,
  `transformers_native: false`, no `trust_remote_code`): sharded weights (<= 5 GB) + index, `nemo_config.yaml`,
  both tokenizer files, `generation_config.json`, `training_args.yaml`, `metrics.json`, model card, `hashes.json`.
- **`adapter`**: `adapter_model.safetensors` (names containing `adapter`), `adapter_config.json`,
  `base_model.json` (immutable base revision + SHA-256 + tokenizer/prompt hashes). `tokenizer_delta/` and
  `new_embedding_rows.safetensors` are reserved for v1.1.

Every export also carries `NOTICE`, `LICENSES/` and `MODEL_PROVENANCE.json`. The two licence texts
(`INDIC_OPEN_MODEL_LICENSE.txt`, `NVIDIA_CC_BY_4.0.txt`) ship in this package (`licenses/`), their sha256 are
registered as approved in `export/provenance.py`, and they are copied verbatim; this toolkit does not generate,
merge or edit them. The Indic Open Model License is the released core licence file; the CC-BY-4.0 file is the
official Creative Commons legal code. Any other bytes in `--license-dir` leave the export UNVERIFIED (or abort
without `--allow-missing-licenses`). Counsel approval is required before publication; nothing here is legal advice.

## Round-trip parity

`itf parity --source base.nemo --exported OUT/model.nemo --kind nemo [--fixtures fx.jsonl]`

The exported artefact is fingerprinted in a **fresh interpreter** (`python -I`): config, tokenizer and
prompt-schema hashes, parameter inventory with per-tensor SHA-256 (a missing, altered or reordered parameter
or tokenizer fails), and the contract tokenizer lock. With `--fixtures` (>= 20 rows over >= 3 languages;
for Flex across modes) it also decodes source and reloaded model in clean processes and requires identical
token ids and transcripts and logits within tolerance (fp32 atol 1e-5 / rtol 1e-4; bf16 2e-2 / 2e-2).
Without fixtures the result is at best `insufficient_evidence`.

## Verification status

`.nemo` exports are decode-verified on NeMo 3.1.0 / H100 (Core and Flex, 8/8 fixtures, Flex in 3 modes).
The safetensors package has no loader class in this repository: its parity, and that of adapter packages, is
checked at the tensor and hash level only.
