# Changelog

## Fix release 4 (unreleased)

### Changed

* **Full fine-tuning (`full_ft`) defaults are now the training recipe that produced the released model; not a tuned optimum.** Peak learning
  rate 1e-5 in every tier (was 1e-6 `low`, 5e-5 `mid`, 1e-5 `high`), weight decay 1e-3 (was 0.01), gradient clipping off (`optim.grad_clip: 0`;
  was 1.0), cosine to a `min_lr` of 1e-6 with warmup over 50 % of `max_steps` (was 3 to 10 %, minimum 10 % of the peak). AdamW betas (0.9, 0.98),
  bf16 and nothing frozen are unchanged, and BatchNorm statistics stay frozen by default. These apply to `full_ft` only: the other modes keep
  their learning rates (inferred starting values, not measured), weight decay 0.01 and clip 1.0. Recipes stay `calibrated: false`; the effect of
  the new recipe on held-out WER was not measured. `optim.sched.min_lr` (absolute) is new; `optim.grad_clip: 0` now hands Lightning `None`.
  A run resumed from an earlier release keeps its saved config.

### Added

* `itf export --average-top-k [K]` (opt-in): export the plain mean of the K (default 5) checkpoints of the run with the lowest monitored `val_wer`,
  the release practice. The default export (last checkpoint) and the parity checks are unchanged.


## Fix release 3 (unreleased)

### Upgrading

* The default validation cadence changed (see below): a run resumed from fix release 2 keeps its saved config, so it keeps its
  old cadence; only runs started after the upgrade use the new one.
* **The contracts package is now 1.0.4, and `itf train` refuses a data-gate attestation written by an earlier builder.** An attestation
  records the exact contracts version (`contracts_dependency`); one issued with 1.0.3 fails with
  `schema: contracts_dependency: 'indic-transcribe-contracts==1.0.4' was expected`. Re-issue it by re-running the data builder's back
  half (`itdb backhalf`, or `itdb run` on the same recipe) with this version; the packed data is not changed by the version, only the attestation is.
  (Observed with a fix release 2 attestation of a 38 h Kannada set; the same check covers every attestation.) The bump is because
  the contracts package gained the contract of a third model family that this repository does not use; `constraints.txt`,
  `pyproject.toml` and the docs name 1.0.4.
### Changed

* **Default validation cadence counted in optimizer steps.** Lightning counts an integer `train.val_check_interval` in training batches,
  one optimizer step being `preset.accum_grad_batches` batches; the default (recipe value, at most `max_steps // 10`) was handed over
  as batches, so a preset with 4 batches per step validated 4 times more often than intended (every 25 steps in a 1,000-step run).
  The recipe values are now `low` 100, `mid` 250, `high` 500 optimizer steps and are multiplied by `accum_grad_batches`.
  An explicit `--set train.val_check_interval=N` is unchanged (batches; a float is a fraction of an epoch). In one test series the
  1,000-step adapter runs took about 8.7 h against about 2 h for the other runs; the cadence is the likely cause, not isolated by a
  controlled run.
* The data gate reports an attestation without `pack_index_sha256` (an older builder) once, not once per source, and the data guide
  says what to do about it.

### CI

* The `tokenizer-tests` job fetches the Core and Flex tokenizer files only (`scripts/fetch_tokenizers.py`) and runs the three suites with
  `INDIC_TRANSCRIBE_REQUIRE_TOKENIZERS=1`: a tokenizer skip is a failure there. The `test` job lists its skips. See "What a green CI does and does not prove" in the README.
* A test covers `itf scan` on a linked worktree or submodule, whose `.git` is a pointer file holding an absolute path (already ignored).

### Docs

* The hyperparameters page no longer shows epoch counts and an audio-per-update column that no recipe file contains; it shows the
  recipe's `max_steps` and the validation cadence. The troubleshooting advice "drop one tier" (which raises the learning rate of
  `adapter_linear`) now says to lower `optim.lr`; a note on a multi-GPU hang when every clip of one rank's batch fails to load was added.
* Fixed two paths in the data interfaces guide and wording in the evaluation guide.

## Fix release 2

### Upgrading

* **A run started with fix release 1 cannot be resumed after upgrading.** Its saved config has no `train.batchnorm_stats` key:
  `itf train` refuses it ("exists with a different resolved config") and the run's `train.sh` / `train.sbatch` refuses it
  ("train.batchnorm_stats is missing"). Its BatchNorm statistics have already drifted (see below), so start it again under a new
  `run.name`.
* `itf certify` can now fail the safety gate on runaway insertions (see below). Evaluation results written by fix release 1 are still
  accepted: certify recomputes every safety metric from `utterances.jsonl`.
* No command-line flag or config key was removed.

### What was broken in fix release 1, and is fixed

**Full fine-tuning let the encoder's BatchNorm statistics drift.** In `full_ft` the 32 BatchNorm layers of the encoder stayed in
train mode: only BatchNorm whose parameters were all frozen was kept in eval mode, and `full_ft` freezes nothing. BatchNorm running
statistics are buffers, not parameters, so they moved on every forward pass whatever the learning rate, and after a few hundred
batches of one language they held the statistics of the last few batches instead of those of the multilingual mixture the model
was trained on. Every language was then decoded with normalisation the weights were not trained with. This, not the learning
rate, caused most of the damage reported for full fine-tuning in fix release 1. Measured on Core with 38 h of Kannada, held-out
normalised WER (base: Kannada 35.70, English 11.69):

* learning rate 1e-30 (weights bit-identical to the base), 200 steps: Kannada 38.50, English 22.58 before the fix; with BatchNorm
  kept in eval mode the run equals the base in all 8 languages;
* learning rate 3e-6, 1,000 steps: Kannada 39.40, English 50.28 before the fix; 36.09 and 12.14 with BatchNorm kept in eval mode.

New config key `train.batchnorm_stats`: `frozen` (default) keeps every BatchNorm layer in eval mode for the whole run, so its
running statistics stay the released ones while its weight and bias still train; `update` restores the earlier behaviour. The
`adapter_linear`, `decoder_only` and `encoder_frozen` regimes freeze the encoder and already kept its BatchNorm in eval mode; they
are unaffected. Verified on GPU through `itf train`: at learning rate 1e-30 the export decodes all 1,550 held-out utterances exactly as
the base model; at 5e-5, and on 2 GPUs with a kill and resume, every BatchNorm buffer is bit-identical to the base on every rank and
in every checkpoint while all other weights train.

**Runaway decodes were hidden inside WER averages.** A decode that repeats a word, a phrase or a digit string for hundreds of tokens
on one utterance can move the WER of a 150-utterance language by more than 10 points (one such English utterance did, in a damaged
run). `itf eval` now reports `runaway_insertion` (normalised hypothesis more than 3 times as long as the reference, in words or in
characters) and lists every such utterance by id in `eval_report.md`; `itf certify` fails the safety gate when the fine-tuned model
has more of them than the base model. The existing `repeat_loop` rate only sees one word repeated in a row.

### What is still true after this fix

Full fine-tuning on one language is not recommended without multilingual replay data. With the fix, at the default 5e-5, 1,000
steps of `full_ft` on 38 h of Kannada-only data still made held-out Kannada about 1.8 to 1.9 points worse (35.70 to 37.49 and 37.64
in two runs; Malayalam 36.64 to 39.25 in one of them); English stayed within about 1 point. This comes from the weight updates themselves (the run at learning rate 1e-30 equals the base), and is
what the forgetting certification (`itf certify`) exists to catch. Nothing here shows that full fine-tuning improves the model.
See [docs/finetune/hyperparameters.md](docs/finetune/hyperparameters.md).

## Fix release 1

The first fix release after the initial publication of this toolkit. It changes behaviour in several places on purpose; read
"Upgrading" before you update a checkout that has runs in progress.

### Upgrading

* **A run started with the first release cannot be resumed after upgrading.** The resolved-config hash changed (a new
  `train.baseline_cell_wer` key, and the tokenizer block is no longer redacted in the saved config), so `itf train` refuses to
  resume it ("exists with a different resolved config"). Finish such runs with the version that started them, or start them again
  under a new `run.name`.
* A run prepared by the first release has no `run_id`, so `itf certify --export` cannot tie evidence to it and does not pass.
* Attestations, flat manifests, packs, SHAR yaml and mapping-shaped `input_cfg` files written by the first release's `itdb` are still
  accepted by the data gate; the sampling weights of the old relative `input_cfg` files are not bound.
* Checkpoint names now carry the optimizer step (`...-step=120.ckpt`); checkpoints with the old names still resume.
* The default learning rate of full fine-tuning (`full_ft`) in the default tier (`mid`) is now 5e-5 (was 3e-6), the rate of the
  original training scripts; it is not validated for fine-tuning on one language, where full fine-tuning has made held-out WER worse
  in the runs measured so far (see `docs/finetune/hyperparameters.md`; most of that damage was a BatchNorm bug, fixed in fix release
  2). Other tiers and regimes are unchanged.
* No command-line flag or config key was removed.

### What was broken in the first release, and is fixed

**Multi-GPU training.**
* Training on more than one GPU from a flat manifest could crash at a validation or checkpoint point (`SymIntArrayRef expected to
  contain only concrete integers` or a CUDA out-of-memory error asking for more than 1 EB). NeMo seeds the sampler of each process
  differently, so the ranks cut different batch sequences and left an epoch at different batches; per-rank traces show one rank
  entering the checkpoint callback alone, and the final step to the error text is inferred, not observed. Every rank now uses
  `run.seed` for flat manifests and for `input_cfg` mixes of flat manifests.
* Ranks started by `itf train --launch` recorded world size 1 and refused to resume ("world size changed 1 -> N"); a plain `itf train`
  on a multi-GPU machine (Lightning starting the ranks itself) had the same problem. Both now record the world size that actually runs.
* All ranks wrote the same temporary run files; only global rank zero writes them now. NeMo's `exp_manager` no longer moves the run
  files away at each start. Every rank resumes from the newest checkpoint.

**Tarred and SHAR route.**
* Every `data.tarred` run died before its first step (`'IterableDatasetWrapper' has no len()`); fixed.
* Tarred and SHAR sources were not bound to the attestation by the data gate; they are now bound through the attested pack index,
  and an `input_cfg` entry is bound by the `type` NeMo reads it as.
* `train.max_epochs` without `train.max_steps` on a streamed source trained one optimizer step per epoch; it is now refused.
* The data builder now writes `input_cfg` files NeMo can load directly (a list with absolute paths in `.abs.yaml`) and records their
  hashes in the pack index.

**Checkpoint averaging.** `itf average` crashed on real NeMo checkpoints and read every step as 0; it now loads them, reads the
step from the checkpoint and averages one file at a time.

**Small data.** A run whose epoch was shorter than the validation interval never validated and never wrote a checkpoint.

**Notebook.** The Colab notebook used a wrong model file name, had a broken export cell, carried unfilled placeholders and did not
install cleanly; a Flex notebook did not exist. One template now generates the notebook of each family.

**Export and evaluation.** Safetensors exports of adapter-trained models lacked the adapter spec; packages without a base hash
loaded onto any base; `itf eval` failed on CPU, on manifest-relative audio paths and on three-letter codes such as `kan`.

**Certification holes.** `itf certify` could reach `pass`:
* with one evaluated language (no retained-language evidence);
* with a gate file that overrode a computed gate or marked a gate `not_applicable`;
* for a run trained on unverified data, from an unpinned base model, or resumed from a checkpoint outside the run;
* with gate files, evaluation results or an export that belonged to another run.
All four are closed (see "Refused now").

**Data builder (`itdb`).**
* A build could attest an empty train or dev split; changed `split_ratios` were silently ignored after a first PASS.
* Re-packing left shards of an earlier build in place, and the attestation's closure hash covered them.
* Near-duplicate detection made most pairs candidates (slow on real data); candidates now come from aligned 24-bit votes.
* A corpus with no eligible rows ended in a traceback instead of a refusal with reasons.

**Other.** `redact()` hid the tokenizer config; checkpoints were staged in `$TMPDIR` (a second full copy, and on a laptop the copy
was killed); `setup.sh` could build a broken venv (it now runs `pip check` and an import smoke test, and `itf doctor` reports a
broken environment).

### Refused now (deliberately)

* `itf certify` does not pass without retained-language evidence, without `--export`, or when any gate file, evaluation result or the
  export is not about the run being certified (gate files name the export they checked; declarations name the run's `run_id`).
* `itf certify` never passes a run stamped `data_gate_unverified`, `model_unverified`, `resume_external_unverified`, or an export
  stamped UNVERIFIED (`weights_external_unverified`, incomplete licence closure).
* A gate file may not supply a computed gate or `not_applicable`.
* `model_overrides.train_ds` / `validation_ds` may not name a data source (`manifest_filepath`, `tarred_audio_filepaths`,
  `shar_path`, `input_cfg`, `cuts_path`) or augmentation audio (`noise_path`, `rir_path`).
* An `input_cfg` entry whose keys are not the ones NeMo reads for its `type`, with `cuts_path`, or with an unknown or missing `type`.
* `model_overrides.train_ds.concurrent_bucketing=true` together with bucketing on a flat source (itf turns concurrency off there).
* `train.max_epochs` without a positive `train.max_steps` on a tarred, SHAR or packed source.
* A copied manifest whose relative audio paths no longer resolve.
* `itf average` on file names outside the run's `checkpoints/`.
* A Flex `data.mode_share` declaration that does not match the training data; `itf data-gate` checks the model family by default.
* `itdb`: an empty required split; changed split settings without `--resplit`; packing into a directory that holds entries no earlier
  pack wrote; an attestation for a pack directory that holds unlisted files.

Stamped instead of refused: `run.resume=<checkpoint outside the run>` (run stamped `resume_external_unverified`) and
`itf export --run-dir R --weights W` with `W` neither a checkpoint of `R` nor an `itf average` output of `R` (export stamped
`weights_external_unverified`, so UNVERIFIED).

### Verification status

Verified on GPUs in this release:
* Multi-GPU training of Core from a flat manifest: `--cluster torchrun` on 2 and on 3 GPUs of one node, and a plain `itf train` on 2
  GPUs, each through six validation and checkpoint points across epoch boundaries, killed and resumed to the end.
* Training of Core from each data route, with the data gate on and PASS, one language (Kannada), one GPU, NeMo 3.0.0, 20 steps of
  `adapter_linear` each: flat manifest, NeMo-tar (`input_cfg.nemo_tar.yaml`, and earlier also `data.tarred`) and SHAR
  (`input_cfg.shar.yaml`). These ran on a trial merge of the two fix branches that preceded the last fixes of this release.
* `scripts/setup.sh` end to end in a fresh directory with an empty pip cache on one Linux node.

Everything else below is unit-tested on CPU at most.

Not verified:
* Flex training from SHAR, including ITN / romanized prompting from SHAR cuts; SHAR through `data.shar_path` (the run used
  `input_cfg.shar.yaml`).
* Training under NeMo 3.1.0 (the GPU training checks above used NeMo 3.0.0).
* Flex multi-GPU training.
* More than 3 ranks, `--cluster slurm`, and more than one node.
* Multi-GPU reading of the tarred and SHAR routes, and bucketing (`use_bucketing`) on any GPU run.
* The notebooks on a real Colab runtime.
* A real 24 GB card (the 24 GB preset was emulated; the smallest real card was a 16 GB laptop GPU with short clips).
* Windows and macOS, and the Docker image.
* `itf parity` decoding under NeMo (CPU stand-in only), `itf average` on a real run, and a full `itf certify --export` on a real export.
