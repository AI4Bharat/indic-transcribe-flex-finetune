# Changelog

## Fix release 1 (unreleased)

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
  in the runs measured so far (see `docs/finetune/hyperparameters.md`). Other tiers and regimes are unchanged.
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
