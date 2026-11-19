# Installation

## Supported runtime

| | version | status |
|---|---|---|
| NVIDIA NeMo | 3.0.0 | **default install**: `nemo_toolkit[asr]==3.0.0` from PyPI; Core and Flex load with identical outputs to 3.1.0 |
| NVIDIA NeMo | 3.1.0 | supported when built from source (not on PyPI); the runtime the GPU smokes and memory table were measured on (`runtime.canonical.nemo`) |
| NeMo 2.8.0rc0 and the historical fork | | unsupported |

Anything else raises one actionable error unless you pass `--allow-untested` (the run is then stamped
`allow_untested` and is not contract-valid). The exact Python, PyTorch, CUDA, cuDNN, Lightning, Lhotse,
SentencePiece, FFmpeg, soxr and container-digest pins are taken from the environment that passed the NeMo
3.1.0 GPU smoke: **they are not published yet, and a release is blocked until they are** (unverified).

## Install

```bash
scripts/setup.sh                        # easiest: venv (Python 3.10-3.12) + NeMo 3.0.0 + all packages + doctors; --no-nemo for CPU only
```

Then accept the model licence on its Hugging Face page, log in (`huggingface-cli login` or `HF_TOKEN`) and run
`itf fetch-model|flex` (downloads the gated `.nemo`, verifies its pinned sha256, prints the path). `--model` accepts
a path, `core` / `flex`, or `hf:bodhan-ai/indic-transcribe-flex`; data recipes take `models: {tokenizer: flex}`.

```bash
# from the repository root; installs contracts + data + finetune in one go (see ../../README.md)
scripts/install.sh                      # CPU only: config, gate, eval maths, guards, export packaging, tests
scripts/install.sh --nemo               # + NeMo 3.0.0 from PyPI (training, transcription, reload parity); safetensors is in the default set

# or by hand (contracts first: finetune depends on it by exact version, ==1.0.3)
pip install -e packages/contracts
pip install -e "packages/finetune[dev]"                 # CPU only
pip install -e "packages/finetune[dev,nemo,export,hub]"     # + NeMo 3.0.0 (PyPI) and safetensors
```

`indic-transcribe-contracts==1.0.3` is a plain dependency of `indic-transcribe-finetune`, resolved from the sibling
`packages/contracts` directory of this repository (there is no wheel to download). The exact version is also checked in code
(`itf doctor` prints `contracts source: contracts`).

All NeMo / torch / Lightning imports are lazy, so the CPU install is enough for `resolve`, `validate`,
`data-gate`, `scan`, `certify`, the scoring half of `eval`, and the packaging half of `export`.
If the contracts package is somehow absent, a small local fallback mirrors the v1 decisions; it cannot verify the tokenizer
lock and never yields contract-valid hashes (`itf doctor` prints `contracts source: fallback`). A normal install never uses it.

## Docker (experimental, NOT a supported v1 path)

> **Status: template only.** The image cannot be built from this tree: the verified NeMo 3.1.0 image digest and
> a release-time image digest are not committed, and there is no CI image build. Use the pip
> install above (cluster-verified on NeMo 3.1.0 and 3.0.0) until those exist.

The [Dockerfile](../../docker/finetune/Dockerfile) builds on the stock NeMo 3.1.0 image **pinned by digest**. The default digest
is a deliberate placeholder so an unpinned build fails. Models are mounted, never baked in; no token is used
at build time.

```bash
docker build --build-arg BASE_DIGEST=sha256:<verified> --build-arg CONTAINER_DIGEST=<digest> -f docker/finetune/Dockerfile -t itf .      # from the repository root
docker run --gpus all -v /models:/models:ro -v /data:/data -v /runs:/runs -e HF_TOKEN itf doctor --model /models/indic_transcribe_flex.nemo
```

## Verify

`itf doctor --model <.nemo>` loads the archive read-only (no unsafe members), checks the vocabulary size,
prompt format, tokenizer files against the contract lock and, with NeMo present, applies the shim and
reports the five capability probes (`aggregate_tokenizer`, `romanized_prompt_slot`, `lang_fallback`,
`max_token_len_filter`, `casefold_validation_wer`).
