#!/bin/bash
# Example: adapter fine-tune on one 8-GPU node. UNVERIFIED on a real cluster until the GPU smokes pass.
# Generate and inspect the launcher instead of editing this file by hand:
#   itf train --regime adapter_linear --preset quickstart_24gb --cluster slurm \
#       --model /models/indic_transcribe_flex.nemo --launch \
#       --set run.name=my-adapter --set run.output_dir=/runs \
#       --set data.manifest_filepath=/data/train.jsonl \
#       --set data.gate.attestation_path=/data/gate_attestation.json \
#       --set base_model.sha256=<release sha256> --set base_model.revision=<40-hex commit>
# then:  sbatch /runs/my-adapter/train.sbatch
#SBATCH --job-name=itf-adapter
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --time=12:00:00
#SBATCH --signal=USR1@600
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Credentials come from your environment or secret manager, never from this file:
#   export WANDB_API_KEY=...   export HF_TOKEN=...
srun python -m indic_transcribe_finetune.train.run \
  --config /runs/my-adapter/resolved_config.yaml --model /models/indic_transcribe_flex.nemo
# Resume: submit the same script again. A changed world size or config hash is refused.
