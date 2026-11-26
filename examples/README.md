# Examples

| Path | What | Status |
|---|---|---|
| [`slurm/train_adapter.sbatch`](slurm/train_adapter.sbatch) | adapter fine-tune of the released model on one 8-GPU node; generate the real launcher with `itf train --cluster slurm --launch` | unverified (multi-GPU training is not yet verified end to end) |
| [`notebooks/colab_flex_adapter.ipynb`](notebooks/colab_flex_adapter.ipynb) | Colab adapter-only notebook for Flex (needs ITN and romanized targets, or the `uncertified` exception) | UNVERIFIED, never executed |
| [`../recipes/`](../recipes/) | data recipes for `itdb` (Flex, long-form review) | `short_clips_flex`: see the root README for what was verified |
| [`../docker/`](../docker/) | Dockerfile templates (data builder, fine-tuning toolkit) | unverified templates; base digests are release-time inputs |
