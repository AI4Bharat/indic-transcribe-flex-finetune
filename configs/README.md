# Configs

The `itf` configuration tree is **package data** of `indic-transcribe-finetune` (the code loads it from the installed package),
so it lives at [`packages/finetune/src/indic_transcribe_finetune/configs/`](../packages/finetune/src/indic_transcribe_finetune/configs/):

| Group | Files |
|---|---|
| root | [`config.yaml`](../packages/finetune/src/indic_transcribe_finetune/configs/config.yaml) |
| `base_model/` | `core.yaml`, `flex.yaml` |
| `regime/` | `adapter_linear`, `decoder_only`, `encoder_frozen`, `full_ft` |
| `preset/` | `quickstart_24gb`, `quickstart_48gb`, `quickstart_80gb` |
| `recipe/` | `low`, `mid`, `high` (data-size hyper-parameter recipes) |
| `cluster/` | `local`, `torchrun`, `slurm` |

Compose and inspect any combination without data or GPU: `itf resolve --regime adapter_linear --preset quickstart_24gb`.
Reference: [docs/finetune/configuration.md](../docs/finetune/configuration.md). Data recipes for `itdb` are in [`../recipes/`](../recipes/).
