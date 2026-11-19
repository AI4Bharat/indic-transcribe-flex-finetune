# Hyperparameters

**Everything here is a conservative starting default, not a calibrated result.** The recipe carries
`recipe_status: starting_default` and the LRs below are unverified on this model. Treat the first run as a
calibration run and watch the macro validation metric.

Classify each **language** by post-QA transcribed hours (2 h of Santali inside a 200 h corpus is low-resource
for Santali) and pick `--recipe low|mid|high`.

| data per language | `--recipe` | LR adapter | decoder_only | encoder_frozen | full_ft | audio/update | warm-up | max schedule |
|---|---|---|---|---|---|---|---|---|
| 1-10 h | `low` | 1e-4 | 5e-6 | 3e-6 | 1e-6 | 120 s | 10 % | 30 epochs or 8k steps |
| 10-100 h | `mid` | 5e-5 | 1e-5 | 7e-6 | 3e-6 | 300 s | 5 % | 12 epochs or 25k steps |
| > 100 h | `high` | 2e-5 | 1e-5 | 1e-5 | 1e-5 | 600 s | 3 % | 4 epochs or 100k steps |

Shared: AdamW betas (0.9, 0.98), eps 1e-8, weight decay 0.01, grad clip 1.0, cosine to 10 % of peak,
bf16-mixed, SpecAugment fixed at 2 freq / 2 time masks, ratio 0.05 for every recipe (override via `spec_augment.*`). Label
smoothing, target-length limits and activation checkpointing are those of the released model config (not exposed in v1).
The `audio/update` column is guidance only: the applied batch geometry is the preset's `batch_duration` x `accum_grad_batches`. No aggressive noise, speed or reverb augmentation by default.

Rules of thumb that are policy, not tuning: keep the encoder frozen unless you have evidence it helps the
language you target; mix replay of the original languages (and, for Flex, all three modes) into every
training set ([forgetting](forgetting.md)); validate on DEV only; never select on a TEST split.
