# Hyperparameters

**Everything here is a conservative starting default, not a calibrated result.** The recipe carries
`recipe_status: starting_default` and the LRs below are unverified on this model. Treat the first run as a
calibration run and watch the macro validation metric.

**The default learning rate is 5e-5** (`--recipe mid`, the default tier, with `--regime adapter_linear`); the table
below gives the starting value for every tier and regime. All of them are uncalibrated (`calibrated: false`). One measurement
on this model so far: with 5e-5 and `adapter_linear` on a real 38 h Kannada training set, dev WER did not move in 400 optimizer
steps (28.28 % to 28.30 %). That is one language and one data size, and it does not show that the rate is too low: the base model
was most likely trained on data from the same source (IndicVoices), so there may have been little left to learn on that set.
Set `--set optim.lr=...` yourself and watch the validation metric.

**Full fine-tuning (`full_ft`) in the default tier starts at 5e-5**, the learning rate of the original training scripts this
toolkit is derived from (full-model post-training and mid-training of the released models). It is a starting value taken from
those scripts, not a value validated for fine-tuning on one language. What was measured: on a 38 h Kannada-only training set,
1,000 steps of full fine-tuning made held-out WER worse, for Kannada and for the other languages, at both learning rates tested
(5e-5 itself was not among them):

| run | Kannada WER % | English WER % |
|---|---|---|
| base model | 35.70 | 11.69 |
| `full_ft`, 3e-6 | 39.40 | 50.28 |
| `full_ft`, 1e-4 | 38.26 | 20.87 |

The cause is under investigation. Until it is understood, treat full fine-tuning on one language as risky: mix in replay of the
other languages, and run the forgetting certification (`itf certify`, [forgetting](forgetting.md)) before you use or publish
such a model. The other tiers' `full_ft` values (1e-6 `low`, 1e-5 `high`) are unchanged starting values, equally uncalibrated.

Classify each **language** by post-QA transcribed hours (2 h of Santali inside a 200 h corpus is low-resource
for Santali) and pick `--recipe low|mid|high`.

| data per language | `--recipe` | LR adapter | decoder_only | encoder_frozen | full_ft | audio/update | warm-up | max schedule |
|---|---|---|---|---|---|---|---|---|
| 1-10 h | `low` | 1e-4 | 5e-6 | 3e-6 | 1e-6 | 120 s | 10 % | 30 epochs or 8k steps |
| 10-100 h | `mid` | 5e-5 | 1e-5 | 7e-6 | 5e-5 | 300 s | 5 % | 12 epochs or 25k steps |
| > 100 h | `high` | 2e-5 | 1e-5 | 1e-5 | 1e-5 | 600 s | 3 % | 4 epochs or 100k steps |

Shared: AdamW betas (0.9, 0.98), eps 1e-8, weight decay 0.01, grad clip 1.0, cosine to 10 % of peak,
bf16-mixed, SpecAugment fixed at 2 freq / 2 time masks, ratio 0.05 for every recipe (override via `spec_augment.*`). Label
smoothing, target-length limits and activation checkpointing are those of the released model config (not exposed in v1).
The `audio/update` column is guidance only: the applied batch geometry is the preset's `batch_duration` x `accum_grad_batches`. No aggressive noise, speed or reverb augmentation by default.

Rules of thumb that are policy, not tuning: keep the encoder frozen unless you have evidence it helps the
language you target; mix replay of the original languages (and, for Flex, all three modes) into every
training set ([forgetting](forgetting.md)); validate on DEV only; never select on a TEST split.
