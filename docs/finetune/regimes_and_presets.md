# Regimes and presets

A **regime** decides which parameters train. A **preset** sets memory-driven batch geometry. Pair them
deliberately; `itf validate` warns when a preset is used with a regime it was not tuned for.

| regime | trains | expected trainable fraction | notes |
|---|---|---|---|
| `adapter_linear` | LinearAdapter modules only (dim 128, pre-norm, dropout 0.05, encoder + decoder) | 0.05 % to 5 % | the low-memory regime; save, strict reload and decode parity verified on NeMo 3.1.0 (Core and Flex smokes); long-run stability not yet measured |
| `decoder_only` | `transf_decoder`, `log_softmax` | 10 % to 70 % | |
| `encoder_frozen` | decoder, head, `encoder_decoder_proj` (+ `transf_encoder` where present) | 10 % to 75 % | |
| `full_ft` | everything | 95 % to 100 % | highest forgetting risk |

Startup prints and saves `parameter_report.json`; zero matched parameters, or a trainable fraction outside
the regime's range, fails before training.

| preset | max clip | microbatch audio | accum | designed for | status |
|---|---|---|---|---|---|
| `quickstart_24gb` | 20 s | 40 s, <= 4 cuts | 4 | `adapter_linear` | **unverified**: no "24 GB supported" claim until Core and Flex adapter smokes pass on a real 24 GB GPU with >= 10 % peak-memory headroom |
| `quickstart_48gb` | 30 s | 120 s, <= 8 cuts | 2 | `encoder_frozen` | unverified |
| `quickstart_80gb` | 40 s | 240 s, <= 16 cuts | 2 | `full_ft` | unverified |

**Measured peak memory** (NeMo 3.1.0, H100 80 GB, bf16-mixed, 2 steps, preset micro-batch, clips <= 15 s):
`adapter_linear` 9.1 GiB (Core) / 9.6 GiB (Flex) with `quickstart_24gb`; `decoder_only` 12.2 GiB and
`encoder_frozen` 11.5 GiB with `quickstart_48gb`; `full_ft` 35.0 GiB with `quickstart_80gb`. These are
lower bounds: longer clips raise them, and none was measured on a real 24 GB card. See the README table.

All presets are conservative starting points with bf16-mixed precision; activation checkpointing, label smoothing and target-length limits are those of the released model config (not exposed in v1); they
are not measured. A memory profiler (`profile-oom`) is planned and is not part of this release.
