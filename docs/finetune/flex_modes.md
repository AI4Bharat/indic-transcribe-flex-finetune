# Flex modes

Flex produces three mutually exclusive outputs per request, chosen by two prompt slots:

| mode | itn | romanized | output |
|---|---|---|---|
| `native` | false | false | native script, spoken-number words |
| `itn` | true | false | native script with inverse text normalisation (digits, Latin spans) |
| `romanized` | false | true | Latin script |

`mixed_itn` is a documentation alias for `itn`; it is never a stored value. `itn=true, romanized=true` is
invalid and hard-fails. v1 validates and packages ITN / romanized targets that you supply; it does not
generate them.

## Native-only fine-tuning is an error

Training Flex on native data alone silently destroys the other two modes. `itf train` / `itf validate` refuse
unless `data.mode_share` provides replay: `itn >= 0.10`, `romanized >= 0.10`, and together `>= 0.20`
(`flex.*_replay_min_ratio`).

**`data.mode_share` is checked against your data.** It is compared with the share of examples per mode in the training manifest
(the rows' `itn` / `romanized` columns) or in the `itdb` pack families (tarred / SHAR / `input_cfg`). A declaration that differs by more than 0.02
(absolute, per mode) is refused with the declared and measured values and the `--set` line that matches the data. If the source cannot
be read (missing files, a source that is not an `itdb` pack), the run is stamped `flex_modes_declared_unverified` instead, and its
export is UNVERIFIED.

**Native-only data.** With data that has no ITN / romanized rows the only supported way to run is
`--set flex.preservation_exception=uncertified`: the run is stamped `flex_modes_unverified`, every export is stamped UNVERIFIED, and
`itf certify` (given `--run-dir`) leaves the `flex_modes` gate at `insufficient_evidence`, so such a run can never reach publish state
`pass`. Expect the ITN and romanized outputs to degrade; the toolkit does not measure by how much.

Other values of `flex.preservation_exception`:

- `frozen_decoder_with_replay`: a regime that does not train the decoder, with the replay above (still checked against `data.mode_share`);
- `teacher_consistency`: planned for v1.1 and not implemented in this release. Nothing protects the modes, so the run is stamped
  `flex_modes_unverified` exactly like `uncertified`;
- `uncertified`: as above.

## Evaluation of modes

`itf eval` scores each (language, mode) cell separately; numeral normalisation is never applied (so ITN digits
are scored as written). Mode-sensitive behaviour (changing only the prompt must change the output) is part
of the parity fixtures and the planned mode-certification matrix; the per-mode checks beyond WER (romanized
Latin ratio, ITN digit retention) are **not implemented in v1** beyond the wrong-script rate (unverified gap).
