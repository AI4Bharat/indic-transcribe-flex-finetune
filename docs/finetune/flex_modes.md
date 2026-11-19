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

Training Flex on native data alone silently destroys the other two modes. `itf train` / `itf validate`
refuse unless `data.mode_share` provides replay: `itn >= 0.10`, `romanized >= 0.10`, and together `>= 0.20`
(`flex.*_replay_min_ratio`). Documented exceptions (`flex.preservation_exception`):

- `frozen_decoder_with_replay`: a regime that does not train the decoder, with the replay above;
- `teacher_consistency`: v1.1 mechanism, accepted as declared;
- `uncertified`: you accept the risk; the run and every export are stamped `flex_modes_unverified` and cannot
  reach a `pass` publish state.

## Evaluation of modes

`itf eval` scores each (language, mode) cell separately; numeral normalisation is never applied (so ITN digits
are scored as written). Mode-sensitive behaviour (changing only the prompt must change the output) is part
of the parity fixtures and the planned mode-certification matrix; the per-mode checks beyond WER (romanized
Latin ratio, ITN digit retention) are **not implemented in v1** beyond the wrong-script rate (unverified gap).
