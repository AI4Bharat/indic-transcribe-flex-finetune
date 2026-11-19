# Forgetting certification

`itf certify` answers one question: *did fine-tuning hurt what it should not have hurt?* It never says
"pass" on thin evidence.

## Inputs

`itf eval` output (`utterances.jsonl`) for the **base** and the **fine-tuned** model, on the **same**
utterances (paired by `id`). The pack should cover every language you want to certify and, for Flex, all
three modes. Minimum per language x mode cell: **500 utterances and 60 minutes**; the repository ships no
audio for this, you supply a licensed pack. Below the minimum the cell is `insufficient_evidence`.

## Rule (per language x mode cell, normalised WER)

```
margin = max(1.0 pp, 5 % of the base WER)        delta = WER_finetuned - WER_base
95 % paired bootstrap CI over utterances (seeded, 1000 resamples by default)

pass                   CI upper bound <= margin          (non-inferiority shown)
fail                   CI lower bound >  margin          (regression beyond the margin shown)
insufficient_evidence  CI straddles the margin, cell too small, or cell missing on either side
```

A cell is never `pass` on a point estimate. Macro limits are **warnings only** (retained-language macro
+0.50 pp; Flex per-mode macro +0.75 pp). `--target-lang` adds the target-improvement rule (relative macro
improvement >= 2 %); `--new-language` waives it when the base has no score.

## Safety gate

Silence hallucination <= 0.01 and no more than +0.5 pp over base; literal `REDACTED` rate <= 0.001; zero
`<unk>`/U+FFFD in hypotheses; wrong-script excess no more than +0.5 pp over base. A suite with no silence
rows leaves silence hallucination unmeasured, so the safety gate is `insufficient_evidence`, not `pass`.

## Publish state

`itf certify` writes `forgetting.json` and `publish_state.json` and exits 0 only on `pass`.
The state is the conjunction of: run manifest valid, licence closure, secret/path scan, benchmark usage
declared, exact train/test overlap zero, forgetting, flex modes (or not applicable), safety, tokenizer parity,
export round trip. Gates you did not evaluate are `insufficient_evidence` ("gate not evaluated"). Supply
results with `--gate-file gates.json` (`{"secret_path_scan": {"state": "pass", "reasons": []}, ...}`).
`--override "<reason>"` stamps the state `unverified` with a model-card warning; it never becomes `pass`.

## Checkpoint selection

Selection score = unweighted mean over (language, mode) cells of normalised WER, `inf` if the point-estimate
regression guard trips. Use `train.monitor=val_macro_wer` with validation loaders named `<lang>-<mode>`
(e.g. `hi-native`); the callback is implemented but **unverified inside a real training run**.
`itf average` then averages the top-5 guarded checkpoints ([export](export.md)).
