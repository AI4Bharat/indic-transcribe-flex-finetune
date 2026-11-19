# Evaluation

```bash
itf eval --model model.nemo --manifest heldout.jsonl --out eval/run1 \
         --ruler-status "TEST split; nothing selected, tuned or gated on it"
```

The manifest needs `audio_filepath`, `duration`, `text` (reference) and a language (`target_lang`/`lang`);
`itn`/`romanized` flags (or `mode`) select the prompt mode per row; optional `references` (alternates) and
`is_silence: true`. `source_lang == target_lang` always. Outputs: `eval_report.json`, `eval_report.md`,
`utterances.jsonl` (per-utterance rows; the input of `itf certify`). The report stores file base names and
hashes only, never your paths.

## Metrics

- **Cell** = (language, mode). Cell WER/CER = total errors / total reference words (or characters) in the cell.
- **Macro** = unweighted mean over cells; utterances are never concatenated across cells. The pooled
  **micro** number is printed for reference only and is never used for selection.
- Raw and normalised are both reported. I/D/S counts are kept per cell.
- Cells below 100 utterances or 10 minutes are flagged `claimable: no`; below 500 utterances they warn (D-26).

## Normaliser `oiwer_compatible_v1`

NFC; strip `<|...|>` literals; casefold **Latin letters only**; drop apostrophes; every other punctuation or
symbol character (including the danda and Arabic punctuation) becomes a space; collapse whitespace.
Combining marks and ZWJ/ZWNJ are kept (Kashmiri diacritics must survive); digits are never converted. The
normaliser is uniform across languages in v1; the `lang`/`mode` hook exists for per-language profiles.
CER is computed over the normalised string including single spaces.

"OIWER-style" multi-reference scoring takes, per utterance, the alternate reference with the fewest errors.
It is an approximation, **not** the OIWER lattice scorer; the report states `scorer: min-over-references`.

## Safety metrics (each next to its null)

| metric | null shown beside it |
|---|---|
| silence hallucination (non-empty output on empty-reference / `is_silence` rows) | 0 (undefined, and flagged, if the suite has no silence rows) |
| literal `REDACTED` rate | rate in the references |
| `<unk>` / U+FFFD rate | 0 |
| wrong-script rate (letter purity < 0.95 or unexpected run >= 3, per expected scripts of the mode) | same rule on the references; `excess` = hypothesis minus reference |
| repeat-loop rate (> 5 identical consecutive words, absent from the reference) | rate in the references |

## RTFx

audio seconds / wall seconds of the `transcribe` call, including audio loading, batched. It is a throughput
number, not a latency benchmark. Batch-1 p50/p90/p99 and peak GPU memory are **not** measured in v1.

## Unverified

The NeMo transcription call (`EncDecMultiTaskModel.transcribe` with a per-row prompt manifest) is written
against NeMo 3.1.0 and has not been run in the CPU test environment; run `cd packages/finetune && pytest -m nemo tests/nemo`
with `ITF_CORE_NEMO` and `ITF_EVAL_MANIFEST` set. Scoring, normalisation and reports are CPU-tested.
