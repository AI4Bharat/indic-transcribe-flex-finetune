# Known limitations of the data front half

1. **Sindhi (`sd`) is Devanagari-primary.** The released tokenizers encode the standard Arabic-script Sindhi letters
   (implosives and retroflexes such as ڄ ڏ ڻ ٺ ٿ ڪ ڳ) to `<unk>`, while Devanagari Sindhi (including ॼ ॾ ॿ ॻ) encodes
   without `<unk>`. The released models therefore appear to have been trained and benchmarked on Devanagari-script Sindhi.
   WP2 accepts `sd` rows in Devanagari (`script = Deva`, `bcp47 = sd-Deva`) and **quarantines Arabic-script `sd`** with reason
   code `script_purity_quarantine` and sidecar detail `sd_arabic_unsupported_by_tokenizer`. Nothing is transliterated.
   Contracts 1.0.2 lists `sd` scripts as `("Deva", "Arab")` with primary `Deva`; no exemption code remains.
2. **No number verbalisation.** D-9 prescribes "verbalise if unambiguous, else review"; v1 has no number grammars, so every
   Unicode decimal digit in a native-mode target is a hard failure (`native_residual_digit`). Under the default
   `run.hard_fail_policy: quarantine_rows` such rows are quarantined with their reason (see "Rows to fix" in the HTML report and
   `final/quarantine.parquet`); `abort` stops the run instead. Core/native mode needs numbers written as words.
3. **Joiners are preserved, and unencodable ones quarantine the row.** The released tokenizer cannot represent ZWJ (`<unk>`) or
   ZWNJ (decodes as a space). The front half never deletes them: such rows go to `quarantine.parquet` with the original text and
   trace (`text_join_control_unrepresentable` once in the registry, else `script_purity_quarantine` + detail
   `join_control_unrepresentable_by_tokenizer`); an approved corrected target is needed to pack them.
4. **Rupee sign** (`U+20B9`, an `<unk>`): default policy `review` removes it with a trace entry and flags the row
   (`rupee_sign_review`, decision `review`); `reject` leaves it and the tokenizer gate hard-fails it.
5. **Signal checks are ADVISORY by default** (`audio_peak_warn`, `audio_level_*`, `dc_offset_*`, `snr_low_warn`, `speech_ratio_low_*`,
   `boundary_silence_*`, `bandwidth_narrow_warn`, `upsampled_telephony_warn`, `source_rate_warn`, `bit_depth_warn`,
   `channel_policy_review` exist in contracts 1.0.2). Thresholds are uncalibrated; a flag changes a decision only when the recipe lists it
   in `qa.decisions.enabled` (VAD-derived ones need a per-language/domain audit first).
6. **WADA-style SNR is clean-room** (simulated Gamma/Gaussian lookup), advisory only (D-4, D-21), never a sole reject.
7. **Fingerprints for exact duplicates only via hashes**: near-duplicate and leakage handling belongs to WP3.
8. **Ingest cache**: the ingest stage key includes every resolved source setting and each source audio file's full sha256
   (default `run.verify_sources: true`); with `false` it uses size + mtime + a sampled hash, and the audio stage still re-verifies the
   full hash. Stage keys also carry the package-source hash and the contracts `contracts.lock.json` hash.
