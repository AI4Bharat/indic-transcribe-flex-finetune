# indic-transcribe-data

The `itdb` data builder (ingest, audio canonicalisation, text normalisation, QA, dedup, splits, packing, HTML report, PASS attestation).
Part of the `indic-transcribe-finetune` repository: see the [root README](../../README.md) and [docs/data](../../docs/data/).

```bash
pip install -c ../../constraints.txt -e ../contracts -e ".[tokenizer,hub,test]"     # contracts first (exact ==1.0.4)
python -m pytest -q
```

