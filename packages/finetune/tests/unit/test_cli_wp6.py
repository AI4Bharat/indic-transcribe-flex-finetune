import json

import pytest

from indic_transcribe_finetune.cli import main
from indic_transcribe_finetune.eval.metrics import score_row


def _rows(path, err):
    with open(path, "w", encoding="utf-8") as f:
        for i in range(30):
            ref = "a b c d e f g h i j"
            hyp = ref.replace("a", "x") if (i < err) else ref
            f.write(json.dumps({"id": f"u{i}", "lang": "hi", "mode": "native", "reference": ref,
                                "hypothesis": hyp, "duration": 5.0}) + "\n")
        f.write(json.dumps({"id": "s", "lang": "hi", "mode": "native", "reference": "", "hypothesis": "",
                            "duration": 5.0, "is_silence": True}) + "\n")


def test_certify_cli_never_passes_with_missing_gates(tmp_path, capsys):
    _rows(tmp_path / "b.jsonl", 0)
    _rows(tmp_path / "f.jsonl", 0)
    rc = main(["certify", "--base-results", str(tmp_path / "b.jsonl"), "--ft-results", str(tmp_path / "f.jsonl"),
               "--family", "core", "--min-utterances", "10", "--min-minutes", "0", "--out", str(tmp_path / "o")])
    doc = json.loads((tmp_path / "o" / "publish_state.json").read_text())
    assert rc == 2 and doc["state"] == "insufficient_evidence" and not doc["publishable"]
    assert doc["gates"]["forgetting"]["state"] == "pass"
    assert doc["gates"]["tokenizer_parity"]["reasons"] == ["gate not evaluated"]
    assert (tmp_path / "o" / "forgetting.json").is_file()


def test_certify_cli_fails_on_regression(tmp_path):
    _rows(tmp_path / "b.jsonl", 0)
    _rows(tmp_path / "f.jsonl", 30)
    rc = main(["certify", "--base-results", str(tmp_path / "b.jsonl"), "--ft-results", str(tmp_path / "f.jsonl"),
               "--family", "core", "--min-utterances", "10", "--min-minutes", "0", "--out", str(tmp_path / "o")])
    assert rc == 2
    assert json.loads((tmp_path / "o" / "publish_state.json").read_text())["state"] == "fail"


def test_new_subcommands_registered(capsys):
    for sub in ("eval", "certify", "average", "export", "parity", "scan"):
        with pytest.raises(SystemExit) as e:
            main([sub, "--help"])
        assert e.value.code == 0
