import pytest
from omegaconf import OmegaConf

from indic_transcribe_finetune.config.resolve import (compute_model_overrides, config_hash, load_config, redact)
from indic_transcribe_finetune.config.validate import check_data_source, validate
from indic_transcribe_finetune.errors import ConfigError, PreflightError

BASES = ["core", "flex"]
REGIMES = ["adapter_linear", "decoder_only", "encoder_frozen", "full_ft"]
PRESETS = ["quickstart_24gb", "quickstart_48gb", "quickstart_80gb"]


@pytest.mark.parametrize("base", BASES)
@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("preset", PRESETS)
def test_every_combination_composes(make_cfg, base, regime, preset):
    sets = ["flex.preservation_exception=uncertified"]
    cfg = make_cfg(base, regime, preset, sets=sets)
    v = validate(cfg)
    assert v["data_source"] == "manifest_filepath"
    assert cfg.optim.lr is not None and cfg.train.max_steps


def test_unknown_group_and_top_level_key(make_cfg):
    with pytest.raises(ConfigError):
        load_config("core", "nope", "quickstart_80gb")
    with pytest.raises(ConfigError, match="unknown top-level"):
        make_cfg(sets=["bogus.key=1"])


@pytest.mark.parametrize("extra", [
    ["data.shar_path=s"], ["data.input_cfg=[{type: x}]"],
    ["data.tarred.tarred_audio_filepaths=a", "data.tarred.manifest_filepath=m"],
])
def test_two_data_sources_error(make_cfg, extra):
    cfg = make_cfg(sets=extra)
    with pytest.raises(ConfigError, match="exactly one"):
        check_data_source(cfg.data)


def test_no_data_source_error(make_cfg):
    cfg = make_cfg(sets=["data.manifest_filepath=null"])
    with pytest.raises(ConfigError, match="exactly one"):
        check_data_source(cfg.data)


def test_tarred_needs_both(make_cfg):
    cfg = make_cfg(sets=["data.manifest_filepath=null", "data.tarred.tarred_audio_filepaths=a"])
    with pytest.raises(ConfigError, match="both"):
        check_data_source(cfg.data)


def test_flex_native_only_is_error(make_cfg):
    with pytest.raises(PreflightError, match="D-18"):
        validate(make_cfg("flex", sets=["data.mode_share.native=1.0"]))


def test_flex_replay_ok_and_uncertified_flag(make_cfg):
    ok = make_cfg("flex", sets=["data.mode_share.native=0.6", "data.mode_share.itn=0.2",
                                "data.mode_share.romanized=0.2"])
    assert validate(ok)["flags"] == []
    unc = make_cfg("flex", sets=["flex.preservation_exception=uncertified"])
    assert validate(unc)["flags"] == ["flex_modes_unverified"]


def test_flex_frozen_decoder_exception_needs_non_decoder_regime(make_cfg):
    bad = make_cfg("flex", "decoder_only", sets=["flex.preservation_exception=frozen_decoder_with_replay",
                                                   "data.mode_share.itn=0.2", "data.mode_share.romanized=0.2"])
    with pytest.raises(PreflightError, match="does not train the decoder"):
        validate(bad)


def test_core_rejects_itn_mode(make_cfg):
    with pytest.raises(ConfigError, match="not supported by base model family core"):
        validate(make_cfg("core", sets=["data.mode_share.itn=0.5"]))


def test_unknown_language_and_mode(make_cfg):
    with pytest.raises(ConfigError, match="not supported by core"):
        validate(make_cfg(sets=["data.languages=[zz]"]))
    with pytest.raises(ConfigError, match="unknown mode"):
        validate(make_cfg(sets=["data.mode_share.mixed_itn=1"]))


def test_v1_disabled_features(make_cfg):
    with pytest.raises(ConfigError, match="v1.1"):
        validate(make_cfg(sets=["tokenizer.extension.enabled=true"]))
    with pytest.raises(ConfigError, match="LoRA"):
        validate(make_cfg(sets=["lora.enabled=true"]))


def test_target_registry(make_cfg):
    cfg = make_cfg(sets=["model_overrides.decoding._target_=os.system"])
    with pytest.raises(ConfigError, match="registry"):
        validate(cfg)


def test_hash_stable_and_sensitive(make_cfg):
    a, b = make_cfg(), make_cfg()
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(make_cfg(sets=["optim.lr=0.5"]))


def test_redaction():
    assert redact({"logging": {"wandb": {"api_key": "x", "project": "p"}}})["logging"]["wandb"] == \
        {"api_key": "<redacted>", "project": "p"}


def test_model_overrides_derivation(make_cfg):
    ov = compute_model_overrides(make_cfg())
    assert ov["train_ds"]["manifest_filepath"] == "train.json" and ov["train_ds"]["use_lhotse"]
    assert ov["optim"]["sched"]["min_lr"] == pytest.approx(ov["optim"]["lr"] * 0.1)


def test_validation_manifest_required(make_cfg):
    from indic_transcribe_finetune.errors import PreflightError
    cfg = make_cfg(sets=["data.validation_manifest=null"])
    with pytest.raises(PreflightError, match="validation_manifest"):
        validate(cfg)


def test_nested_typo_rejected(make_cfg):
    with pytest.raises(ConfigError, match="optim.epss"):
        make_cfg(sets=["optim.epss=1e-6"])


def test_optim_eps_is_wired(make_cfg):
    assert compute_model_overrides(make_cfg(sets=["optim.eps=1e-6"]))["optim"]["eps"] == 1e-6


@pytest.mark.parametrize("steps,expect", [(150, 15), (5, 1), (100000, 500)])
def test_val_check_interval_derived_from_max_steps(make_cfg, steps, expect):
    cfg = make_cfg(sets=[f"train.max_steps={steps}"])
    assert cfg.train.val_check_interval == expect          # min(recipe cadence, max(1, max_steps // 10)); recipe cadence is 500 here


def test_val_check_interval_explicit_wins(make_cfg):
    assert make_cfg(sets=["train.max_steps=150", "train.val_check_interval=7"]).train.val_check_interval == 7
