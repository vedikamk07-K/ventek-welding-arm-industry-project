"""Phase 1: configuration loader tests."""

import copy
import dataclasses
import os

import pytest
import yaml

from src.team1_autonomy.config import (
    ConfigError, DEFAULT_CONFIG_PATH, SupervisorConfig, in_memory_config, load_config,
    validate_mapping,
)


def _raw():
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_yaml_loads_and_matches_brief_values():
    cfg = load_config()
    assert cfg.min_joint_confidence == 0.60
    assert cfg.stale_after_s == 0.5
    assert cfg.future_timestamp_tolerance_s == 0.2
    assert cfg.scan_retries == 2
    assert cfg.d_replan_m == 0.002
    assert cfg.command_timeout_default_s == 60.0
    assert cfg.timeouts_before_fault == 2
    assert cfg.adjacent_endpoint_tolerance_m == 0.010
    assert cfg.require_weld_intent_confirmed is True
    assert cfg.fixture_rotation_enabled is False
    assert cfg.allow_not_available_checks == ("singularity", "torque")
    assert cfg.anomaly_pause_enabled is True
    assert cfg.pause_on_process_data_degraded is False
    assert os.path.isabs(cfg.state_file) and "data/logs/" in cfg.state_file
    assert os.path.isabs(cfg.log_file) and "data/logs/" in cfg.log_file


def test_dataclass_defaults_equal_yaml():
    yaml_cfg = load_config()
    default = SupervisorConfig()
    for f in dataclasses.fields(SupervisorConfig):
        if f.name in ("state_file", "log_file"):
            continue
        assert getattr(yaml_cfg, f.name) == getattr(default, f.name), f.name


def test_config_is_frozen():
    cfg = load_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.stale_after_s = 99.0


def test_every_key_is_commented_in_yaml():
    text = open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8").read().splitlines()
    for key in _raw():
        idx = next(i for i, line in enumerate(text) if line.startswith(f"{key}:"))
        assert text[idx - 1].lstrip().startswith("#"), f"{key} has no comment above it"


def test_guesses_are_marked_assumption():
    text = open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8").read()
    assert text.count("ASSUMPTION") >= 15


def test_missing_key_fails_loudly():
    raw = _raw()
    del raw["stale_after_s"]
    with pytest.raises(ConfigError, match="missing config keys.*stale_after_s"):
        validate_mapping(raw)


def test_unknown_key_fails_loudly():
    raw = _raw()
    raw["stale_after"] = 1.0
    with pytest.raises(ConfigError, match="unknown config keys.*stale_after"):
        validate_mapping(raw)


@pytest.mark.parametrize("key,bad", [
    ("min_joint_confidence", 1.5), ("min_joint_confidence", "0.6"),
    ("stale_after_s", 0), ("stale_after_s", True),
    ("scan_retries", -1), ("scan_retries", 1.5),
    ("timeouts_before_fault", 0),
    ("require_weld_intent_confirmed", "yes"),
    ("allow_not_available_checks", ["bogus"]),
    ("allow_not_available_checks", "torque"),
    ("state_file", ""),
])
def test_invalid_values_rejected(key, bad):
    raw = copy.deepcopy(_raw())
    raw[key] = bad
    with pytest.raises(ConfigError):
        validate_mapping(raw)


def test_missing_file_and_bad_yaml(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(str(tmp_path / "nope.yaml"))
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed")
    with pytest.raises(ConfigError, match="not valid YAML"):
        load_config(str(bad))


def test_in_memory_config_disables_persistence():
    cfg = in_memory_config()
    assert cfg.state_file is None and cfg.log_file is None
    assert "state_file" not in cfg.thresholds()
