"""Team 1 supervisor configuration loader.

Loads config/team1_supervisor.yaml into a frozen dataclass. Fails loudly on
missing keys, unknown keys, wrong types or out-of-range values.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import yaml

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_CONFIG_PATH = os.path.join(PKG_ROOT, "config", "team1_supervisor.yaml")

VALIDATION_CHECK_NAMES = (
    "ik", "joint_limits", "singularity", "collision", "velocity_acceleration", "torque",
)


class ConfigError(ValueError):
    """Raised when the supervisor configuration is missing, unknown or invalid."""


@dataclass(frozen=True)
class SupervisorConfig:
    # Defaults equal the YAML values (a test enforces this). ASSUMPTIONs are documented in the YAML.
    min_joint_confidence: float = 0.60
    stale_after_s: float = 0.5
    future_timestamp_tolerance_s: float = 0.2
    scan_retries: int = 2
    d_replan_m: float = 0.002
    command_timeout_default_s: float = 60.0
    timeouts_before_fault: int = 2
    adjacent_endpoint_tolerance_m: float = 0.010
    require_weld_intent_confirmed: bool = True
    fixture_rotation_enabled: bool = False
    allow_not_available_checks: Tuple[str, ...] = ("singularity", "torque")
    anomaly_pause_enabled: bool = True
    pause_on_process_data_degraded: bool = False
    request_timeout_s: float = 30.0
    replans_before_block: int = 2
    initial_trajectory_revision: int = 1
    fixture_angle_tolerance_rad: float = 0.01
    # None disables persistence / logging (in-memory supervisor, used by tests and the mock pipeline).
    state_file: Optional[str] = "data/logs/team1_state.json"
    log_file: Optional[str] = "data/logs/team1_decisions.jsonl"

    def thresholds(self) -> Dict[str, Any]:
        """Thresholds in force (for the audit log); excludes file paths."""
        d = dataclasses.asdict(self)
        d.pop("state_file")
        d.pop("log_file")
        d["allow_not_available_checks"] = list(self.allow_not_available_checks)
        return d


_FLOAT_POSITIVE = {
    "stale_after_s", "command_timeout_default_s", "request_timeout_s",
    "adjacent_endpoint_tolerance_m", "d_replan_m", "fixture_angle_tolerance_rad",
}
_FLOAT_NONNEG = {"future_timestamp_tolerance_s"}
_INT_MIN1 = {"timeouts_before_fault", "initial_trajectory_revision"}
_INT_NONNEG = {"scan_retries", "replans_before_block"}
_BOOLS = {
    "require_weld_intent_confirmed", "fixture_rotation_enabled",
    "anomaly_pause_enabled", "pause_on_process_data_degraded",
}
_PATHS = {"state_file", "log_file"}
_ALL_KEYS = {f.name for f in dataclasses.fields(SupervisorConfig)}


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate_mapping(raw: Dict[str, Any]) -> SupervisorConfig:
    """Validate a mapping and build a SupervisorConfig. All keys are required."""
    if not isinstance(raw, dict):
        raise ConfigError("config root must be a mapping")
    unknown = sorted(set(raw) - _ALL_KEYS)
    if unknown:
        raise ConfigError(f"unknown config keys: {unknown}")
    missing = sorted(_ALL_KEYS - set(raw))
    if missing:
        raise ConfigError(f"missing config keys: {missing}")

    values: Dict[str, Any] = {}
    for key, v in raw.items():
        if key == "min_joint_confidence":
            if not _is_num(v) or not 0.0 <= v <= 1.0:
                raise ConfigError(f"{key} must be a number in [0, 1], got {v!r}")
            values[key] = float(v)
        elif key in _FLOAT_POSITIVE:
            if not _is_num(v) or v <= 0:
                raise ConfigError(f"{key} must be a number > 0, got {v!r}")
            values[key] = float(v)
        elif key in _FLOAT_NONNEG:
            if not _is_num(v) or v < 0:
                raise ConfigError(f"{key} must be a number >= 0, got {v!r}")
            values[key] = float(v)
        elif key in _INT_MIN1:
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ConfigError(f"{key} must be an integer >= 1, got {v!r}")
            values[key] = v
        elif key in _INT_NONNEG:
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ConfigError(f"{key} must be an integer >= 0, got {v!r}")
            values[key] = v
        elif key in _BOOLS:
            if not isinstance(v, bool):
                raise ConfigError(f"{key} must be true or false, got {v!r}")
            values[key] = v
        elif key == "allow_not_available_checks":
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ConfigError(f"{key} must be a list of strings, got {v!r}")
            bad = sorted(set(v) - set(VALIDATION_CHECK_NAMES))
            if bad:
                raise ConfigError(f"{key} contains unknown check names: {bad}")
            values[key] = tuple(sorted(set(v)))
        elif key in _PATHS:
            # The False arc of this elif is never taken: every dataclass field has exactly one validator branch
            # above (tests/team1/test_round2_gaps.py::test_A9_every_config_field_has_exactly_one_validator).
            if v is not None and (not isinstance(v, str) or not v.strip()):
                raise ConfigError(f"{key} must be a non-empty string, got {v!r}")
            values[key] = v
    return SupervisorConfig(**values)


def resolve_path(path: Optional[str], root: str = PKG_ROOT) -> Optional[str]:
    """Resolve a (possibly relative) config path against the package folder."""
    if path is None:
        return None
    return path if os.path.isabs(path) else os.path.join(root, path)


def load_config(path: Optional[str] = None) -> SupervisorConfig:
    """Load and validate the YAML file. Relative state/log paths are resolved to absolute."""
    cfg_path = path or DEFAULT_CONFIG_PATH
    try:
        with open(cfg_path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {cfg_path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"config file is not valid YAML: {exc}") from exc
    cfg = validate_mapping(raw)
    return dataclasses.replace(
        cfg, state_file=resolve_path(cfg.state_file), log_file=resolve_path(cfg.log_file)
    )


def in_memory_config() -> SupervisorConfig:
    """Defaults with persistence and logging disabled."""
    return SupervisorConfig(state_file=None, log_file=None)
