"""Team 1 InputGate: validates every incoming payload before the supervisor uses it.

Checks (all pure given the arguments; the gate holds no mutable state):
  1. producer matches the expected team (checked before the schema so a wrong
     producer gets its specific code; the schema `const` would otherwise mask it)
  2. JSON schema (Draft 7) with a FormatChecker that REALLY enforces date-time
     (jsonschema does not enforce date-time unless an extra package is installed)
  3. numbers are finite (NaN/Infinity are accepted by json.loads and must not pass)
  4. valid flag (not present on trajectory)
  5. freshness against the injected clock
  6. timestamp not in the future beyond a tolerance
  7. seq strictly advances per stream (not present on trajectory)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

from jsonschema import Draft7Validator, FormatChecker

from .config import PKG_ROOT, SupervisorConfig
from .constants import Reason

SCHEMAS_DIR = os.path.join(PKG_ROOT, "integration", "schemas")

UTC = dt.timezone.utc

# RFC 3339 date-time: full date, 'T', time with optional fraction, mandatory offset.
_RFC3339 = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$"
)


def parse_rfc3339(value: Any) -> dt.datetime:
    """Parse a strict RFC 3339 timestamp into an aware UTC datetime. Raises ValueError."""
    if not isinstance(value, str):
        raise ValueError("timestamp must be a string")
    m = _RFC3339.match(value)
    if not m:
        raise ValueError(f"not an RFC 3339 date-time: {value!r}")
    year, month, day, hour, minute, second = (int(m.group(i)) for i in range(1, 7))
    if second == 60:  # leap second: treat as 59 for ordering purposes
        second = 59
    frac = m.group(7)
    micro = int(round(float(frac) * 1_000_000)) if frac else 0
    if micro >= 1_000_000:
        micro = 999_999
    tz = m.group(8)
    if tz in ("Z", "z"):
        offset = dt.timedelta(0)
    else:
        sign = 1 if tz[0] == "+" else -1
        oh, om = int(tz[1:3]), int(tz[4:6])
        if oh > 23 or om > 59:
            raise ValueError(f"bad UTC offset in {value!r}")
        offset = sign * dt.timedelta(hours=oh, minutes=om)
    local = dt.datetime(year, month, day, hour, minute, second, micro,
                        tzinfo=dt.timezone(offset))  # raises ValueError for bad calendar values
    return local.astimezone(UTC)


def format_utc(moment: dt.datetime) -> str:
    """Format an aware datetime as `YYYY-MM-DDTHH:MM:SS.mmmZ` (UTC, millisecond precision)."""
    if moment.tzinfo is None:
        raise ValueError("naive datetime not allowed")
    return moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def make_format_checker() -> FormatChecker:
    """FormatChecker with a strict date-time check registered on top of the defaults."""
    checker = FormatChecker()

    @checker.checks("date-time", raises=ValueError)
    def _date_time(instance: Any) -> bool:  # noqa: ANN001
        if not isinstance(instance, str):
            return True  # non-strings are the schema type check's business
        parse_rfc3339(instance)
        return True

    return checker


# stream -> (schema name, expected producer, has seq, has valid flag)
STREAMS: Dict[str, Dict[str, Any]] = {
    "scene": {"schema": "scene", "producer": "team5", "seq": True, "valid": True},
    "trajectory": {"schema": "trajectory", "producer": "team6", "seq": False, "valid": False},
    "cell_state": {"schema": "cell_state", "producer": "team2", "seq": True, "valid": True},
    "process_feedback": {"schema": "process_feedback", "producer": "team3", "seq": True, "valid": True},
    "correction": {"schema": "correction", "producer": "team4", "seq": True, "valid": True},
}


@dataclass(frozen=True)
class GateResult:
    ok: bool
    code: str
    message: str
    stream: str
    seq: Optional[int] = None
    age_s: Optional[float] = None

    def as_log(self) -> Dict[str, Any]:
        return {"stream": self.stream, "ok": self.ok, "code": self.code, "message": self.message,
                "seq": self.seq, "age_s": None if self.age_s is None else round(self.age_s, 6)}


def _non_finite_path(obj: Any, path: str = "$") -> Optional[str]:
    if isinstance(obj, float) and not math.isfinite(obj):
        return path
    if isinstance(obj, dict):
        for k, v in obj.items():
            hit = _non_finite_path(v, f"{path}.{k}")
            if hit:
                return hit
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hit = _non_finite_path(v, f"{path}[{i}]")
            if hit:
                return hit
    return None


class InputGate:
    """Stateless validator. Per-stream `last_seq` is supplied by the caller (the supervisor owns it)."""

    def __init__(self, config: SupervisorConfig, schemas_dir: str = SCHEMAS_DIR) -> None:
        self.config = config
        self.format_checker = make_format_checker()
        self._validators: Dict[str, Draft7Validator] = {}
        for stream, spec in STREAMS.items():
            with open(os.path.join(schemas_dir, f"{spec['schema']}.schema.json"), "r", encoding="utf-8") as fh:
                schema = json.load(fh)
            Draft7Validator.check_schema(schema)
            self._validators[stream] = Draft7Validator(schema, format_checker=self.format_checker)

    def schema_errors(self, stream: str, payload: Any, limit: int = 3) -> List[str]:
        errs = sorted(self._validators[stream].iter_errors(payload), key=lambda e: list(map(str, e.path)))
        return [f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errs[:limit]]

    def age_s(self, payload: Mapping[str, Any], now: dt.datetime) -> Optional[float]:
        """Age of an already-accepted payload at `now` (None if the timestamp cannot be parsed)."""
        try:
            return (now - parse_rfc3339(payload.get("timestamp"))).total_seconds()
        except (ValueError, AttributeError):
            return None

    def is_fresh(self, payload: Mapping[str, Any], now: dt.datetime) -> bool:
        age = self.age_s(payload, now)
        return age is not None and age <= self.config.stale_after_s

    def check(self, stream: str, payload: Any, now: dt.datetime,
              last_seq: Optional[int] = None) -> GateResult:
        if stream not in STREAMS:
            raise ValueError(f"unknown stream {stream!r}")
        spec = STREAMS[stream]
        if now.tzinfo is None:
            raise ValueError("`now` must be timezone-aware")

        def bad(code: str, msg: str, seq: Optional[int] = None, age: Optional[float] = None) -> GateResult:
            return GateResult(False, code, msg, stream, seq, age)

        if not isinstance(payload, dict):
            return bad(Reason.SCHEMA_INVALID, "payload is not a JSON object")

        producer = payload.get("producer")
        if producer != spec["producer"]:
            return bad(Reason.PRODUCER_MISMATCH,
                       f"expected producer {spec['producer']!r}, got {producer!r}")

        bad_path = _non_finite_path(payload)
        if bad_path:
            return bad(Reason.NON_FINITE_NUMBER, f"non-finite number at {bad_path}")

        errs = self.schema_errors(stream, payload)
        if errs:
            return bad(Reason.SCHEMA_INVALID, "; ".join(errs))

        seq = payload.get("seq") if spec["seq"] else None
        if spec["valid"] and payload.get("valid") is not True:
            return bad(Reason.PAYLOAD_MARKED_INVALID, "producer marked the payload valid=false", seq)

        age = (now - parse_rfc3339(payload["timestamp"])).total_seconds()
        if age > self.config.stale_after_s:
            return bad(Reason.STALE_INPUT,
                       f"age {age:.3f}s exceeds stale_after_s {self.config.stale_after_s}s", seq, age)
        if age < -self.config.future_timestamp_tolerance_s:
            return bad(Reason.FUTURE_TIMESTAMP,
                       f"timestamp is {-age:.3f}s in the future (tolerance "
                       f"{self.config.future_timestamp_tolerance_s}s)", seq, age)

        if spec["seq"] and last_seq is not None and seq <= last_seq:
            return bad(Reason.SEQ_NOT_ADVANCING,
                       f"seq {seq} does not advance past last accepted {last_seq} (repeat or regression)",
                       seq, age)

        return GateResult(True, Reason.INPUT_OK, "accepted", stream, seq, age)
