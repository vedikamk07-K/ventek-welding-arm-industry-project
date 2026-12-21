"""Phase 2: InputGate tests."""

import copy
import math

import pytest

from src.team1_autonomy.config import SupervisorConfig
from src.team1_autonomy.constants import Reason
from src.team1_autonomy.validation import (
    InputGate, STREAMS, format_utc, make_format_checker, parse_rfc3339,
)
from tests.team1 import helpers as h


@pytest.fixture
def gate():
    return InputGate(SupervisorConfig(state_file=None, log_file=None))


def _fresh(stream, now=h.T0, **kw):
    return {
        "scene": lambda: h.scene(now, **kw),
        "trajectory": lambda: h.trajectory(now, **kw),
        "cell_state": lambda: h.cell_state(now, **kw),
        "process_feedback": lambda: h.process_feedback(now, **kw),
        "correction": lambda: h.correction(now, **kw),
    }[stream]()


@pytest.mark.parametrize("stream", sorted(STREAMS))
def test_fresh_valid_payload_accepted(gate, stream):
    res = gate.check(stream, _fresh(stream), h.T0, last_seq=None)
    assert res.ok and res.code == Reason.INPUT_OK, res


@pytest.mark.parametrize("stream", sorted(STREAMS))
def test_wrong_producer_rejected_with_specific_code(gate, stream):
    p = _fresh(stream)
    p["producer"] = "team9"
    res = gate.check(stream, p, h.T0)
    assert not res.ok and res.code == Reason.PRODUCER_MISMATCH


@pytest.mark.parametrize("stream", sorted(STREAMS))
def test_missing_required_field_is_schema_invalid_even_when_valid_true(gate, stream):
    p = _fresh(stream)
    victim = {"scene": "parts", "trajectory": "waypoints", "cell_state": "robot",
              "process_feedback": "anomaly", "correction": "measurement"}[stream]
    del p[victim]
    if "valid" in p:
        assert p["valid"] is True
    res = gate.check(stream, p, h.T0)
    assert not res.ok and res.code == Reason.SCHEMA_INVALID
    assert victim in res.message


def test_non_object_payloads_rejected(gate):
    for junk in (None, [], "x", 5):
        assert gate.check("scene", junk, h.T0).code == Reason.SCHEMA_INVALID


@pytest.mark.parametrize("bad_ts", [
    "not-a-date", "2026-10-25 10:01:05", "2026-10-25T10:01:05", "2026-13-25T10:01:05Z",
    "2026-02-30T10:01:05Z", "20261025T100105Z", "2026-10-25T10:01:05+0530", "",
])
def test_date_time_format_is_really_enforced(gate, bad_ts):
    p = h.cell_state(h.T0)
    p["timestamp"] = bad_ts
    res = gate.check("cell_state", p, h.T0)
    assert not res.ok and res.code == Reason.SCHEMA_INVALID and "timestamp" in res.message


def test_default_jsonschema_checker_does_not_enforce_date_time():
    # Documents the frozen-schema weakness this gate compensates for.
    from jsonschema import FormatChecker
    FormatChecker().check("not-a-date", "date-time")  # no exception == not enforced
    with pytest.raises(Exception):
        make_format_checker().check("not-a-date", "date-time")


def test_rfc3339_variants_parse_and_normalise():
    base = parse_rfc3339("2026-10-25T10:00:00Z")
    assert parse_rfc3339("2026-10-25T15:30:00+05:30") == base
    assert parse_rfc3339("2026-10-25T10:00:00.250Z") == base.replace(microsecond=250000)
    assert format_utc(base) == "2026-10-25T10:00:00.000Z"


def test_nan_and_infinity_rejected(gate):
    p = h.cell_state(h.T0)
    p["robot"]["joint_positions_rad"][0] = math.nan
    assert gate.check("cell_state", p, h.T0).code == Reason.NON_FINITE_NUMBER
    p = h.trajectory(h.T0)
    p["waypoints"][0]["time_from_start_s"] = math.inf
    assert gate.check("trajectory", p, h.T0).code == Reason.NON_FINITE_NUMBER


@pytest.mark.parametrize("stream", ["scene", "cell_state", "process_feedback", "correction"])
def test_valid_false_rejected(gate, stream):
    p = _fresh(stream)
    p["valid"] = False
    res = gate.check(stream, p, h.T0)
    assert not res.ok and res.code == Reason.PAYLOAD_MARKED_INVALID


def test_trajectory_has_no_valid_or_seq_checks(gate):
    p = h.trajectory(h.T0)
    assert "valid" not in p and "seq" not in p
    # even with a last_seq supplied, trajectory is not seq-checked
    assert gate.check("trajectory", p, h.T0, last_seq=999).ok


def test_stale_boundary(gate):
    ok = gate.check("cell_state", h.cell_state(h.T0, age=0.5), h.T0)
    assert ok.ok  # exactly at stale_after_s is accepted
    stale = gate.check("cell_state", h.cell_state(h.T0, age=0.501), h.T0)
    assert not stale.ok and stale.code == Reason.STALE_INPUT and stale.age_s > 0.5


def test_example_files_are_stale_against_real_clock_but_fresh_with_injected_clock(gate):
    raw = h.example("cell_state_ready")  # timestamp 2026-10-25T10:01:05.000Z
    assert gate.check("cell_state", raw, h.at(0)).ok
    assert gate.check("cell_state", raw, h.at(60)).code == Reason.STALE_INPUT


def test_future_timestamp(gate):
    ok = gate.check("cell_state", h.cell_state(h.T0, age=-0.2), h.T0)
    assert ok.ok  # within the 0.2 s tolerance
    res = gate.check("cell_state", h.cell_state(h.T0, age=-0.5), h.T0)
    assert not res.ok and res.code == Reason.FUTURE_TIMESTAMP


def test_seq_must_strictly_advance(gate):
    p = h.cell_state(h.T0, seq=12)
    assert gate.check("cell_state", p, h.T0, last_seq=11).ok
    repeat = gate.check("cell_state", p, h.T0, last_seq=12)
    assert not repeat.ok and repeat.code == Reason.SEQ_NOT_ADVANCING
    regress = gate.check("cell_state", p, h.T0, last_seq=40)
    assert not regress.ok and regress.code == Reason.SEQ_NOT_ADVANCING
    assert gate.check("cell_state", p, h.T0, last_seq=None).ok


def test_gate_does_not_mutate_payload_or_keep_state(gate):
    p = h.scene(h.T0)
    snapshot = copy.deepcopy(p)
    gate.check("scene", p, h.T0, last_seq=0)
    assert p == snapshot
    assert gate.check("scene", p, h.T0, last_seq=0).ok  # same call, same answer


def test_naive_now_and_unknown_stream_raise(gate):
    import datetime as dt
    with pytest.raises(ValueError):
        gate.check("scene", h.scene(h.T0), dt.datetime(2026, 10, 25))
    with pytest.raises(ValueError):
        gate.check("nope", {}, h.T0)


def test_is_fresh_and_age(gate):
    p = h.cell_state(h.T0, age=0.1)
    assert gate.is_fresh(p, h.T0)
    assert not gate.is_fresh(p, h.at(1.0))
    assert gate.age_s({"timestamp": "junk"}, h.T0) is None
