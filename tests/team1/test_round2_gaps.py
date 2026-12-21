"""Round 2, Phase A: tests for branches the baseline suite never reached (A2..A12).

A1 (gate E3 inside _gates) is deliberately NOT here: the chooser rejects an unconfirmed joint in the
same cycle with the same inputs, so that line is unreachable; it is classified in Phase B.

Rules for this file: tests only. No supervisor behaviour is changed to make a test pass. Where a test
has to corrupt internal state to reach a defence-in-depth branch, the corruption is done on the
runtime state, which is exactly the thing those gates exist to distrust.
"""

import copy
import json
import os

import pytest

from src.team1_autonomy.command_tracker import CommandTracker, Outcome, counter_from_id, scan_log_for_counters
from src.team1_autonomy.config import ConfigError, load_config, resolve_path, validate_mapping, DEFAULT_CONFIG_PATH
from src.team1_autonomy.constants import Action, Reason
from src.team1_autonomy.decision_log import DecisionLog
from src.team1_autonomy.sequencer import trajectory_eligibility
from src.team1_autonomy.states import SupervisoryState as S
from src.team1_autonomy.supervisor import DecisionSchemaError, StepInputs, SupervisorStateMachine
from src.team1_autonomy.transitions import TRANSITIONS, hold_row
from src.team1_autonomy.validation import (
    GateResult, InputGate, format_utc, make_format_checker, parse_rfc3339,
)
from tests.team1 import helpers as h
from tests.team1.rig import A, B, C, Rig, cfg

import yaml

MOTION = (Action.EXECUTE_WELD, Action.ROTATE_FIXTURE)


def no_motion(rig):
    assert not [p for p in rig.history if p["action"] in MOTION], "a motion command was emitted"


def last_record(rig):
    return [r for r in rig.sup.log.records if r["kind"] == "decision"][-1]


def gate_result(rig, prefix):
    return [g for g in last_record(rig)["gates"] if g["gate"].startswith(prefix)][0]


# ------------------------------------------------------------------ A2: gate E4 sub-branches
def test_A2b_trajectory_bound_to_a_different_joint_blocks_execute_weld():
    r = Rig()
    r.drive_to_ready([A, B])
    tid = r.sup.rt.plan_cache["A"]["trajectory_id"]
    r.sup.rt.trajectory_bindings[tid] = "B"          # stale / foreign id: the binding no longer says A
    out = r.go()
    assert (out["state"], out["next_state"]) == ("READY", "PAUSED")
    assert out["reason_code"] == Reason.TRAJECTORY_MISMATCH and out["requires_human"] is True
    assert out["action"] == Action.REQUEST_HUMAN
    g = gate_result(r, "E4")
    assert g["ok"] is False and g["code"] == Reason.TRAJECTORY_MISMATCH and "not bound to A" in g["message"]
    no_motion(r)


@pytest.mark.parametrize("mutate,code", [
    (lambda t: t["validation"].update(ik="FAIL"), Reason.IK_VALIDATION_FAILED),
    (lambda t: t["validation"].update(collision="NOT_RUN"), Reason.COLLISION_CHECK_FAILED),
    (lambda t: t.update(waypoints=[]), Reason.EMPTY_WAYPOINTS),
    (lambda t: t.update(status="REJECTED"), Reason.TRAJECTORY_REJECTED),
    (lambda t: t.update(next_action="SOMETHING_ELSE"), Reason.NOT_READY_FOR_SIM),
])
def test_A2c_gate_E4_rechecks_trajectory_eligibility_even_if_the_chooser_were_wrong(monkeypatch, mutate, code):
    """Defence in depth: simulate a chooser bug by corrupting the cached trajectory AFTER the chooser has
    accepted it (on the per-step clone only). Gate E4 must still stop the weld."""
    r = Rig()
    r.drive_to_ready([A])
    original = r.sup._choose

    def chooser_then_corruption(ctx):
        choice = original(ctx)
        mutate(ctx.rt.plan_cache["A"])
        return choice

    monkeypatch.setattr(r.sup, "_choose", chooser_then_corruption)
    out = r.go()
    assert (out["state"], out["next_state"]) == ("READY", "PAUSED")
    assert out["reason_code"] == code and out["action"] == Action.REQUEST_HUMAN
    assert gate_result(r, "E4")["code"] == code and gate_result(r, "E4")["ok"] is False
    no_motion(r)


@pytest.mark.xfail(strict=True, raises=KeyError,
                   reason="LATENT BUG (unreachable today): _ready reads rt.plan_cache[joint] BEFORE it looks at "
                          "the gate failure, so gate E4(a) 'no cached trajectory' would raise KeyError instead "
                          "of pausing. Proposed fix is in the round 2 report; not applied (tests first).")
def test_A2a_no_cached_trajectory_should_pause_with_trajectory_mismatch(monkeypatch):
    r = Rig()
    r.drive_to_ready([A])
    original = r.sup._choose

    def chooser_then_loss(ctx):
        choice = original(ctx)
        del ctx.rt.plan_cache["A"]
        return choice

    monkeypatch.setattr(r.sup, "_choose", chooser_then_loss)
    out = r.go()
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.TRAJECTORY_MISMATCH
    no_motion(r)


# ------------------------------------------------------------------ A3: scene changed after planning
def test_A3_joint_set_changed_while_planning_replans_and_issues_no_motion():
    r = Rig()
    r.go(); r.go(scene=r.scene([A, B]))
    out = r.go(scene=r.scene([A]))                                  # B vanished from the scene
    assert (out["state"], out["next_state"], out["action"]) == ("PLANNING", "REPLANNING", Action.REPLAN)
    assert out["reason_code"] == Reason.SCENE_GEOMETRY_CHANGED
    assert "joint set changed" in last_record(r)["decision"]["reason_text"]
    assert r.sup.rt.plan_cache == {} and r.sup.rt.operator_confirmations == {}
    no_motion(r)


def test_A3_joint_set_changed_while_validating_replans():
    r = Rig()
    d = r.drive_to_validating_or_ready([A, B])
    assert d["next_state"] == "VALIDATING"
    out = r.go(scene=r.scene([A, B, C]))                            # a new joint appeared
    assert (out["state"], out["next_state"]) == ("VALIDATING", "REPLANNING")
    assert out["reason_code"] == Reason.SCENE_GEOMETRY_CHANGED
    no_motion(r)


def test_A3_joint_set_changed_at_ready_is_stopped_by_gate_E4_and_pauses():
    r = Rig()
    r.drive_to_ready([A, B])
    out = r.go(scene=r.scene([A]))                                  # scene replaced: B gone, A still there
    assert (out["state"], out["next_state"]) == ("READY", "PAUSED")
    assert out["reason_code"] == Reason.SCENE_GEOMETRY_CHANGED and out["requires_human"] is True
    assert gate_result(r, "E4")["ok"] is False and "joint set changed" in gate_result(r, "E4")["message"]
    no_motion(r)


def test_A3_without_stored_plan_geometry_no_change_is_reported_and_nothing_can_execute():
    """plan_geometry is None only for a supervisor built mid-job via initial_state (legacy API). The code treats
    that as 'nothing to compare', it does NOT block; what protects the weld is that nothing was planned."""
    r = Rig(supervisor=SupervisorStateMachine(initial_state=S.PLANNING, config=cfg()))
    assert r.sup.rt.plan_geometry is None
    out = r.go(scene=r.scene([A]))
    assert (out["state"], out["next_state"]) == ("PLANNING", "PLANNING")
    assert out["action"] == Action.NO_OP and out["reason_code"] == Reason.AWAITING_TRAJECTORY
    r2 = Rig(supervisor=SupervisorStateMachine(initial_state=S.READY, config=cfg()))
    out = r2.go(scene=r2.scene([A]))
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.ALL_JOINTS_BLOCKED
    no_motion(r)
    no_motion(r2)


# ------------------------------------------------------------------ A4
def test_A4_executing_with_no_pending_command_pauses():
    r = Rig()
    r.drive_to_executing([A])
    r.sup.tracker.pending = None                                    # e.g. lost bookkeeping
    out = r.go()
    assert (out["state"], out["next_state"]) == ("EXECUTING", "PAUSED")
    assert out["reason_code"] == Reason.NO_PENDING_COMMAND_IN_EXECUTING
    assert out["action"] == Action.PAUSE_EXECUTION and out["requires_human"] is True
    assert [p["action"] for p in r.history].count(Action.EXECUTE_WELD) == 1     # only the original one
    assert r.sup.rt.resume_state == S.READY


# ------------------------------------------------------------------ A5: restart paths
def _persisted(tmp_path):
    return cfg(state_file=str(tmp_path / "state.json"), log_file=str(tmp_path / "log.jsonl"))


def test_A5a_restart_while_scanning_with_nothing_pending_stays_scanning(tmp_path):
    conf = _persisted(tmp_path)
    r1 = Rig(supervisor=SupervisorStateMachine(config=conf, clock=lambda: h.T0))
    first = r1.go()
    assert first["action"] == Action.REQUEST_SCAN and r1.sup.tracker.pending is None
    s2 = SupervisorStateMachine(config=conf, clock=lambda: h.T0)
    assert s2.state == S.SCANNING and s2.rt.resume_state is None
    assert s2.recovery_info["why"] == "restarted while scanning; nothing to resume"
    assert s2.recovery_info["load_status"] == "loaded" and s2.recovery_info["pending_command"] is None
    r2 = Rig(supervisor=s2, start=r1.now)
    out = r2.go()                                                    # normal job start, ids keep counting
    assert out["state"] == "SCANNING" and out["action"] == Action.REQUEST_SCAN
    assert int(out["decision_id"].split("_")[1]) > int(first["decision_id"].split("_")[1])


def test_A5b_restart_with_pending_command_that_team2_then_reports_failed(tmp_path):
    conf = _persisted(tmp_path)
    r1 = Rig(supervisor=SupervisorStateMachine(config=conf, clock=lambda: h.T0))
    d = r1.drive_to_executing([A])
    s2 = SupervisorStateMachine(config=conf, clock=lambda: h.T0)
    assert s2.state == S.PAUSED and s2.tracker.pending.decision_id == d["decision_id"]
    r2 = Rig(supervisor=s2, start=r1.now)
    out = r2.go(last_id=d["decision_id"], last_status="failed")
    assert (out["state"], out["next_state"]) == ("PAUSED", "PAUSED")
    assert out["reason_code"] == Reason.PENDING_RESOLVED_AFTER_RESTART and out["requires_human"] is True
    assert "reported failed by Team 2" in out["reason_text"]
    assert s2.tracker.pending is None and s2.rt.welded == []        # a failed weld is never counted as welded
    assert s2.tracker.timeout_count == 0
    no_motion(r2)
    assert r2.go(resume="op1")["next_state"] == "SCANNING"          # the human still decides


def test_A5c_pause_without_a_stored_safe_state_refuses_to_resume():
    s = SupervisorStateMachine(initial_state=S.PAUSED, config=cfg())  # no history, so nothing stored to resume to
    r = Rig(supervisor=s)
    assert s.rt.resume_state is None
    out = r.go(resume="op1")
    assert (out["state"], out["next_state"]) == ("PAUSED", "PAUSED")
    assert out["reason_code"] == Reason.RESUME_BLOCKED and out["requires_human"] is True
    assert "no stored safe state to resume to" in out["reason_text"]
    no_motion(r)


def test_A5c_unreadable_state_file_restarts_paused_and_resume_goes_only_to_scanning(tmp_path):
    conf = _persisted(tmp_path)
    r1 = Rig(supervisor=SupervisorStateMachine(config=conf, clock=lambda: h.T0))
    r1.drive_to_ready([A])
    (tmp_path / "state.json").write_text("{ this is not json", encoding="utf-8")
    s2 = SupervisorStateMachine(config=conf, clock=lambda: h.T0)
    assert s2.state == S.PAUSED and s2.recovery_info["load_status"] == "corrupt"
    assert s2.recovery_info["why"].startswith("state file missing or unreadable")
    assert s2.rt.resume_state == S.SCANNING and s2.rt.welded == [] and s2.rt.plan_cache == {}
    r2 = Rig(supervisor=s2, start=r1.now)
    assert r2.go()["reason_code"] == Reason.AWAITING_HUMAN_RESUME
    out = r2.go(resume="op1")
    assert (out["state"], out["next_state"]) == ("PAUSED", "SCANNING")
    no_motion(r2)


# ------------------------------------------------------------------ A6
def _executing_with_rejected_process_data(config):
    r = Rig(config)
    d = r.drive_to_executing([A])
    stale_pf = r.pf(age=2.0)                                        # arrives too old: the input gate rejects it
    return r, r.go(pf=stale_pf, last_id=d["decision_id"], last_status="in_progress")


def test_A6_rejected_team3_data_pauses_when_the_flag_is_on():
    r, out = _executing_with_rejected_process_data(cfg(pause_on_process_data_degraded=True))
    assert (out["state"], out["next_state"]) == ("EXECUTING", "PAUSED")
    assert out["reason_code"] == Reason.PROCESS_DATA_DEGRADED and out["action"] == Action.PAUSE_EXECUTION
    assert out["requires_human"] is True
    rej = [x for x in r.sup.log.records if x["kind"] == "rejected_input" and x["stream"] == "process_feedback"]
    assert rej and rej[-1]["reason_code"] == Reason.STALE_INPUT


def test_A6_rejected_team3_data_does_not_pause_when_the_flag_is_off():
    r, out = _executing_with_rejected_process_data(cfg(pause_on_process_data_degraded=False))
    assert (out["state"], out["next_state"]) == ("EXECUTING", "EXECUTING")
    assert out["reason_code"] == Reason.WAITING_FOR_COMMAND and out["action"] == Action.NO_OP
    assert any("process_feedback rejected by input gate" in n for n in last_record(r)["notes"])


# ------------------------------------------------------------------ A7: the decision must pass its own schema
def test_A7_step_refuses_to_return_a_decision_that_fails_its_schema(tmp_path, monkeypatch):
    conf = _persisted(tmp_path)
    sup = SupervisorStateMachine(config=conf, clock=lambda: h.T0)
    monkeypatch.setattr("src.team1_autonomy.supervisor.format_utc", lambda moment: "not-a-timestamp")
    with pytest.raises(DecisionSchemaError, match="failed its own schema"):
        sup.step(StepInputs(), h.T0)
    assert sup.state == S.SCANNING and sup.command_counter == 0
    assert sup.log.records == [] and sup.transition_log == []
    assert not os.path.exists(conf.log_file) and not os.path.exists(conf.state_file)   # nothing issued, nothing saved
    assert sup.tracker.pending is None


def test_A7_build_decision_refuses_to_issue_a_decision_that_fails_its_schema(tmp_path, monkeypatch):
    conf = _persisted(tmp_path)
    sup = SupervisorStateMachine(config=conf, clock=lambda: h.T0)
    monkeypatch.setattr("src.team1_autonomy.supervisor.format_utc", lambda moment: "not-a-timestamp")
    with pytest.raises(DecisionSchemaError):
        sup.build_decision(Action.NO_OP, S.SCANNING, "TEST", "must not be issued", {})
    assert sup.state == S.SCANNING and sup.command_counter == 0 and sup.tracker.seq == 0
    assert sup.log.records == [] and sup.transition_log == []
    assert not os.path.exists(conf.log_file) and not os.path.exists(conf.state_file)


# ------------------------------------------------------------------ A8: persistence robustness
def test_A8a_state_file_with_unsupported_version_is_treated_as_corrupt_and_fails_closed(tmp_path):
    """NOTE for the report: the brief says 'fails loudly'. The code does not raise: load() reports 'corrupt' and the
    supervisor restarts PAUSED (requires a human). That is the fail-closed behaviour; it is tested as it is."""
    state = tmp_path / "state.json"
    state.write_text(json.dumps({"version": 999, "counter": 41, "seq": 41, "timeout_count": 1,
                                 "pending": None, "extra": {"state": "EXECUTING"}}), encoding="utf-8")
    t = CommandTracker(str(state), None)
    assert t.load() == "corrupt" and t.load_status == "corrupt"
    assert t.pending is None and t.counter == 0 and t.seq == 0 and t.timeout_count == 0   # nothing trusted from it
    sup = SupervisorStateMachine(config=cfg(state_file=str(state), log_file=str(tmp_path / "log.jsonl")),
                                 clock=lambda: h.T0)
    assert sup.state == S.PAUSED and sup.recovery_info["load_status"] == "corrupt"
    out = Rig(supervisor=sup).go()
    assert out["next_state"] == "PAUSED" and out["requires_human"] is True


def test_A8b_log_reader_skips_corrupt_lines_and_still_finds_the_highest_ids(tmp_path):
    log = tmp_path / "log.jsonl"
    lines = [
        json.dumps({"kind": "decision", "decision": {"decision_id": "cmd_0004", "seq": 4}}),
        "this line is not json at all",
        json.dumps({"kind": "event", "event": "WELD_INTENT_RECORDED"}),
        json.dumps({"kind": "decision", "decision": {"decision_id": "cmd_0009", "seq": 9}}),
        json.dumps([1, 2, 3]),                                                        # valid JSON, wrong shape
        json.dumps({"kind": "decision", "decision": {"decision_id": "weird", "seq": "x"}}),   # no usable ids
        json.dumps({"kind": "decision"}),                                             # decision missing
        "",                                                                           # blank line
        '{"kind": "decision", "decision": {"decision_id": "cmd_00',                    # torn final line
    ]
    log.write_text("\n".join(lines), encoding="utf-8")
    assert scan_log_for_counters(str(log)) == (9, 9)
    records = DecisionLog(str(log)).read_all()
    assert len(records) == 6                                         # 9 lines, 3 unreadable (garbage, blank, torn)
    assert [r["decision"]["decision_id"] for r in records if isinstance(r, dict) and r.get("decision")
            and isinstance(r["decision"], dict)] == ["cmd_0004", "cmd_0009", "weird"]
    t = CommandTracker(str(tmp_path / "missing_state.json"), str(log))
    assert t.load() == "corrupt" and t.counter == 9 and t.seq == 9   # ids proven by the log are never reused


@pytest.mark.xfail(strict=True, raises=AttributeError,
                   reason="BUG FOUND (round 2): scan_log_for_counters assumes rec['decision'] is an object. A valid-JSON "
                          "record whose 'decision' is a string/number raises AttributeError, so SupervisorStateMachine() "
                          "cannot even start after such a log damage. Proposed fix in the report; not applied.")
def test_A8b_a_decision_record_of_the_wrong_type_should_not_stop_recovery(tmp_path):
    """Valid JSON whose 'decision' is not an object (a damaged record, not a torn line)."""
    path = tmp_path / "bad_shape.jsonl"
    path.write_text(
        json.dumps({"kind": "decision", "decision": {"decision_id": "cmd_0003", "seq": 3}}) + "\n"
        + json.dumps({"kind": "decision", "decision": "oops"}) + "\n", encoding="utf-8")
    assert scan_log_for_counters(str(path)) == (3, 3)


def test_A8c_empty_or_missing_logs_give_empty_results(tmp_path):
    assert DecisionLog(None).read_all() == []
    assert DecisionLog(str(tmp_path / "never_written.jsonl")).read_all() == []
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    assert DecisionLog(str(empty)).read_all() == []
    assert scan_log_for_counters(None) == (0, 0)
    assert scan_log_for_counters(str(tmp_path / "nope.jsonl")) == (0, 0)
    assert scan_log_for_counters(str(empty)) == (0, 0)
    assert counter_from_id("") is None and counter_from_id(None) is None and counter_from_id("cmd_0012") == 12


def test_A8_resolve_without_a_pending_command_is_a_no_op():
    assert CommandTracker(None, None).resolve(Outcome.COMPLETED) is None


# ------------------------------------------------------------------ A9: config errors
def _raw():
    with open(DEFAULT_CONFIG_PATH, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@pytest.mark.parametrize("root", [[], "text", 5, None, ["a", "b"]])
def test_A9_non_mapping_root_is_rejected_with_a_clear_message(root):
    with pytest.raises(ConfigError, match="config root must be a mapping"):
        validate_mapping(root)


def test_A9_non_mapping_yaml_file_is_rejected(tmp_path):
    for body in ("- a\n- b\n", "", "just text\n"):
        p = tmp_path / "bad.yaml"
        p.write_text(body, encoding="utf-8")
        with pytest.raises(ConfigError, match="mapping"):
            load_config(str(p))


@pytest.mark.parametrize("key,value,match", [
    ("d_replan_m", -0.002, "d_replan_m must be a number > 0"),
    ("stale_after_s", 0, "stale_after_s must be a number > 0"),
    ("command_timeout_default_s", "sixty", "command_timeout_default_s must be a number > 0"),
    ("future_timestamp_tolerance_s", -0.1, "must be a number >= 0"),
    ("future_timestamp_tolerance_s", "0.2", "must be a number >= 0"),
    ("future_timestamp_tolerance_s", True, "must be a number >= 0"),
    ("min_joint_confidence", 1.5, "min_joint_confidence must be a number in"),
    ("scan_retries", -1, "scan_retries"),
    ("timeouts_before_fault", 0, "timeouts_before_fault"),
    ("pause_on_process_data_degraded", "yes", "pause_on_process_data_degraded"),
])
def test_A9_negative_or_non_numeric_values_are_rejected(key, value, match):
    raw = _raw()
    raw[key] = value
    with pytest.raises(ConfigError, match=match):
        validate_mapping(raw)


def test_A9_null_paths_are_allowed_and_blank_or_non_string_paths_are_not():
    raw = _raw()
    raw["state_file"] = raw["log_file"] = None
    c = validate_mapping(raw)
    assert c.state_file is None and c.log_file is None               # documented: persistence off
    assert resolve_path(None) is None
    assert resolve_path("/abs/x.json") == "/abs/x.json"
    assert resolve_path("rel/x.json", root="/root").endswith("/root/rel/x.json")
    for bad in ("", "   ", 7, ["a"]):
        raw = _raw()
        raw["state_file"] = bad
        with pytest.raises(ConfigError, match="state_file must be a non-empty string"):
            validate_mapping(raw)


# ------------------------------------------------------------------ A10: validation edge cases
UTC = h.UTC


def test_A10_non_string_and_naive_timestamps_are_rejected_not_crashed():
    for bad in (12345, None, 1.5, ["2026-10-25T10:01:05Z"], {}):
        with pytest.raises(ValueError, match="must be a string"):
            parse_rfc3339(bad)
    for naive in ("2026-10-25T10:01:05", "2026-10-25 10:01:05Z", "2026-10-25T10:01:05.5", "10:01:05Z", "", "yesterday"):
        with pytest.raises(ValueError, match="not an RFC 3339"):
            parse_rfc3339(naive)


@pytest.mark.parametrize("ts", ["2026-10-25T10:01:05+24:00", "2026-10-25T10:01:05+05:60", "2026-10-25T10:01:05-00:99"])
def test_A10_bad_utc_offsets_are_rejected(ts):
    with pytest.raises(ValueError, match="bad UTC offset"):
        parse_rfc3339(ts)


def test_A10_bad_calendar_values_are_rejected():
    for ts in ("2026-02-30T00:00:00Z", "2026-13-01T00:00:00Z", "2026-10-25T24:00:00Z", "2026-10-25T10:61:00Z"):
        with pytest.raises(ValueError):
            parse_rfc3339(ts)


def test_A10_leap_second_is_normalised_to_second_59():
    got = parse_rfc3339("2026-12-31T23:59:60Z")
    assert got == h.dt.datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)


def test_A10_microsecond_overflow_is_clamped_not_carried():
    assert parse_rfc3339("2026-10-25T10:01:05.9999999Z").microsecond == 999_999
    assert parse_rfc3339("2026-10-25T10:01:05.99999999999Z").microsecond == 999_999
    assert parse_rfc3339("2026-10-25T10:01:05.123456Z").microsecond == 123_456
    assert parse_rfc3339("2026-10-25T10:01:05Z").microsecond == 0


def test_A10_offsets_are_normalised_to_utc_and_case_is_accepted():
    assert parse_rfc3339("2026-10-25T15:31:05+05:30") == parse_rfc3339("2026-10-25T10:01:05Z")
    assert parse_rfc3339("2026-10-25T05:01:05-05:00") == parse_rfc3339("2026-10-25t10:01:05z")


def test_A10_format_utc_requires_an_aware_datetime_and_converts_to_utc():
    with pytest.raises(ValueError, match="naive"):
        format_utc(h.dt.datetime(2026, 10, 25, 10, 1, 5))
    ist = h.dt.timezone(h.dt.timedelta(hours=5, minutes=30))
    assert format_utc(h.dt.datetime(2026, 10, 25, 15, 31, 5, tzinfo=ist)) == "2026-10-25T10:01:05.000Z"


@pytest.mark.parametrize("ts", [12345, None, "2026-10-25T10:01:05", "2026-10-25T10:01:05+24:00", "garbage", ""])
def test_A10_the_gate_rejects_bad_timestamps_without_crashing(ts):
    gate = InputGate(cfg())
    payload = h.cell_state(h.T0, seq=1)
    payload["timestamp"] = ts
    res = gate.check("cell_state", payload, h.T0)
    assert res.ok is False and res.code == Reason.SCHEMA_INVALID and "timestamp" in res.message


def test_A10_the_gate_accepts_a_leap_second_timestamp_close_to_now():
    gate = InputGate(cfg())
    now = h.dt.datetime(2026, 12, 31, 23, 59, 59, 300_000, tzinfo=UTC)
    payload = h.cell_state(now, seq=1)
    payload["timestamp"] = "2026-12-31T23:59:60Z"
    res = gate.check("cell_state", payload, now)
    assert res.ok is True and 0.29 < res.age_s < 0.31


def test_A10_date_time_checker_leaves_non_strings_to_the_type_check_and_gate_result_logs():
    assert make_format_checker().check(12345, "date-time") is None   # does not raise; type check reports it
    res = GateResult(False, Reason.STALE_INPUT, "old", "cell_state", 3, 0.123456789)
    assert res.as_log() == {"stream": "cell_state", "ok": False, "code": Reason.STALE_INPUT, "message": "old",
                            "seq": 3, "age_s": 0.123457}
    assert GateResult(True, "OK", "", "scene").as_log()["age_s"] is None


# ------------------------------------------------------------------ A11: legacy guards with valid=False
def test_A11_legacy_guards_keep_their_tuple_shape_for_valid_false():
    s = SupervisorStateMachine(config=cfg())
    cell = h.cell_state(h.T0)
    cell["valid"] = False
    res = s.evaluate_cell_readiness(cell)
    assert isinstance(res, tuple) and len(res) == 3
    assert res[0] is False and res[1] == Reason.CELL_STATE_INVALID and isinstance(res[2], str) and res[2]
    assert s.evaluate_cell_readiness({}) [:2] == (False, Reason.CELL_STATE_INVALID)      # missing flag fails closed
    corr = h.correction(h.T0)
    corr["valid"] = False
    res = s.evaluate_correction(corr)
    assert isinstance(res, tuple) and len(res) == 3
    assert res[0] is False and res[1] == Reason.CORRECTION_INVALID and isinstance(res[2], str) and res[2]
    assert s.evaluate_correction({})[:2] == (False, Reason.CORRECTION_INVALID)


def test_A11_trajectory_eligibility_rejects_an_unusable_last_waypoint_time():
    """Reached through the public legacy guard evaluate_trajectory (the input gate's schema already forbids it)."""
    s = SupervisorStateMachine(config=cfg())
    for bad in (None, True, "14.0", float("nan"), float("inf")):
        t = h.trajectory(h.T0)
        t["waypoints"][-1]["time_from_start_s"] = bad
        ok, code, msg = s.evaluate_trajectory(t)
        assert (ok, code) == (False, Reason.EMPTY_WAYPOINTS) and "time_from_start_s" in msg
    t = h.trajectory(h.T0)
    t["waypoints"][-1] = "not a waypoint"
    assert trajectory_eligibility(t, cfg())[:2] == (False, Reason.EMPTY_WAYPOINTS)


# ------------------------------------------------------------------ A12: Team 4 correction, each condition alone
def _ready_with_correction(**kw):
    r = Rig()
    r.drive_to_ready([A])
    return r, r.go(corr=r.corr(traj_id="traj_A", joint_id="A", deviation=(0.0, 0.0005, 0.0), **kw))


@pytest.mark.parametrize("kw,why", [
    (dict(action="REQUEST_PAUSE", within=True), "REQUEST_PAUSE alone"),
    (dict(action="REQUEST_REPLAN", within=True), "REQUEST_REPLAN alone"),
    (dict(action="CORRECT_WITH_REVALIDATION", within=False), "within_limits is False alone"),
    (dict(action="NO_CORRECTION", within=False), "within_limits is False alone (no correction)"),
])
def test_A12_each_condition_alone_blocks_execute_weld_with_advisory_stop(kw, why):
    r, out = _ready_with_correction(**kw)
    assert (out["state"], out["next_state"]) == ("READY", "PAUSED"), why
    assert out["reason_code"] == Reason.ADVISORY_STOP_ACTIVE and out["requires_human"] is True, why
    g = gate_result(r, "E7")
    assert g["ok"] is False and g["code"] == Reason.ADVISORY_STOP_ACTIVE
    no_motion(r)


@pytest.mark.parametrize("kw", [
    dict(action="NO_CORRECTION", within=True),
    dict(action="CORRECT_WITH_REVALIDATION", within=True),
])
def test_A12_control_none_of_the_conditions_does_not_block(kw):
    r, out = _ready_with_correction(**kw)
    assert out["action"] == Action.EXECUTE_WELD and out["next_state"] == "EXECUTING"
    assert gate_result(r, "E7")["ok"] is True


def test_A12_a_stop_request_for_another_trajectory_does_not_block():
    r = Rig()
    r.drive_to_ready([A])
    out = r.go(corr=r.corr(traj_id="traj_OTHER", joint_id="A", action="REQUEST_PAUSE", within=False))
    assert out["action"] == Action.EXECUTE_WELD


# ------------------------------------------------------------------ remaining small branches
def test_state_with_no_hold_row_has_no_hold_row():
    holders = {r.from_state for r in TRANSITIONS if r.kind == "hold"}
    for state in S:
        if state in holders:
            assert hold_row(state).from_state == state and hold_row(state).kind == "hold"
        else:
            assert hold_row(state) is None


def test_legacy_accessors_and_state_setter():
    s = SupervisorStateMachine(config=cfg(), clock=lambda: h.T0)
    assert s.get_timestamp_utc() == "2026-10-25T10:01:05.000Z"
    assert s.next_decision_id() == "cmd_0001" and s.command_counter == 0   # peeking does not consume an id
    assert s.active_joint_id is None and s.active_trajectory_id is None
    s.state = "PAUSED"
    assert s.state == S.PAUSED and s.rt.state == S.PAUSED
    r = Rig()
    r.drive_to_executing([A])
    assert r.sup.active_joint_id == "A" and r.sup.active_trajectory_id == "traj_A"


def test_completion_when_the_joint_has_left_the_scene_still_records_the_weld():
    r = Rig()
    d = r.drive_to_executing([A, B])
    before = r.sup.rt.last_welded_endpoints
    out = r.go(scene=r.scene([B]), last_id=d["decision_id"], last_status="completed")
    assert out["state"] == "EXECUTING" and out["next_state"] == "READY"
    assert r.sup.rt.welded == ["A"] and r.sup.rt.last_welded_endpoints == before  # endpoints unknown: not overwritten


def test_restart_with_a_pending_rotate_fixture_that_completes_marks_nothing_welded(tmp_path):
    from src.team1_autonomy.sequencer import FixtureAngleRequirement
    conf = cfg(state_file=str(tmp_path / "s.json"), log_file=str(tmp_path / "l.jsonl"), fixture_rotation_enabled=True)
    r1 = Rig(supervisor=SupervisorStateMachine(config=conf, clock=lambda: h.T0))
    r1.drive_to_ready([A])
    rot = r1.go(fixture_requirements={"A": FixtureAngleRequirement("A", 0.5)})
    assert rot["action"] == Action.ROTATE_FIXTURE
    s2 = SupervisorStateMachine(config=conf, clock=lambda: h.T0)
    r2 = Rig(supervisor=s2, start=r1.now)
    out = r2.go(last_id=rot["decision_id"], last_status="completed")
    assert out["reason_code"] == Reason.PENDING_RESOLVED_AFTER_RESTART and s2.rt.welded == []
    assert s2.tracker.pending is None
    no_motion(r2)


def test_A9_every_config_field_has_exactly_one_validator():
    """Proves the argument that the fall-through arc after `elif key in _PATHS` in validate_mapping is unreachable."""
    import dataclasses
    from src.team1_autonomy import config as c
    groups = [c._FLOAT_POSITIVE, c._FLOAT_NONNEG, c._INT_MIN1, c._INT_NONNEG, c._BOOLS, c._PATHS,
              {"min_joint_confidence"}, {"allow_not_available_checks"}]
    fields = [f.name for f in dataclasses.fields(c.SupervisorConfig)]
    for name in fields:
        assert sum(name in g for g in groups) == 1, name
    assert set().union(*groups) == set(fields)


def test_apply_runs_every_operation_of_a_decision_in_order():
    """apply() loop: an operation that is not the last one (clear_timeouts followed by another op)."""
    import dataclasses
    r = Rig()
    r.go()                                                           # request_scan
    r.sup.tracker.timeout_count = 1
    d = r.sup.step(StepInputs(cell_state=r.cell()), r.now)
    d = dataclasses.replace(d, ops=(("clear_timeouts",), ("cancel",)))
    r.sup.apply(d)
    assert r.sup.tracker.timeout_count == 0 and r.sup.tracker.pending is None
