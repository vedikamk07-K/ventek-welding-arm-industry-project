"""Phase 6: supervisor core scenarios (N1, N3, F1..F17) plus structural tests.

Every decision produced through Rig.go() is validated against decision.schema.json with a FormatChecker.
"""

import copy
import json

import pytest

from src.team1_autonomy.command_tracker import DuplicateDecisionId
from src.team1_autonomy.constants import Action, Reason
from src.team1_autonomy.sequencer import FixtureAngleRequirement
from src.team1_autonomy.supervisor import (
    IllegalTransition, OperatorInput, StaleDecision, StepInputs, SupervisorStateMachine,
)
from src.team1_autonomy.validation import format_utc, parse_rfc3339
from tests.team1 import helpers as h
from tests.team1.rig import A, B, C, Rig, cfg


def last_record(rig, kind="decision"):
    return [r for r in rig.sup.log.records if r["kind"] == kind][-1]


def weld_ids(rig):
    return [p["target"]["joint_id"] for p in rig.history if p["action"] == Action.EXECUTE_WELD]


# ------------------------------------------------------------------ N1 / N3
def test_N1_multi_joint_non_adjacent_first_ends_in_complete_job():
    r = Rig()
    r.drive_to_ready([A, B, C], durations={"A": 10.0, "B": 11.0, "C": 12.0})
    assert r.last["target"]["joint_id"] == "A"
    order = []
    for _ in range(3):
        d = r.go()
        assert d["action"] == Action.EXECUTE_WELD and d["reason_code"] == Reason.TRAJECTORY_VALIDATED_CELL_READY
        order.append(d["target"]["joint_id"])
        done = r.complete(d)
        if done["action"] == Action.COMPLETE_JOB:
            break
        assert done["next_state"] == "READY" and done["action"] == Action.NO_OP
    assert order == ["A", "C", "B"]          # B is adjacent to A, so C goes second even though it is slower
    assert r.last["action"] == Action.COMPLETE_JOB and r.state == "COMPLETE"
    assert r.last["next_state"] == "COMPLETE"
    chosen = [rec for rec in r.sup.log.records if rec["kind"] == "decision"
              and rec["decision"]["action"] == Action.EXECUTE_WELD]
    assert [c["criterion"] for c in chosen] == ["time", "shared_endpoint", "only_candidate"]
    for rec in chosen:  # reason_text lists every candidate considered
        assert all(f"{j}[" in rec["decision"]["reason_text"] for j in "ABC")


def test_N1_single_joint_sequence_uses_only_legal_transitions():
    r = Rig()
    d = r.drive_to_executing([A])
    r.complete(d)
    states = [(p["state"], p["next_state"]) for p in r.history]
    assert ("SCANNING", "SCANNING") in states and ("SCANNING", "PLANNING") in states
    assert states[-1] == ("EXECUTING", "COMPLETE")
    from src.team1_autonomy.transitions import legal
    for a, b in states:
        assert a == b or legal(a, b)


def test_N3_small_correction_no_state_change_but_logged():
    r = Rig()
    d = r.drive_to_executing([A])
    small = r.corr(action="CORRECT_WITH_REVALIDATION", within=True, deviation=(0.0, 0.0005, -0.0002),
                   traj_id="traj_A", joint_id="A")
    out = r.go(corr=small, last_id=d["decision_id"], last_status="in_progress")
    assert out["state"] == out["next_state"] == "EXECUTING" and out["action"] == Action.NO_OP
    rec = last_record(r)
    assert any(Reason.CORRECTION_BOUNDED in n and "0.5" in n for n in rec["notes"])
    # a correction never turns into a motion command
    assert Action.EXECUTE_WELD not in [p["action"] for p in r.history[-1:]]
    nocorr = r.corr(action="NO_CORRECTION", deviation=(0, 0, 0), traj_id="traj_A", joint_id="A")
    out = r.go(corr=nocorr, last_id=d["decision_id"], last_status="in_progress")
    assert out["next_state"] == "EXECUTING"


# ------------------------------------------------------------------ F1 / F2
def low_scene(r):
    j = copy.deepcopy(A)
    j["confidence"] = 0.40
    return r.scene([j])


def test_F1_low_confidence_three_times_two_retries_then_human_and_paused():
    r = Rig()
    acts = [r.go()["action"]]                               # initial request_scan
    for _ in range(3):
        acts.append(r.go(scene=low_scene(r))["action"])
    assert acts == ["request_scan", "request_scan", "request_scan", "request_human"]
    assert r.state == "PAUSED" and r.last["requires_human"] is True
    assert r.last["reason_code"] == Reason.SCAN_RETRIES_EXHAUSTED
    assert "LOW_GEOMETRY_CONFIDENCE" in r.last["reason_text"]
    assert [p["reason_code"] for p in r.history[1:3]] == [Reason.SCAN_RETRY] * 2
    assert not any(p["action"] in (Action.REQUEST_PLAN, Action.EXECUTE_WELD) for p in r.history)


def test_F1b_a_good_scene_after_a_bad_one_resets_the_counter():
    r = Rig()
    r.go()
    r.go(scene=low_scene(r))
    d = r.go(scene=r.scene([copy.deepcopy(A)]))
    assert d["next_state"] == "PLANNING"
    assert r.sup.rt.scan_attempts == 0


def test_F2_one_blocked_joint_others_welded_human_flagged():
    r = Rig()
    r.go()
    d = r.go(scene=r.scene([A, B]))
    r.confirm("A", "B")
    d = r.go(trajectory=r.traj("traj_A", 10.0))
    assert d["action"] == Action.REQUEST_PLAN and d["target"]["joint_id"] == "B"
    bad = r.traj("traj_B", 10.0, collision="FAIL", ik="PASS")
    bad["status"], bad["next_action"], bad["waypoints"] = "FAILED_VALIDATION", "REJECTED", []
    d = r.go(trajectory=bad)
    assert d["next_state"] == "VALIDATING"                   # A is usable
    assert r.sup.rt.blocked == {"B": Reason.TRAJECTORY_REJECTED}
    r.go()
    d = r.go()
    assert d["action"] == Action.EXECUTE_WELD and d["target"]["joint_id"] == "A"
    d = r.complete(d)
    assert d["next_state"] == "READY"                        # a joint remains (blocked)
    d = r.go()
    assert d["next_state"] == "PAUSED" and d["requires_human"] is True
    assert d["reason_code"] == Reason.ALL_JOINTS_BLOCKED and "B[blocked" in d["reason_text"]
    assert r.sup.rt.welded == ["A"] and "complete_job" not in [p["action"] for p in r.history]


# ------------------------------------------------------------------ F3 / F7 / F16 safety
SAFETY = [
    dict(estop=True), dict(plc_ok=False), dict(robot="fault"), dict(faults=["COLLISION_DETECTED"]),
    dict(estop=True, plc_ok=False, robot="fault", faults=["ESTOP_ACTIVATED_SAFETY_CIRCUIT_TRIPPED"]),
]


@pytest.mark.parametrize("fault", SAFETY)
def test_F3_F7_safety_fault_during_executing_goes_to_fault_with_stop(fault):
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(last_id=d["decision_id"], last_status="in_progress", **fault)
    assert out["next_state"] == "FAULT" and out["action"] == Action.STOP
    assert out["reason_code"] == Reason.SAFETY_FAULT and out["requires_human"] is True
    assert "authoritative" in out["reason_text"]
    assert r.sup.tracker.pending is None


def test_F3_safety_fault_beats_a_failed_command_report():
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(last_id=d["decision_id"], last_status="failed", estop=True, plc_ok=False,
               faults=["ESTOP_ACTIVATED_SAFETY_CIRCUIT_TRIPPED"])
    assert out["next_state"] == "FAULT" and out["action"] == Action.STOP


@pytest.mark.parametrize("where", ["SCANNING", "PLANNING", "VALIDATING", "READY", "EXECUTING", "PAUSED", "REPLANNING"])
def test_F7_estop_in_every_non_terminal_state(where):
    r = Rig()
    if where == "SCANNING":
        r.go()
    elif where == "PLANNING":
        r.go(); r.go(scene=r.scene([A]))
    elif where == "VALIDATING":
        r.drive_to_validating_or_ready([A])
    elif where == "READY":
        r.drive_to_ready([A])
    elif where == "EXECUTING":
        r.drive_to_executing([A])
    elif where == "PAUSED":
        r.go(); [r.go(scene=low_scene(r)) for _ in range(3)]
    elif where == "REPLANNING":
        d = r.drive_to_executing([A])
        r.go(corr=r.corr(action="REQUEST_REPLAN", within=False, deviation=(0, .0035, .0015), traj_id="traj_A", joint_id="A"),
             last_id=d["decision_id"], last_status="in_progress")
    assert r.state == where
    out = r.go(estop=True, plc_ok=False)
    assert out["next_state"] == "FAULT" and out["action"] == Action.STOP
    assert Action.EXECUTE_WELD not in [out["action"]]


def test_F16_fault_cannot_be_left_without_a_human_reset():
    r = Rig()
    r.go(estop=True, plc_ok=False)
    assert r.state == "FAULT"
    for _ in range(25):
        out = r.go()                          # perfectly healthy cell_state every cycle
        assert out["next_state"] == "FAULT" and out["action"] == Action.NO_OP
        assert out["reason_code"] == Reason.FAULT_LATCHED and out["requires_human"] is True
    # reset needs fresh and safe cell state
    out = r.go(reset="op1", cell=False, dt=1.0)            # no fresh cell_state
    assert out["reason_code"] == Reason.RESET_BLOCKED and r.state == "FAULT"
    out = r.go(reset="op1", estop=True)
    assert r.state == "FAULT"
    out = r.go(reset="op1")
    assert out["action"] == Action.REQUEST_SCAN and out["next_state"] == "SCANNING"
    assert out["reason_code"] == Reason.FAULT_RESET_CONFIRMED


def test_F16b_build_decision_cannot_leave_fault_or_skip_states():
    s = SupervisorStateMachine()
    s.build_decision("stop", s.state.__class__.FAULT, "X", "x", {})
    with pytest.raises(IllegalTransition):
        s.build_decision("execute_weld", s.state.__class__.EXECUTING, "X", "x", {})
    assert s.state.value == "FAULT"
    s2 = SupervisorStateMachine()
    with pytest.raises(IllegalTransition):
        s2.build_decision("execute_weld", s2.state.__class__.EXECUTING, "X", "x", {})  # SCANNING -> EXECUTING
    assert s2.state.value == "SCANNING" and s2.command_counter == 0


def test_reset_clears_the_timeout_count_and_plans_but_keeps_welded_record():
    r = Rig()
    d = r.drive_to_executing([A, C], durations={"A": 5, "C": 9})
    r.complete(d)
    r.go(estop=True)
    r.go(reset="op1")
    assert r.sup.rt.welded == ["A"] and r.sup.rt.plan_cache == {} and r.sup.tracker.timeout_count == 0


# ------------------------------------------------------------------ F4 / F13 / F14 inputs
def test_F4_stale_cell_state_in_executing_pauses_and_never_executes_again():
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(cell=False, dt=0.6)
    assert out["next_state"] == "PAUSED" and out["action"] == Action.PAUSE_EXECUTION
    assert out["reason_code"] == Reason.REQUIRED_INPUT_STALE and out["requires_human"] is True
    for _ in range(5):
        r.go(cell=False, dt=0.6)
    assert weld_ids(r) == ["A"]                       # only the original execute_weld
    assert r.sup.tracker.pending is None


def test_F4b_missing_cell_state_never_authorises_execution():
    r = Rig()
    r.go(cell=False)
    r.go(scene=r.scene([A]), cell=False)
    r.confirm("A")
    r.go(trajectory=r.traj("traj_A"), cell=False)
    assert r.go(cell=False)["next_state"] == "READY"              # no hardware involved yet
    out = r.go(cell=False)                                         # no cell_state has EVER arrived
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.REQUIRED_INPUT_MISSING
    assert Action.EXECUTE_WELD not in [p["action"] for p in r.history]


def test_F4c_stale_cell_state_at_ready_blocks_execute():
    r = Rig()
    r.drive_to_ready([A])
    out = r.go(cell=h.stamp(r.cell(), r.now, age=1.0), dt=0.0)
    assert out["next_state"] == "PAUSED" and out["action"] == Action.REQUEST_HUMAN
    assert out["reason_code"] == Reason.INPUT_REJECTED and "STALE_INPUT" in out["reason_text"]


@pytest.mark.parametrize("break_it", ["drop_robot", "bad_timestamp", "nan", "wrong_producer", "valid_false", "future"])
def test_F13_rejected_payload_stops_progression_in_executing_and_is_logged(break_it):
    r = Rig()
    d = r.drive_to_executing([A])
    bad = r.cell(last_id=d["decision_id"], last_status="completed")  # would complete the weld if accepted
    if break_it == "drop_robot":
        del bad["robot"]
    elif break_it == "bad_timestamp":
        bad["timestamp"] = "not-a-date"
    elif break_it == "nan":
        bad["robot"]["joint_positions_rad"][0] = float("nan")
    elif break_it == "wrong_producer":
        bad["producer"] = "team9"
    elif break_it == "valid_false":
        bad["valid"] = False
    elif break_it == "future":
        bad["timestamp"] = format_utc(r.now + h.dt.timedelta(seconds=5))
    if break_it != "valid_false":
        assert bad.get("valid", True) is True
    out = r.go(cell=bad)
    assert out["next_state"] == "PAUSED" and out["action"] == Action.PAUSE_EXECUTION
    assert out["reason_code"] == Reason.INPUT_REJECTED
    rej = last_record(r, "rejected_input")
    assert rej["stream"] == "cell_state" and rej["reason_code"] in (
        Reason.SCHEMA_INVALID, Reason.NON_FINITE_NUMBER, Reason.PRODUCER_MISMATCH,
        Reason.PAYLOAD_MARKED_INVALID, Reason.FUTURE_TIMESTAMP)
    assert r.sup.rt.welded == []                      # the weld was NOT marked complete off a rejected payload


def test_F13b_schema_invalid_scene_counts_as_a_bad_scan_and_never_plans():
    r = Rig()
    r.go()
    bad = r.scene([A])
    del bad["parts"]
    out = r.go(scene=bad)
    assert out["action"] == Action.REQUEST_SCAN and out["next_state"] == "SCANNING"
    assert Reason.SCHEMA_INVALID in out["reason_text"]


def test_F13c_rejected_trajectory_pauses_planning():
    r = Rig()
    r.go(); r.go(scene=r.scene([A]))
    bad = r.traj("traj_A")
    del bad["waypoints"]
    out = r.go(trajectory=bad)
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.INPUT_REJECTED


def test_F14_decision_id_mismatch_is_logged_and_never_completes_the_wrong_command():
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(last_id="cmd_9999", last_status="completed")
    assert out["next_state"] == "EXECUTING" and out["action"] == Action.NO_OP
    assert any(Reason.COMMAND_ID_MISMATCH_LOGGED in n for n in last_record(r)["notes"])
    out = r.go(last_id="cmd_0001", last_status="completed")
    assert out["next_state"] == "EXECUTING" and r.sup.rt.welded == []
    out = r.go(last_id=d["decision_id"], last_status="accepted")
    assert out["next_state"] == "EXECUTING"
    out = r.go(last_id=d["decision_id"], last_status="in_progress")
    assert out["next_state"] == "EXECUTING"
    out = r.go(last_id=d["decision_id"], last_status="completed")
    assert out["next_state"] == "COMPLETE" and r.sup.rt.welded == ["A"]


# ------------------------------------------------------------------ F5 replanning
def replan_corr(r, **kw):
    base = dict(action="REQUEST_REPLAN", within=False, deviation=(0.0, 0.0035, 0.0015), traj_id="traj_A", joint_id="A")
    base.update(kw)
    return r.corr(**base)


def test_F5_deviation_above_limit_replanning_then_planning_then_validating():
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(corr=replan_corr(r), last_id=d["decision_id"], last_status="in_progress")
    assert out["next_state"] == "REPLANNING" and out["action"] == Action.REPLAN
    assert out["reason_code"] == Reason.REPLAN_REQUESTED
    assert r.sup.tracker.pending is None                       # the interrupted command was cancelled
    out = r.go()
    assert (out["state"], out["next_state"], out["action"]) == ("REPLANNING", "PLANNING", Action.REQUEST_PLAN)
    assert out["target"]["joint_id"] == "A"
    out = r.go(trajectory=r.traj("traj_A_rev2", 15.0))
    assert (out["state"], out["next_state"]) == ("PLANNING", "VALIDATING")
    out = r.go()
    assert out["next_state"] == "READY"
    out = r.go()
    assert out["action"] == Action.EXECUTE_WELD and out["target"]["trajectory_ref"] == "traj_A_rev2"
    assert out["decision_id"] != d["decision_id"]


def test_F5b_backstop_replans_even_when_team4_did_not_ask():
    r = Rig()
    d = r.drive_to_executing([A])
    c = r.corr(action="NO_CORRECTION", within=True, deviation=(0.0, 0.003, 0.0), traj_id="traj_A", joint_id="A")
    out = r.go(corr=c, last_id=d["decision_id"], last_status="in_progress")
    assert out["next_state"] == "REPLANNING" and out["reason_code"] == Reason.DEVIATION_ABOVE_REPLAN_LIMIT
    # just under the backstop does nothing
    r2 = Rig()
    d2 = r2.drive_to_executing([A])
    c2 = r2.corr(action="NO_CORRECTION", within=True, deviation=(0.0, 0.0019, 0.0), traj_id="traj_A", joint_id="A")
    assert r2.go(corr=c2, last_id=d2["decision_id"], last_status="in_progress")["next_state"] == "EXECUTING"


@pytest.mark.parametrize("kw", [
    dict(traj_id="traj_OTHER"), dict(revision=2), dict(joint_id="Z"),
])
def test_F5c_correction_for_another_trajectory_revision_or_joint_is_ignored(kw):
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(corr=replan_corr(r, **kw), last_id=d["decision_id"], last_status="in_progress")
    assert out["next_state"] == "EXECUTING"
    assert any(Reason.CORRECTION_MISMATCH in n for n in last_record(r)["notes"])


def test_F5d_stale_or_invalid_correction_is_ignored_and_logged():
    r = Rig()
    d = r.drive_to_executing([A])
    old = h.stamp(replan_corr(r), r.now, age=2.0)
    out = r.go(corr=old, last_id=d["decision_id"], last_status="in_progress", dt=0.0)
    assert out["next_state"] == "EXECUTING"
    assert last_record(r, "rejected_input")["reason_code"] == Reason.STALE_INPUT
    inv = replan_corr(r)
    inv["valid"] = False
    assert r.go(corr=inv, last_id=d["decision_id"], last_status="in_progress")["next_state"] == "EXECUTING"


def test_F5e_request_pause_and_out_of_limits_pause():
    for kw in (dict(action="REQUEST_PAUSE", within=True, deviation=(0, .0005, 0)),
               dict(action="CORRECT_WITH_REVALIDATION", within=False, deviation=(0, .0005, 0))):
        r = Rig()
        d = r.drive_to_executing([A])
        out = r.go(corr=replan_corr(r, **kw), last_id=d["decision_id"], last_status="in_progress")
        assert out["next_state"] == "PAUSED" and out["action"] == Action.PAUSE_EXECUTION
        assert out["requires_human"] is True


def test_F5f_replan_limit_stops_endless_replanning():
    r = Rig(cfg(replans_before_block=1))
    d = r.drive_to_executing([A])
    r.go(corr=replan_corr(r), last_id=d["decision_id"], last_status="in_progress")
    r.go()
    r.go(trajectory=r.traj("t2"))
    r.go()
    d2 = r.go()
    assert d2["action"] == Action.EXECUTE_WELD
    out = r.go(corr=replan_corr(r, traj_id="t2"), last_id=d2["decision_id"], last_status="in_progress")
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.REPLAN_LIMIT_EXCEEDED


def test_replanning_with_nothing_to_plan_pauses():
    r = Rig()
    r.go()
    r.go(scene=r.scene([A]))                                  # PLANNING, awaiting A
    low = copy.deepcopy(A)
    low["confidence"] = 0.2
    out = r.go(scene=r.scene([low]))                          # same geometry -> no replan
    assert out["next_state"] == "PLANNING"
    moved = copy.deepcopy(A)
    moved["start_point_m"] = [0.45, 0.0, 0.8]
    moved["confidence"] = 0.2
    out = r.go(scene=r.scene([moved]))
    assert (out["next_state"], out["reason_code"]) == ("REPLANNING", Reason.SCENE_GEOMETRY_CHANGED)
    out = r.go()
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.NOTHING_TO_REPLAN


def test_scene_geometry_change_in_planning_and_validating_replans():
    r = Rig()
    r.go(); r.go(scene=r.scene([A]))
    moved = copy.deepcopy(A)
    moved["end_point_m"] = [0.55, 0.0, 0.8]                   # 50 mm: > d_replan_m
    out = r.go(scene=r.scene([moved]))
    assert out["state"] == "PLANNING" and out["next_state"] == "REPLANNING" and out["action"] == Action.REPLAN
    assert r.sup.rt.operator_confirmations == {} and r.sup.rt.plan_cache == {}
    out = r.go()
    assert out["next_state"] == "PLANNING" and out["target"]["joint_id"] == "A"
    # noise below d_replan_m does not replan
    r = Rig()
    r.go(); r.go(scene=r.scene([A]))
    jitter = copy.deepcopy(A)
    jitter["end_point_m"] = [0.5005, 0.0, 0.8]
    assert r.go(scene=r.scene([jitter]))["next_state"] == "PLANNING"
    # VALIDATING
    r = Rig()
    d = r.drive_to_validating_or_ready([A])
    assert d["next_state"] == "VALIDATING"
    out = r.go(scene=r.scene([moved]))
    assert out["state"] == "VALIDATING" and out["next_state"] == "REPLANNING"


# ------------------------------------------------------------------ F6 / F8 command lifecycle
def test_F6_two_consecutive_timeouts_pause_then_fault():
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(last_id=d["decision_id"], last_status="timed_out")
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.COMMAND_TIMEOUT_PAUSE
    assert r.sup.tracker.timeout_count == 1
    out = r.go(resume="op1")
    assert out["next_state"] == "READY" and out["action"] == Action.RESUME
    d2 = r.go()
    assert d2["action"] == Action.EXECUTE_WELD and d2["decision_id"] != d["decision_id"]
    out = r.go(last_id=d2["decision_id"], last_status="timed_out")
    assert out["next_state"] == "FAULT" and out["action"] == Action.STOP
    assert out["reason_code"] == Reason.COMMAND_TIMEOUT_FAULT


def test_F6b_elapsed_beyond_timeout_s_counts_as_a_timeout():
    r = Rig()
    d = r.drive_to_executing([A])
    assert d["timeout_s"] == 60.0
    out = r.go(last_id=d["decision_id"], last_status="in_progress", dt=59.0)
    assert out["next_state"] == "EXECUTING"
    out = r.go(last_id=d["decision_id"], last_status="in_progress", dt=2.0)
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.COMMAND_TIMEOUT_PAUSE


def test_F6c_completion_between_timeouts_resets_the_consecutive_count():
    r = Rig(cfg(timeouts_before_fault=2))
    d = r.drive_to_executing([A, C], durations={"A": 5, "C": 9})
    r.go(last_id=d["decision_id"], last_status="timed_out")       # timeout 1 -> PAUSED
    r.go(resume="op1")
    d = r.go()
    assert r.sup.tracker.timeout_count == 1
    out = r.complete(d)
    assert out["next_state"] == "READY" and r.sup.tracker.timeout_count == 0


def test_F8_command_failed_pauses():
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(last_id=d["decision_id"], last_status="failed")
    assert out["next_state"] == "PAUSED" and out["action"] == Action.PAUSE_EXECUTION
    assert out["reason_code"] == Reason.COMMAND_FAILED_PAUSE and out["requires_human"] is True
    assert r.sup.rt.welded == [] and r.sup.tracker.pending is None


def test_resume_needs_explicit_human_input_and_fresh_cell_state():
    r = Rig()
    d = r.drive_to_executing([A])
    r.go(last_id=d["decision_id"], last_status="failed")
    for _ in range(10):
        out = r.go()
        assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.AWAITING_HUMAN_RESUME
    out = r.go(resume="op1", cell=False, dt=1.0)               # cell_state has gone stale
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.RESUME_BLOCKED
    out = r.go(resume="op1")
    assert out["state"] == "PAUSED" and out["next_state"] == "READY"        # EXECUTING resumes to READY, not EXECUTING
    out = r.go()
    assert out["action"] == Action.EXECUTE_WELD                               # re-gated, new command id


# ------------------------------------------------------------------ F9 duplicates and restart
def test_F9_applying_a_decision_twice_never_reuses_an_id():
    r = Rig()
    r.go()
    d = r.decisions[-1]
    with pytest.raises((StaleDecision, DuplicateDecisionId)):
        r.sup.apply(d)
    ids = [p["decision_id"] for p in r.history]
    assert len(ids) == len(set(ids)) == r.sup.command_counter


def test_F9_stale_decision_after_an_operator_event_is_refused():
    r = Rig()
    r.go(); r.go(scene=r.scene([A]))
    pending = r.sup.step(StepInputs(cell_state=r.cell()), r.now)
    r.confirm("A")                                          # state changed outside step()
    with pytest.raises(StaleDecision):
        r.sup.apply(pending)


def test_F9_restart_recovery_never_replays_and_never_reuses_ids(tmp_path):
    conf = cfg(state_file=str(tmp_path / "state.json"), log_file=str(tmp_path / "log.jsonl"))
    clock = lambda: h.T0  # noqa: E731
    r1 = Rig(supervisor=SupervisorStateMachine(config=conf, clock=clock))
    d = r1.drive_to_executing([A])
    pending_id, counter_before = d["decision_id"], r1.sup.command_counter

    s2 = SupervisorStateMachine(config=conf, clock=clock)           # "restart"
    assert s2.state.value == "PAUSED" and s2.rt.resume_state.value == "SCANNING"
    assert s2.tracker.pending.decision_id == pending_id
    assert s2.command_counter == counter_before
    assert s2.recovery_info["why"].startswith("restart during an active job")
    r2 = Rig(supervisor=s2, start=r1.now)
    # Team 2 still reports the command as in progress: resume is blocked, nothing is replayed
    out = r2.go(last_id=pending_id, last_status="in_progress", resume="op1")
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.RESUME_BLOCKED
    # Team 2 reports completed: the weld is recorded, still never re-sent
    out = r2.go(last_id=pending_id, last_status="completed")
    assert out["reason_code"] == Reason.PENDING_RESOLVED_AFTER_RESTART and s2.rt.welded == ["A"]
    out = r2.go(resume="op1")
    assert out["state"] == "PAUSED" and out["next_state"] == "SCANNING"
    assert Action.EXECUTE_WELD not in [p["action"] for p in r2.history]
    log_ids = [rec["decision"]["decision_id"] for rec in s2.log.read_all() if rec["kind"] == "decision"]
    assert len(log_ids) == len(set(log_ids))
    assert int(log_ids[-1].split("_")[1]) > counter_before


def test_F9b_restart_with_unconfirmed_pending_is_cancelled_not_replayed(tmp_path):
    conf = cfg(state_file=str(tmp_path / "state.json"), log_file=str(tmp_path / "log.jsonl"))
    r1 = Rig(supervisor=SupervisorStateMachine(config=conf, clock=lambda: h.T0))
    d = r1.drive_to_executing([A])
    s2 = SupervisorStateMachine(config=conf, clock=lambda: h.T0)
    r2 = Rig(supervisor=s2, start=r1.now)
    out = r2.go(last_id="cmd_0001", last_status="completed", dt=61.0)          # nothing about our command, timeout passed
    assert out["reason_code"] == Reason.PENDING_RESOLVED_AFTER_RESTART and s2.tracker.pending is None
    assert s2.rt.welded == [] and s2.tracker.timeout_count == 0


def test_F9c_fault_and_complete_survive_a_restart(tmp_path):
    conf = cfg(state_file=str(tmp_path / "s.json"), log_file=str(tmp_path / "l.jsonl"))
    r1 = Rig(supervisor=SupervisorStateMachine(config=conf, clock=lambda: h.T0))
    r1.go(estop=True)
    assert SupervisorStateMachine(config=conf, clock=lambda: h.T0).state.value == "FAULT"


def test_F9d_missing_state_file_with_a_log_fails_closed(tmp_path):
    conf = cfg(state_file=str(tmp_path / "s.json"), log_file=str(tmp_path / "l.jsonl"))
    r1 = Rig(supervisor=SupervisorStateMachine(config=conf, clock=lambda: h.T0))
    r1.go(); r1.go()
    (tmp_path / "s.json").unlink()
    s2 = SupervisorStateMachine(config=conf, clock=lambda: h.T0)
    assert s2.state.value == "PAUSED" and s2.command_counter == 2    # counter proven by the log


# ------------------------------------------------------------------ F10 / F11 / F12 / F15 gates
@pytest.mark.parametrize("kw,code", [
    (dict(clamps="unlocked"), Reason.CLAMPS_NOT_LOCKED),
    (dict(clamps="error"), Reason.CLAMPS_NOT_LOCKED),
    (dict(fixture="unlocked"), Reason.FIXTURE_NOT_LOCKED),
    (dict(fixture="moving"), Reason.FIXTURE_NOT_LOCKED),
    (dict(robot="moving"), Reason.ROBOT_NOT_IDLE),
    (dict(robot="welding"), Reason.ROBOT_NOT_IDLE),
    (dict(robot="paused"), Reason.ROBOT_NOT_IDLE),
    (dict(robot="homing"), Reason.ROBOT_NOT_IDLE),
])
def test_F10_cell_not_ready_at_ready_blocks_execute_weld(kw, code):
    r = Rig()
    r.drive_to_ready([A])
    out = r.go(**kw)
    assert out["next_state"] == "PAUSED" and out["action"] == Action.REQUEST_HUMAN
    assert out["reason_code"] == code and out["requires_human"] is True
    gates = last_record(r)["gates"]
    assert [g["ok"] for g in gates if g["gate"].startswith("E5")] == [False]
    assert Action.EXECUTE_WELD not in [p["action"] for p in r.history]


def test_F10b_ready_robot_state_is_not_accepted_by_the_guard():
    s = SupervisorStateMachine()
    cell = h.cell_state(h.T0)
    cell["robot"]["robot_state"] = "ready"                    # not in the schema enum
    ok, code, _ = s.evaluate_cell_readiness(cell)
    assert (ok, code) == (False, Reason.ROBOT_NOT_IDLE)


def test_F11_unconfirmed_weld_intent_pauses_for_a_human_then_proceeds_once_confirmed():
    r = Rig()
    d = r.drive_to_validating_or_ready([A], confirm=False)
    assert d["next_state"] == "VALIDATING"
    out = r.go()
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.WELD_INTENT_UNCONFIRMED
    assert out["requires_human"] is True and Action.EXECUTE_WELD not in [p["action"] for p in r.history]
    r.confirm("A", operator="alice")
    ev = [x for x in r.sup.log.records if x["kind"] == "event" and x["event"] == Reason.WELD_INTENT_RECORDED][-1]
    assert ev["joint_id"] == "A" and ev["operator_id"] == "alice"
    out = r.go(resume="alice")
    assert out["next_state"] == "VALIDATING"
    assert r.go()["next_state"] == "READY"
    assert r.go()["action"] == Action.EXECUTE_WELD


def test_F11b_scene_flag_counts_as_confirmation_and_config_can_disable_the_gate():
    r = Rig()
    a = copy.deepcopy(A)
    a["weld_intent_confirmed"], a["status"] = True, "CONFIRMED"
    r.drive_to_ready([a], confirm=False)
    assert r.go()["action"] == Action.EXECUTE_WELD
    r = Rig(cfg(require_weld_intent_confirmed=False))
    r.drive_to_ready([A], confirm=False)
    assert r.go()["action"] == Action.EXECUTE_WELD


def test_F11c_intent_confirmation_validates_its_arguments():
    r = Rig()
    r.go(); r.go(scene=r.scene([A]))
    with pytest.raises(ValueError):
        r.sup.confirm_weld_intent("nope", "op")
    with pytest.raises(ValueError):
        r.sup.confirm_weld_intent("A", " ")
    with pytest.raises(ValueError):
        r.sup.confirm_weld_intent("", "op")
    with pytest.raises(ValueError):
        SupervisorStateMachine().confirm_weld_intent("A", "op")     # no scene yet


def test_F11d_blocked_gate_E3_is_reached_even_if_confirmation_is_lost():
    r = Rig()
    r.drive_to_ready([A])
    r.sup.rt.operator_confirmations.clear()
    out = r.go()
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.WELD_INTENT_UNCONFIRMED


def test_F12_unverified_calibration_blocks_planning_and_execution():
    r = Rig()
    r.go()
    out = r.go(scene=r.scene([A], calibration="UNVERIFIED"))
    assert out["action"] == Action.REQUEST_SCAN and "CALIBRATION_UNVERIFIED" in out["reason_text"]
    # calibration drops after planning: gate E1 at READY
    r2 = Rig()
    r2.drive_to_ready([A])
    out = r2.go(scene=r2.scene([copy.deepcopy(A)], calibration="CALIBRATING"))
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.CALIBRATION_UNVERIFIED
    assert Action.EXECUTE_WELD not in [p["action"] for p in r2.history]


@pytest.mark.parametrize("val", [
    dict(ik="FAIL"), dict(ik="NOT_RUN"), dict(joint_limits="FAIL"), dict(collision="FAIL"),
    dict(collision="NOT_RUN"), dict(velocity_acceleration="NOT_RUN"), dict(velocity_acceleration="FAIL"),
    dict(torque="FAIL"), dict(singularity="NOT_RUN"), dict(ik="NOT_AVAILABLE"),
])
def test_F15_trajectory_with_fail_or_not_run_never_executes(val):
    r = Rig()
    r.go(); r.go(scene=r.scene([A]))
    r.confirm("A")
    out = r.go(trajectory=r.traj("traj_A", **val))
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.ALL_JOINTS_BLOCKED
    assert r.sup.rt.blocked["A"].endswith("FAILED")
    assert Action.EXECUTE_WELD not in [p["action"] for p in r.history]


def test_F15b_not_available_singularity_and_torque_are_accepted_by_default():
    r = Rig()
    r.drive_to_ready([A], singularity="NOT_AVAILABLE", torque="NOT_AVAILABLE")
    assert r.go()["action"] == Action.EXECUTE_WELD
    r = Rig(cfg(allow_not_available_checks=()))
    r.go(); r.go(scene=r.scene([A]))
    out = r.go(trajectory=r.traj("traj_A", singularity="NOT_AVAILABLE"))
    assert out["next_state"] == "PAUSED"


def test_trajectory_id_reuse_unsolicited_and_empty_waypoints():
    r = Rig()
    r.go(); r.go(scene=r.scene([A, C]))
    r.confirm("A", "C")
    d = r.go(trajectory=r.traj("traj_X"))
    assert d["target"]["joint_id"] == "C"
    out = r.go(trajectory=r.traj("traj_X"))                   # same id again: ignored, not a plan for C
    assert out["next_state"] == "PLANNING" and out["action"] == Action.NO_OP
    assert any(Reason.TRAJECTORY_ID_REUSED in n for n in last_record(r)["notes"])
    assert "C" not in r.sup.rt.plan_cache
    out = r.go(trajectory=r.traj("traj_Y"))
    assert out["next_state"] == "VALIDATING"
    # unsolicited trajectory while nothing is outstanding
    out = r.go(trajectory=r.traj("traj_Z"))
    assert out["next_state"] == "READY"                       # VALIDATING handled first; trajectory ignored


def test_unsolicited_trajectory_in_planning_after_all_planned_is_ignored():
    r = Rig()
    r.go(); r.go(scene=r.scene([A]))
    r.go(cell=False)  # hold
    assert r.state == "PLANNING"
    t = r.traj("traj_A", 10.0, collision="FAIL")
    t["status"], t["next_action"], t["waypoints"] = "FAILED_VALIDATION", "REJECTED", []
    out = r.go(trajectory=t, cell=r.cell())
    assert out["next_state"] == "PAUSED"


def test_request_timeouts_pause_scanning_and_planning():
    r = Rig(cfg(request_timeout_s=1.0))
    r.go()
    assert r.go(dt=0.5)["reason_code"] == Reason.AWAITING_SCENE
    out = r.go(dt=0.6)
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.REQUEST_TIMEOUT
    r = Rig(cfg(request_timeout_s=1.0))
    r.go(); r.go(scene=r.scene([A]))
    assert r.go(dt=0.5)["reason_code"] == Reason.AWAITING_TRAJECTORY
    out = r.go(dt=0.6)
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.REQUEST_TIMEOUT
    out = r.go(resume="op1")
    assert out["state"] == "PAUSED" and out["next_state"] == "PLANNING"


def test_ready_to_complete_when_remaining_joints_are_dismissed_by_team5():
    r = Rig()
    d = r.drive_to_executing([A, C], durations={"A": 5, "C": 9})
    r.complete(d)
    rejected_c = copy.deepcopy(C)
    rejected_c["status"] = "REJECTED"
    done = copy.deepcopy(A)
    out = r.go(scene=r.scene([done, rejected_c]))
    assert out["state"] == "READY" and out["next_state"] == "COMPLETE" and out["action"] == Action.COMPLETE_JOB


@pytest.mark.parametrize("pause_from", ["SCANNING", "PLANNING", "VALIDATING", "READY", "REPLANNING"])
def test_resume_goes_back_to_the_stored_previous_state(pause_from):
    r = Rig(cfg(request_timeout_s=1.0))
    if pause_from == "SCANNING":
        r.go(); r.go(dt=2.0)
    elif pause_from == "PLANNING":
        r.go(); r.go(scene=r.scene([A])); r.go(dt=2.0)
    elif pause_from == "VALIDATING":
        r.drive_to_validating_or_ready([A], confirm=False); r.go()
    elif pause_from == "READY":
        r.drive_to_ready([A]); r.go(clamps="unlocked")
    elif pause_from == "REPLANNING":
        r.go(); r.go(scene=r.scene([A]))
        moved = copy.deepcopy(A)
        moved["start_point_m"], moved["confidence"] = [0.45, 0.0, 0.8], 0.2
        r.go(scene=r.scene([moved])); r.go()
    assert r.state == "PAUSED" and r.sup.rt.resume_state.value == pause_from
    out = r.go(resume="op1", clamps="locked")
    assert out["state"] == "PAUSED" and out["next_state"] == pause_from and out["action"] == Action.RESUME


# ------------------------------------------------------------------ E6 / E7 and Team 3 advisory (F17)
def test_E6_pending_command_blocks_execution():
    r = Rig()
    r.drive_to_ready([A])
    r.sup.tracker.register("cmd_0099", "execute_weld", "A", "traj_A", r.now, 60.0)
    out = r.go()
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.PENDING_COMMAND_UNRESOLVED


def test_E7_active_team4_or_team3_stop_blocks_execution():
    r = Rig()
    r.drive_to_ready([A])
    out = r.go(corr=r.corr(action="REQUEST_PAUSE", within=True, traj_id="traj_A", joint_id="A"))
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.ADVISORY_STOP_ACTIVE
    r = Rig()
    r.drive_to_ready([A])
    out = r.go(pf=r.pf(anomaly="ANOMALY", alert=True))
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.ADVISORY_STOP_ACTIVE
    r = Rig(cfg(anomaly_pause_enabled=False))
    r.drive_to_ready([A])
    assert r.go(pf=r.pf(anomaly="ANOMALY", alert=True))["action"] == Action.EXECUTE_WELD
    # a stale or unrelated advisory message is not a stop reason
    r = Rig()
    r.drive_to_ready([A])
    other = r.corr(action="REQUEST_PAUSE", within=False, traj_id="traj_OTHER", joint_id="A")
    assert r.go(corr=other)["action"] == Action.EXECUTE_WELD


def test_F17_process_feedback_not_available_is_logged_and_never_treated_as_normal():
    r = Rig()
    d = r.drive_to_executing([A])
    na = h.stamp(h.example("process_feedback_unavailable"), r.now)
    na["seq"] = 7
    out = r.go(pf=na, last_id=d["decision_id"], last_status="in_progress")
    assert out["next_state"] == "EXECUTING"                    # advisory is not gated on
    rec = last_record(r)
    assert rec["advisory"]["process"] == "NOT_AVAILABLE"
    assert any("NOT_AVAILABLE" in n and "never treated as good quality" in n for n in rec["notes"])
    # absent process_feedback is also unknown, not "OK"
    r2 = Rig()
    d2 = r2.drive_to_executing([A])
    r2.go(last_id=d2["decision_id"], last_status="in_progress")
    assert last_record(r2)["advisory"]["process"] == "NOT_AVAILABLE"
    blob = json.dumps([x for x in r2.sup.log.records if x["kind"] == "decision"])
    assert '"process":"OK"' not in blob.replace(" ", "")


@pytest.mark.parametrize("quality,flag,pauses", [
    ("STALE", False, False), ("INVALID", False, False), ("DEGRADED", False, False),
    ("STALE", True, True), ("INVALID", True, True), ("DEGRADED", True, True), ("OK", True, False),
])
def test_process_data_degraded_policy(quality, flag, pauses):
    r = Rig(cfg(pause_on_process_data_degraded=flag))
    d = r.drive_to_executing([A])
    out = r.go(pf=r.pf(quality=quality, anomaly="ANOMALY", alert=True), last_id=d["decision_id"], last_status="in_progress")
    if quality in ("STALE", "INVALID", "DEGRADED"):
        assert (out["next_state"] == "PAUSED") is pauses        # degraded data: advisory ignored, anomaly not acted on
    else:
        assert out["next_state"] == "PAUSED"                     # healthy data + alert => pause
    if out["next_state"] == "PAUSED":
        assert out["requires_human"] is True


def test_anomaly_alert_pauses_with_human_unless_disabled_and_alert_false_is_logged_only():
    r = Rig()
    d = r.drive_to_executing([A])
    out = r.go(pf=r.pf(anomaly="ANOMALY", alert=True), last_id=d["decision_id"], last_status="in_progress")
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.PROCESS_ANOMALY_ALERT
    assert out["requires_human"] is True and out["action"] == Action.PAUSE_EXECUTION
    r = Rig(cfg(anomaly_pause_enabled=False))
    d = r.drive_to_executing([A])
    assert r.go(pf=r.pf(anomaly="ANOMALY", alert=True), last_id=d["decision_id"], last_status="in_progress")["next_state"] == "EXECUTING"
    r = Rig()
    d = r.drive_to_executing([A])
    assert r.go(pf=r.pf(anomaly="ANOMALY", alert=False), last_id=d["decision_id"], last_status="in_progress")["next_state"] == "EXECUTING"


# ------------------------------------------------------------------ rotate path (flag)
def test_rotate_fixture_only_behind_flag_and_completion_does_not_mark_welded():
    req = {"A": FixtureAngleRequirement("A", 0.5)}
    r = Rig()                                                  # flag off
    r.drive_to_ready([A])
    out = r.go(fixture_requirements=req)
    assert out["action"] == Action.EXECUTE_WELD and out["target"]["fixture_angle_rad"] is None
    r = Rig(cfg(fixture_rotation_enabled=True))
    r.drive_to_ready([A])
    out = r.go(fixture_requirements=req)
    assert out["action"] == Action.ROTATE_FIXTURE and out["target"]["fixture_angle_rad"] == 0.5
    assert out["reason_code"] == Reason.FIXTURE_ROTATION_REQUIRED
    out = r.complete(out, angle=0.5)
    assert out["next_state"] == "READY" and r.sup.rt.welded == []
    out = r.go(fixture_requirements=req, angle=0.5)
    assert out["action"] == Action.EXECUTE_WELD


# ------------------------------------------------------------------ structure: purity, schema, logging
def test_step_is_pure_and_deterministic():
    r = Rig()
    r.go(); r.go(scene=r.scene([A]))
    inputs = StepInputs(trajectory=r.traj("traj_A"), cell_state=r.cell())
    before = (copy.deepcopy(r.sup.rt), r.sup.tracker.to_dict(), len(r.sup.log.records), r.sup.transition_log[:])
    d1 = r.sup.step(inputs, r.now)
    d2 = r.sup.step(inputs, r.now)
    after = (r.sup.rt, r.sup.tracker.to_dict(), len(r.sup.log.records), r.sup.transition_log)
    assert before[0] == after[0] and before[1:] == (after[1], after[2], after[3])
    assert d1.to_json() == d2.to_json()
    assert r.sup.state.value == "PLANNING"


def test_step_never_reads_the_wall_clock():
    def boom():
        raise AssertionError("wall clock read inside step()")
    s = SupervisorStateMachine(clock=boom)
    r = Rig(supervisor=s)
    for _ in range(3):
        r.go()
    r.go(scene=r.scene([A]))
    assert r.state == "PLANNING"


def test_step_rejects_naive_now():
    with pytest.raises(ValueError):
        SupervisorStateMachine().step(StepInputs(), h.dt.datetime(2026, 1, 1))


def test_inputs_used_has_only_real_fields_and_no_confidence_is_emitted():
    allowed = {"scene_seq", "trajectory_id", "cell_state_seq", "process_feedback_seq", "correction_seq"}
    r = Rig()
    d = r.drive_to_executing([A])
    r.go(pf=r.pf(), corr=r.corr(action="NO_CORRECTION", deviation=(0, 0, 0), traj_id="traj_A", joint_id="A"),
         last_id=d["decision_id"], last_status="in_progress")
    r.complete(d)
    for p in r.history:
        assert set(p["inputs_used"]) <= allowed, p["inputs_used"]
        assert "confidence" not in p and "trajectory_seq" not in p["inputs_used"]
    assert "scene_seq" not in r.history[0]["inputs_used"]       # nothing absent is invented
    exe = [p for p in r.history if p["action"] == Action.EXECUTE_WELD][0]
    assert set(exe["inputs_used"]) == {"scene_seq", "trajectory_id", "cell_state_seq"}


def test_timestamps_come_from_the_injected_clock():
    r = Rig()
    p = r.go()
    assert p["timestamp"] == format_utc(r.now)
    assert p["timestamp"].startswith("2026-10-25T10:01:05")


def test_log_records_every_decision_and_every_rejected_input_with_context():
    r = Rig()
    r.go()
    bad = r.scene([A], valid=False)
    r.go(scene=bad)
    recs = r.sup.log.records
    kinds = [x["kind"] for x in recs]
    assert kinds.count("decision") == len(r.history) == 2
    rej = [x for x in recs if x["kind"] == "rejected_input"]
    assert len(rej) == 1 and rej[0]["reason_code"] == Reason.PAYLOAD_MARKED_INVALID and rej[0]["stream"] == "scene"
    dec = recs[-1]
    assert dec["thresholds"]["scan_retries"] == 2 and "state_file" not in dec["thresholds"]
    assert dec["transition_id"].startswith("T") and "advisory" in dec and "candidates" in dec


def test_log_has_candidates_and_criterion_for_chooser_decisions():
    r = Rig()
    r.drive_to_ready([A, C], durations={"A": 5, "C": 3})
    rec = [x for x in r.sup.log.records if x["kind"] == "decision" and x["decision"]["next_state"] == "READY"][-1]
    assert {c["joint_id"] for c in rec["candidates"]} == {"A", "C"} and rec["criterion"] == "time"


def test_jsonl_log_is_written_and_parseable(tmp_path):
    conf = cfg(state_file=str(tmp_path / "s.json"), log_file=str(tmp_path / "l.jsonl"))
    r = Rig(supervisor=SupervisorStateMachine(config=conf, clock=lambda: h.T0))
    r.go(); r.go(scene=r.scene([A], valid=False))
    lines = (tmp_path / "l.jsonl").read_text().splitlines()
    parsed = [json.loads(x) for x in lines]
    assert [p["kind"] for p in parsed] == ["decision", "rejected_input", "decision"]
    assert all(line == json.dumps(json.loads(line), sort_keys=True, separators=(",", ":")) for line in lines)


# ------------------------------------------------------------------ hardened legacy guards
def test_evaluate_scene_looks_at_every_joint_not_just_the_first():
    s = SupervisorStateMachine()
    sc = h.scene(h.T0, joints=[h.joint("low", confidence=0.2), h.joint("good", confidence=0.9)])
    assert s.evaluate_scene(sc)[:2] == (True, Reason.SCENE_VALIDATED)
    sc = h.scene(h.T0, joints=[h.joint("bad", valid=False), h.joint("rej", status="REJECTED")])
    assert s.evaluate_scene(sc)[:2] == (False, Reason.NO_ELIGIBLE_JOINTS)
    sc = h.scene(h.T0, joints=[h.joint("a", confidence=0.59), h.joint("b", confidence=0.1)])
    assert s.evaluate_scene(sc)[:2] == (False, Reason.LOW_GEOMETRY_CONFIDENCE)


def test_evaluate_trajectory_checks_every_validation_and_waypoints():
    s = SupervisorStateMachine()
    assert s.evaluate_trajectory(h.trajectory(h.T0))[:2] == (True, Reason.TRAJECTORY_VALIDATED)
    assert s.evaluate_trajectory(h.trajectory(h.T0, joint_limits="FAIL"))[1] == Reason.JOINT_LIMITS_CHECK_FAILED
    assert s.evaluate_trajectory(h.trajectory(h.T0, velocity_acceleration="FAIL"))[1] == Reason.VELOCITY_ACCEL_CHECK_FAILED
    t = h.trajectory(h.T0)
    t["waypoints"] = []
    assert s.evaluate_trajectory(t)[1] == Reason.EMPTY_WAYPOINTS


def test_evaluate_acknowledgement_does_not_treat_timed_out_as_in_progress():
    s = SupervisorStateMachine()
    cell = h.cell_state(h.T0, last_id="cmd_0005", last_status="timed_out")
    assert s.evaluate_acknowledgement(cell, "cmd_0005")[:2] == (False, Reason.COMMAND_TIMED_OUT)
    cell["last_command"]["status"] = "accepted"
    assert s.evaluate_acknowledgement(cell, "cmd_0005")[1] == Reason.COMMAND_IN_PROGRESS
    cell["last_command"]["status"] = "???"
    assert s.evaluate_acknowledgement(cell, "cmd_0005")[1] == Reason.COMMAND_STATUS_UNKNOWN
    cell["last_command"]["status"] = "failed"
    assert s.evaluate_acknowledgement(cell, "cmd_0005")[1] == Reason.COMMAND_EXECUTION_FAILED


def test_evaluate_cell_readiness_catches_faults_list_and_robot_fault():
    s = SupervisorStateMachine()
    c = h.cell_state(h.T0, faults=["X"])
    assert s.evaluate_cell_readiness(c)[1] == Reason.SAFETY_INTERLOCK_FAULT
    assert s.evaluate_cell_readiness(h.cell_state(h.T0, robot="fault"))[1] == Reason.SAFETY_INTERLOCK_FAULT
    assert s.evaluate_cell_readiness(h.cell_state(h.T0))[:2] == (True, Reason.CELL_READY)


def test_evaluate_correction_codes():
    s = SupervisorStateMachine()
    assert s.evaluate_correction(h.example("correction_replan"))[1] == Reason.REPLAN_REQUESTED
    assert s.evaluate_correction(h.example("correction_small"))[:2] == (True, Reason.CORRECTION_BOUNDED)
    big = h.example("correction_small")
    big["measurement"]["deviation_m"] = [0, 0.0035, 0.0015]
    assert s.evaluate_correction(big)[1] == Reason.DEVIATION_ABOVE_REPLAN_LIMIT
    # the example says 3.5 mm in its text, its numbers give ~3.8 mm
    import math
    assert round(math.sqrt(0.0035 ** 2 + 0.0015 ** 2) * 1000, 2) == 3.81


def test_defaults_when_constructed_like_the_old_api():
    s = SupervisorStateMachine()
    assert s.state.value == "SCANNING" and s.seq == 0 and s.command_counter == 0
    assert s.config.state_file is None            # no files are written unless a config with paths is passed
