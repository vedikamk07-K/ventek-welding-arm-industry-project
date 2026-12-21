"""Phase 5: joint chooser tests."""

import copy
import random

import pytest

from src.team1_autonomy.config import SupervisorConfig
from src.team1_autonomy.constants import Reason
from src.team1_autonomy.sequencer import (
    FixtureAngleRequirement, choose_next_joint, scene_planning_candidates, shares_endpoint,
    trajectory_eligibility,
)
from tests.team1 import helpers as h

CFG = SupervisorConfig(state_file=None, log_file=None)
# Three seams in a row: A-B share a corner (adjacent), C is far away.
A = h.joint("A", (0.40, 0.00, 0.8), (0.50, 0.00, 0.8), intent=True)
B = h.joint("B", (0.50, 0.005, 0.8), (0.60, 0.00, 0.8), intent=True)   # B.start within 10 mm of A.end
C = h.joint("C", (0.40, 0.30, 0.8), (0.50, 0.30, 0.8), intent=True)


def trajs(**times):
    return {j: h.trajectory(h.T0, traj_id=f"traj_{j}", duration=t) for j, t in times.items()}


def choose(joints, tr, welded=(), blocked=None, confirmed=(), last=None, cfg=CFG, **kw):
    return choose_next_joint(joints, set(welded), blocked or {}, tr, set(confirmed), last, cfg, **kw)


def test_prefers_non_adjacent_to_last_welded_even_if_slower():
    last = [A["start_point_m"], A["end_point_m"]]
    res = choose([A, B, C], trajs(B=5.0, C=50.0), welded={"A"}, last=last)
    assert res.outcome == "SELECTED" and res.selected == "C" and res.criterion == "shared_endpoint"
    assert "C" in res.reason_text and "shared_endpoint" in res.reason_text and "B[" in res.reason_text


def test_lowest_time_when_adjacency_is_equal():
    res = choose([A, B, C], trajs(A=20.0, B=10.0, C=30.0))
    assert res.selected == "B" and res.criterion == "time"


def test_alphabetical_tie_break():
    res = choose([C, B, A], trajs(A=10.0, B=10.0, C=10.0))
    assert res.selected == "A" and res.criterion == "tie_break"


def test_tie_break_after_adjacency_narrowing():
    last = [C["start_point_m"], C["end_point_m"]]
    res = choose([A, B, C], trajs(A=10.0, B=10.0), welded={"C"}, last=last)
    assert res.selected == "A" and res.criterion == "tie_break"


def test_single_candidate_criterion():
    res = choose([A], trajs(A=9.0))
    assert res.selected == "A" and res.criterion == "only_candidate"


def test_adjacent_only_option_is_still_chosen_when_nothing_else():
    last = [A["start_point_m"], A["end_point_m"]]
    res = choose([A, B], trajs(B=5.0), welded={"A"}, last=last)
    assert res.selected == "B"


def test_endpoint_tolerance_boundary():
    p, q = [0, 0, 0], [0.010, 0, 0]
    assert shares_endpoint([p], [q], 0.010)
    assert not shares_endpoint([p], [[0.0101, 0, 0]], 0.010)


def test_input_order_does_not_change_result():
    rng = random.Random(1)
    base = choose([A, B, C], trajs(A=12.0, B=11.0, C=13.0))
    for _ in range(10):
        js = [A, B, C]
        rng.shuffle(js)
        r = choose(js, trajs(A=12.0, B=11.0, C=13.0))
        assert (r.selected, r.criterion, r.reason_text) == (base.selected, base.criterion, base.reason_text)


def test_joint_without_trajectory_is_blocked_with_reason():
    res = choose([A, B], trajs(A=10.0))
    assert res.selected == "A"
    assert res.new_blocked == {"B": "NO_VALID_TRAJECTORY"}


def test_all_remaining_blocked_pauses():
    bad = {"A": h.trajectory(h.T0, collision="FAIL", next_action="REJECTED")}
    bad["A"]["status"] = "FAILED_VALIDATION"
    res = choose([A], bad)
    assert res.outcome == "PAUSE_BLOCKED" and res.reason_code == Reason.ALL_JOINTS_BLOCKED
    assert res.new_blocked == {"A": Reason.TRAJECTORY_REJECTED}


def test_previously_blocked_joint_is_skipped_and_prevents_completion():
    res = choose([A, B], trajs(A=10.0), welded={"A"}, blocked={"B": Reason.COLLISION_CHECK_FAILED})
    assert res.outcome == "PAUSE_BLOCKED" and res.selected is None


def test_all_welded_completes_and_rejected_joint_is_dismissed():
    rej = h.joint("R", status="REJECTED")
    res = choose([A, rej], {}, welded={"A"})
    assert res.outcome == "COMPLETE"
    assert {c.joint_id: c.status for c in res.candidates} == {"A": "welded", "R": "dismissed"}


@pytest.mark.parametrize("mutate,expected_status", [
    (lambda j: j.update(valid=False), "scene_ineligible"),
    (lambda j: j.update(confidence=0.59), "scene_ineligible"),
])
def test_scene_ineligible_joint_never_selected_and_blocks_completion(mutate, expected_status):
    bad = copy.deepcopy(A)
    mutate(bad)
    res = choose([bad], trajs(A=10.0))
    assert res.selected is None and res.outcome == "PAUSE_BLOCKED"
    assert res.candidates[0].status == expected_status
    assert scene_planning_candidates([bad], set(), {}, CFG) == []


def test_confidence_boundary_is_inclusive():
    ok = copy.deepcopy(A)
    ok["confidence"] = 0.60
    assert choose([ok], trajs(A=10.0)).selected == "A"


def test_weld_intent_gate_scene_flag_or_operator():
    unconfirmed = h.joint("U", intent=False)
    res = choose([unconfirmed], trajs(U=10.0))
    assert res.outcome == "PAUSE_INTENT" and res.reason_code == Reason.WELD_INTENT_UNCONFIRMED
    assert res.new_blocked == {}  # waiting for a human is not a blocked joint
    assert choose([unconfirmed], trajs(U=10.0), confirmed={"U"}).selected == "U"
    assert choose([A], trajs(A=10.0)).selected == "A"  # scene flag true


def test_confirmed_joint_is_chosen_over_unconfirmed_one():
    u = h.joint("U", intent=False)
    res = choose([u, A], trajs(U=1.0, A=50.0))
    assert res.selected == "A"


def test_intent_gate_can_be_disabled_by_config():
    cfg = SupervisorConfig(state_file=None, log_file=None, require_weld_intent_confirmed=False)
    assert choose([h.joint("U", intent=False)], trajs(U=10.0), cfg=cfg).selected == "U"


@pytest.mark.parametrize("check,value,ok", [
    ("singularity", "NOT_AVAILABLE", True), ("torque", "NOT_AVAILABLE", True),
    ("singularity", "PASS", True), ("torque", "FAIL", False), ("singularity", "NOT_RUN", False),
    ("ik", "NOT_AVAILABLE", False), ("ik", "NOT_RUN", False), ("ik", "FAIL", False),
    ("joint_limits", "NOT_AVAILABLE", False), ("joint_limits", "FAIL", False),
    ("collision", "NOT_RUN", False), ("collision", "FAIL", False), ("collision", "NOT_AVAILABLE", False),
    ("velocity_acceleration", "NOT_RUN", False), ("velocity_acceleration", "NOT_AVAILABLE", False),
])
def test_validation_check_rules(check, value, ok):
    t = h.trajectory(h.T0, **{check: value})
    res_ok, code, _ = trajectory_eligibility(t, CFG)
    assert res_ok is ok
    if not ok:
        assert code.endswith("CHECK_FAILED") or code.endswith("VALIDATION_FAILED"), code


def test_not_available_only_allowed_when_listed():
    strict = SupervisorConfig(state_file=None, log_file=None, allow_not_available_checks=())
    assert trajectory_eligibility(h.trajectory(h.T0), strict)[0] is False  # example has NOT_AVAILABLE
    only_torque = SupervisorConfig(state_file=None, log_file=None, allow_not_available_checks=("torque",))
    ok, code, _ = trajectory_eligibility(h.trajectory(h.T0), only_torque)
    assert not ok and code == Reason.SINGULARITY_CHECK_FAILED


def test_other_trajectory_rejections():
    t = h.trajectory(h.T0)
    t["waypoints"] = []
    assert trajectory_eligibility(t, CFG)[1] == Reason.EMPTY_WAYPOINTS
    t = h.trajectory(h.T0)
    t["next_action"] = "HOLD"
    assert trajectory_eligibility(t, CFG)[1] == Reason.NOT_READY_FOR_SIM
    t = h.trajectory(h.T0)
    t["status"] = "FAILED_VALIDATION"
    t["failure_reason"] = "unreachable"
    assert trajectory_eligibility(t, CFG) == (False, Reason.TRAJECTORY_REJECTED, "unreachable")
    assert trajectory_eligibility(h.example("trajectory_unreachable"), CFG)[0] is False


def test_fixture_rotation_never_when_flag_off():
    req = {"A": FixtureAngleRequirement("A", 1.0)}
    res = choose([A], trajs(A=10.0), fixture_requirements=req, current_fixture_angle_rad=0.0)
    assert res.selected == "A" and not res.needs_rotation and res.rotate_to_rad is None


def test_fixture_rotation_path_behind_flag():
    cfg = SupervisorConfig(state_file=None, log_file=None, fixture_rotation_enabled=True)
    req = {"A": FixtureAngleRequirement("A", 1.0)}
    res = choose([A], trajs(A=10.0), cfg=cfg, fixture_requirements=req, current_fixture_angle_rad=0.0)
    assert res.needs_rotation and res.rotate_to_rad == 1.0
    done = choose([A], trajs(A=10.0), cfg=cfg, fixture_requirements=req, current_fixture_angle_rad=1.005)
    assert not done.needs_rotation  # within fixture_angle_tolerance_rad
    unknown = choose([A], trajs(A=10.0), cfg=cfg, fixture_requirements=req, current_fixture_angle_rad=None)
    assert unknown.needs_rotation  # unknown angle fails closed
    assert not choose([A], trajs(A=10.0), cfg=cfg, current_fixture_angle_rad=0.0).needs_rotation


def test_chooser_does_not_mutate_inputs():
    js, tr = [copy.deepcopy(A), copy.deepcopy(B)], trajs(A=1.0)
    snap = copy.deepcopy((js, tr))
    choose(js, tr)
    assert (js, tr) == snap


def test_reason_text_lists_every_candidate():
    res = choose([A, B, C], trajs(A=10.0, C=12.0), welded=set())
    for jid in "ABC":
        assert f"{jid}[" in res.reason_text
    assert "Candidates considered (3)" in res.reason_text
