"""Round 2, Phase C: input freshness at the moment a motion command is issued (injected clock, no sleeping).

Finding recorded by these tests: gate E2 (`_required_cell_state`) already re-checks the age of the HELD
cell_state against the injected `now` and `stale_after_s` on every step, so a cell_state that was fresh on
arrival but is stale when the decision is made never produces execute_weld or rotate_fixture. These tests pin
that behaviour down (stale at issue time / fresh at both / exact boundary / config honoured / rotate_fixture).

Scene and trajectory ages are NOT checked at issue time and no current gate requires them to be fresh (a scene is
delivered once per job and a plan is valid until the geometry changes), see docs/teams/team1_open_questions.md.
"""

import pytest

from src.team1_autonomy.constants import Action, Reason
from src.team1_autonomy.sequencer import FixtureAngleRequirement
from tests.team1.rig import A, Rig, cfg

MOTION = (Action.EXECUTE_WELD, Action.ROTATE_FIXTURE)


def ready_rig(config=None):
    r = Rig(config)
    r.drive_to_ready([A])
    return r


def motion_emitted(r):
    return [p for p in r.history if p["action"] in MOTION]


def test_stale_at_issue_time_but_fresh_on_arrival_pauses_and_never_executes():
    r = ready_rig()
    held = r.sup.rt.held["cell_state"]                      # accepted at the previous step, age 0 on arrival
    assert r.sup.gate.age_s(held, r.now) == 0.0
    out = r.go(cell=False, dt=0.6)                          # loop stalled for 0.6 s; no new cell_state arrived
    assert (out["state"], out["next_state"]) == ("READY", "PAUSED")
    assert out["reason_code"] == Reason.REQUIRED_INPUT_STALE
    assert out["action"] == Action.REQUEST_HUMAN and out["requires_human"] is True
    assert motion_emitted(r) == []
    gates = [g for g in [x for x in r.sup.log.records if x["kind"] == "decision"][-1]["gates"] if g["gate"].startswith("E2")]
    assert gates[0]["ok"] is False and gates[0]["code"] == Reason.REQUIRED_INPUT_STALE


def test_fresh_at_arrival_and_fresh_at_issue_time_executes():
    r = ready_rig()
    out = r.go(cell=False, dt=0.4)                          # held cell is 0.4 s old: still within 0.5 s
    assert out["action"] == Action.EXECUTE_WELD and out["next_state"] == "EXECUTING"
    assert len(motion_emitted(r)) == 1


def test_boundary_exactly_at_the_limit_is_fresh_and_one_millisecond_past_it_is_not():
    r = ready_rig()
    assert r.go(cell=False, dt=0.5)["action"] == Action.EXECUTE_WELD          # age == stale_after_s: fresh (<=)
    r = ready_rig()
    out = r.go(cell=False, dt=0.501)
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.REQUIRED_INPUT_STALE
    assert motion_emitted(r) == []


@pytest.mark.parametrize("limit,ok_dt,stale_dt", [(2.0, 1.5, 2.001), (0.25, 0.2, 0.251)])
def test_the_limit_comes_from_config_stale_after_s(limit, ok_dt, stale_dt):
    r = ready_rig(cfg(stale_after_s=limit))
    assert r.go(cell=False, dt=ok_dt)["action"] == Action.EXECUTE_WELD
    r = ready_rig(cfg(stale_after_s=limit))
    assert r.go(cell=False, dt=stale_dt)["reason_code"] == Reason.REQUIRED_INPUT_STALE


def test_a_long_gap_is_fine_if_a_fresh_cell_state_arrives_in_the_same_step():
    r = ready_rig()
    out = r.go(dt=30.0)                                      # new cell_state stamped at the decision time
    assert out["action"] == Action.EXECUTE_WELD


def test_rotate_fixture_is_held_back_by_the_same_decision_time_check():
    req = {"A": FixtureAngleRequirement("A", 0.5)}
    r = Rig(cfg(fixture_rotation_enabled=True))
    r.drive_to_ready([A])
    out = r.go(cell=False, dt=0.6, fixture_requirements=req)
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.REQUIRED_INPUT_STALE
    assert motion_emitted(r) == []
    r = Rig(cfg(fixture_rotation_enabled=True))
    r.drive_to_ready([A])
    assert r.go(cell=False, dt=0.4, fixture_requirements=req)["action"] == Action.ROTATE_FIXTURE


def test_a_cell_state_rejected_as_stale_on_arrival_does_not_refresh_the_held_one():
    r = ready_rig()
    old = r.cell()                                           # stamped now, delivered 2 s later: rejected on arrival
    out = r.go(cell=old, dt=2.0)
    assert out["next_state"] == "PAUSED" and out["reason_code"] == Reason.INPUT_REJECTED
    assert motion_emitted(r) == []


def test_seeded_stall_property_motion_is_issued_exactly_when_the_held_cell_state_is_within_the_limit():
    """Two-sided property with an oracle computed from raw millisecond ages (no supervisor code involved):
    with everything else clean, a stalled READY cycle issues execute_weld iff age_ms <= limit_ms."""
    import random
    rng = random.Random(20261221)
    seen_ok = seen_stale = 0
    for _ in range(300):
        limit = rng.choice([0.25, 0.5, 1.0, 2.0])
        limit_ms = round(limit * 1000)
        age_ms = rng.choice([0, 1, limit_ms - 1, limit_ms, limit_ms + 1, limit_ms + 100, 5 * limit_ms, 61_000])
        r = ready_rig(cfg(stale_after_s=limit))
        out = r.go(cell=False, dt=age_ms / 1000.0)
        if age_ms <= limit_ms:
            seen_ok += 1
            assert out["action"] == Action.EXECUTE_WELD, (limit, age_ms)
        else:
            seen_stale += 1
            assert out["action"] == Action.REQUEST_HUMAN and out["reason_code"] == Reason.REQUIRED_INPUT_STALE, (limit, age_ms)
            assert motion_emitted(r) == []
    print(f"\nSTALL PROPERTY: seed=20261221 cases=300 executed_within_limit={seen_ok} paused_when_stale={seen_stale}")
    assert seen_ok > 50 and seen_stale > 50
