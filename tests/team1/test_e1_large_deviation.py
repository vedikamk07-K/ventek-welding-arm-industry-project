"""Round 2, E1: what a large deviation does. Prints the transition rows involved.

`test_E1_current_behaviour_*` pins what the code does today (EXECUTING -> REPLANNING in one cycle, row T23).
`test_E1_expected_*` encodes what the brief and docs/architecture/system_architecture.md say (pause_execution first,
replan on a later cycle through a PAUSED -> REPLANNING row). It is a strict xfail: the behaviour was NOT changed
(tests first); the proposed fix is in docs/teams/team1_open_questions.md, FINDING E1.
"""

import pytest

from src.team1_autonomy.constants import Action, Reason
from tests.team1.rig import A, Rig


def _deviation(r, how):
    if how == "REQUEST_REPLAN":
        return r.corr(action="REQUEST_REPLAN", within=False, deviation=(0.0, 0.0038, 0.0), traj_id="traj_A", joint_id="A")
    return r.corr(action="NO_CORRECTION", within=True, deviation=(0.0, 0.003, 0.0), traj_id="traj_A", joint_id="A")


def _rows(r, since=0):
    return [(d.payload["state"], d.payload["next_state"], d.transition_id, d.payload["action"], d.payload["reason_code"])
            for d in r.decisions[since:]]


@pytest.mark.parametrize("how", ["REQUEST_REPLAN", "deviation_above_d_replan_m"])
def test_E1_current_behaviour_replans_in_one_cycle_without_pause_execution(how):
    r = Rig()
    d = r.drive_to_executing([A])
    n = len(r.decisions)
    out = r.go(corr=_deviation(r, how), last_id=d["decision_id"], last_status="in_progress")
    out2 = r.go()
    rows = _rows(r, n)
    print(f"\nE1 [{how}] d_replan_m={r.sup.config.d_replan_m} rows:")
    for row in rows:
        print("   ", row)
    assert (out["state"], out["next_state"], out["action"]) == ("EXECUTING", "REPLANNING", Action.REPLAN)
    assert out["requires_human"] is False and Action.PAUSE_EXECUTION not in [p["action"] for p in r.history]
    assert [x[2] for x in rows] == ["T23", "T32"]            # EXECUTING->REPLANNING, REPLANNING->PLANNING
    assert out2["next_state"] == "PLANNING"


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="Brief E1 and system_architecture.md: pause_execution first (EXECUTING->PAUSED, "
                          "requires_human, EXCESSIVE_DEVIATION_DETECTED), replan later via a PAUSED->REPLANNING row. "
                          "The code replans directly (T23). Behaviour not changed; see FINDING E1.")
@pytest.mark.parametrize("how", ["REQUEST_REPLAN", "deviation_above_d_replan_m"])
def test_E1_expected_pause_execution_first_then_replan_through_paused(how):
    r = Rig()
    d = r.drive_to_executing([A])
    n = len(r.decisions)
    out = r.go(corr=_deviation(r, how), last_id=d["decision_id"], last_status="in_progress")
    assert (out["state"], out["next_state"], out["action"]) == ("EXECUTING", "PAUSED", Action.PAUSE_EXECUTION)
    assert out["requires_human"] is True and out["reason_code"] == "EXCESSIVE_DEVIATION_DETECTED"
    out = r.go(resume="op1")
    assert (out["state"], out["next_state"]) == ("PAUSED", "REPLANNING")
    assert [x[2] for x in _rows(r, n)] == ["T28", "T39"]
