"""Deterministic scenarios for transition rows the main scenario tests reach only implicitly."""

from src.team1_autonomy.constants import Action, Reason
from tests.team1.rig import A, Rig


def test_T44_complete_holds_and_logs_safety():
    r = Rig()
    r.complete(r.drive_to_executing([A]))
    assert r.state == "COMPLETE"
    for _ in range(3):
        out = r.go()
        assert (out["state"], out["next_state"], out["action"]) == ("COMPLETE", "COMPLETE", Action.NO_OP)
        assert out["reason_code"] == Reason.JOB_COMPLETE_HOLD
    out = r.go(resume="op1")                       # nothing restarts a finished job
    assert out["next_state"] == "COMPLETE" and out["action"] == Action.NO_OP
    out = r.go(estop=True)                         # terminal: still no motion, but the fault is logged
    assert out["next_state"] == "COMPLETE" and out["action"] == Action.NO_OP
    rec = [x for x in r.sup.log.records if x["kind"] == "decision"][-1]
    assert any(Reason.SAFETY_FAULT in n and "COMPLETE" in n for n in rec["notes"])
