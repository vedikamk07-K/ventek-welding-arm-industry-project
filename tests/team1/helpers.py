"""Shared builders for Team 1 tests. Payloads are copies of the frozen examples with
timestamps re-based on an injected clock (the examples carry 2026-10-25 timestamps)."""

import copy
import datetime as dt
import datetime as dt
import json
import os

from src.team1_autonomy.validation import format_utc

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES_DIR = os.path.join(PKG_ROOT, "integration", "examples")
UTC = dt.timezone.utc
T0 = dt.datetime(2026, 10, 25, 10, 1, 5, tzinfo=UTC)


def at(seconds: float, base: dt.datetime = T0) -> dt.datetime:
    return base + dt.timedelta(seconds=seconds)


def example(name):
    with open(os.path.join(EXAMPLES_DIR, f"{name}.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def stamp(payload, now, age=0.0):
    """Return a copy of payload with timestamp = now - age seconds."""
    p = copy.deepcopy(payload)
    p["timestamp"] = format_utc(now - dt.timedelta(seconds=age))
    return p


def joint(joint_id="candidate_001", start=(0.442, -0.0525, 0.785), end=(0.658, -0.0525, 0.785),
          confidence=0.88, intent=False, status=None, valid=True):
    j = copy.deepcopy(example("scene_ok")["candidate_joints"][0])
    j.update({
        "joint_id": joint_id, "start_point_m": list(start), "end_point_m": list(end),
        "confidence": confidence, "weld_intent_confirmed": intent, "valid": valid,
        "status": status or ("CONFIRMED" if intent else "CANDIDATE_REQUIRES_CONFIRMATION"),
    })
    return j


def scene(now, seq=1, joints=None, calibration="VERIFIED", age=0.0, valid=True):
    s = stamp(example("scene_ok"), now, age)
    s["seq"] = seq
    s["valid"] = valid
    s["calibration_status"] = calibration
    s["candidate_joints"] = joints if joints is not None else [joint()]
    return s


def trajectory(now, traj_id="traj_001", duration=14.0, age=0.0, **validation):
    t = stamp(example("trajectory_ok"), now, age)
    t["trajectory_id"] = traj_id
    t["waypoints"][-1]["time_from_start_s"] = duration
    t["validation"].update(validation)
    return t


def cell_state(now, seq=12, age=0.0, last_id="cmd_0000", last_status="completed", robot="idle",
               clamps="locked", fixture="locked", plc_ok=True, estop=False, faults=(), angle=0.0):
    c = stamp(example("cell_state_ready"), now, age)
    c["seq"] = seq
    c["robot"]["robot_state"] = robot
    c["clamps"]["state"] = clamps
    c["fixture"]["state"] = fixture
    c["fixture"]["angle_rad"] = angle
    c["safety"] = {"plc_ok": plc_ok, "estop_active": estop, "faults": list(faults)}
    c["last_command"] = {"decision_id": last_id, "status": last_status, "message": "test"}
    return c


def process_feedback(now, seq=25, age=0.0, anomaly="OK", alert=False, quality="OK", preds="OK"):
    p = stamp(example("process_feedback_unavailable"), now, age)
    p["seq"] = seq
    p["data_quality"]["status"] = quality
    p["anomaly"]["status"] = anomaly
    p["predictions"]["status"] = preds
    p["supervisory_team1"] = {"alert": alert, "reason_code": "TEST_ALERT" if alert else "NO_VALIDATED_ALERT"}
    return p


def correction(now, seq=8, age=0.0, action="NO_CORRECTION", within=True, deviation=(0.0, 0.0005, -0.0002),
               traj_id="traj_001", revision=1, joint_id="candidate_001"):
    c = stamp(example("correction_small"), now, age)
    c["seq"] = seq
    c["trajectory_id"] = traj_id
    c["trajectory_revision"] = revision
    c["joint_id"] = joint_id
    c["action_requested"] = action
    c["within_limits"] = within
    c["measurement"]["deviation_m"] = list(deviation)
    return c
