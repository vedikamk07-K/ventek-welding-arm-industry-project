"""Joint chooser (section D). Pure and deterministic: same inputs, same answer, whatever the input order.

A joint is eligible only if ALL hold:
  - scene says valid, status is not REJECTED, confidence >= min_joint_confidence
  - weld intent confirmed (scene flag OR operator confirmation), if config requires it (E3)
  - a cached trajectory exists for it with status VALIDATED_CANDIDATE, next_action
    READY_FOR_SIMULATION, ik / joint_limits / collision / velocity_acceleration PASS,
    singularity / torque PASS or (NOT_AVAILABLE only if listed in allow_not_available_checks),
    and non-empty waypoints. Any FAIL or NOT_RUN blocks.
Selection among eligible joints: (1) not sharing an endpoint with the last welded joint,
(2) lowest estimated time (last waypoint time_from_start_s), (3) joint_id alphabetical.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from .config import SupervisorConfig
from .constants import Reason

Point = Sequence[float]


@dataclass(frozen=True)
class FixtureAngleRequirement:
    """INTERNAL input for the rotate path. The frozen trajectory contract has no fixture angle,
    so nothing in v0.1 can fill this in; it is only used when config.fixture_rotation_enabled."""
    joint_id: str
    required_angle_rad: float


@dataclass(frozen=True)
class CandidateRecord:
    joint_id: str
    status: str  # eligible | welded | dismissed | blocked | scene_ineligible | intent_unconfirmed
    reasons: Tuple[str, ...] = ()
    estimated_time_s: Optional[float] = None
    shares_endpoint: Optional[bool] = None

    def as_log(self) -> Dict[str, Any]:
        return {"joint_id": self.joint_id, "status": self.status, "reasons": list(self.reasons),
                "estimated_time_s": self.estimated_time_s, "shares_endpoint": self.shares_endpoint}


@dataclass(frozen=True)
class ChoiceResult:
    outcome: str  # SELECTED | COMPLETE | PAUSE_INTENT | PAUSE_BLOCKED
    reason_code: str
    selected: Optional[str]
    criterion: Optional[str]  # only_candidate | shared_endpoint | time | tie_break
    candidates: Tuple[CandidateRecord, ...]
    new_blocked: Dict[str, str] = field(default_factory=dict)
    needs_rotation: bool = False
    rotate_to_rad: Optional[float] = None
    reason_text: str = ""

    def candidates_log(self) -> List[Dict[str, Any]]:
        return [c.as_log() for c in self.candidates]


_CHECKS = (
    ("ik", Reason.IK_VALIDATION_FAILED),
    ("joint_limits", Reason.JOINT_LIMITS_CHECK_FAILED),
    ("collision", Reason.COLLISION_CHECK_FAILED),
    ("velocity_acceleration", Reason.VELOCITY_ACCEL_CHECK_FAILED),
    ("singularity", Reason.SINGULARITY_CHECK_FAILED),
    ("torque", Reason.TORQUE_CHECK_FAILED),
)


def trajectory_eligibility(traj: Mapping[str, Any], cfg: SupervisorConfig) -> Tuple[bool, str, str]:
    """(ok, code, message). Anything not explicitly acceptable blocks (fail closed)."""
    if traj.get("status") != "VALIDATED_CANDIDATE":
        return False, Reason.TRAJECTORY_REJECTED, traj.get("failure_reason") or "Trajectory not validated"
    val = traj.get("validation") or {}
    for name, code in _CHECKS:
        v = val.get(name)
        if v == "PASS":
            continue
        if v == "NOT_AVAILABLE" and name in cfg.allow_not_available_checks:
            continue
        extra = "" if v != "NOT_AVAILABLE" else " (NOT_AVAILABLE is not in allow_not_available_checks)"
        return False, code, f"{name} check is {v!r}; must be PASS{extra}"
    if traj.get("next_action") != "READY_FOR_SIMULATION":
        return False, Reason.NOT_READY_FOR_SIM, f"Trajectory next_action is {traj.get('next_action')}"
    wps = traj.get("waypoints")
    if not isinstance(wps, list) or not wps:
        return False, Reason.EMPTY_WAYPOINTS, "Trajectory has no waypoints"
    t = wps[-1].get("time_from_start_s") if isinstance(wps[-1], dict) else None
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
        return False, Reason.EMPTY_WAYPOINTS, "Last waypoint has no usable time_from_start_s"
    return True, Reason.TRAJECTORY_VALIDATED, "Feasible, collision-free trajectory ready for execution"


def estimated_time_s(traj: Mapping[str, Any]) -> float:
    return float(traj["waypoints"][-1]["time_from_start_s"])


def joint_endpoints(joint: Mapping[str, Any]) -> Tuple[Point, Point]:
    return joint["start_point_m"], joint["end_point_m"]


def shares_endpoint(a: Sequence[Point], b: Sequence[Point], tol_m: float) -> bool:
    return any(math.dist(p, q) <= tol_m for p in a for q in b)


def scene_joint_reasons(joint: Mapping[str, Any], cfg: SupervisorConfig) -> List[str]:
    """Scene-level reasons a joint is not eligible (empty list == scene says it is usable)."""
    reasons = []
    if joint.get("valid") is not True:
        reasons.append("SCENE_JOINT_INVALID")
    if joint.get("confidence", 0.0) < cfg.min_joint_confidence:
        reasons.append(Reason.LOW_GEOMETRY_CONFIDENCE)
    return reasons


def is_dismissed(joint: Mapping[str, Any]) -> bool:
    """Team 5 REJECTED joints are not seams; they never need welding and never block completion."""
    return joint.get("status") == "REJECTED"


def intent_confirmed(joint: Mapping[str, Any], operator_confirmed: Collection[str],
                     cfg: SupervisorConfig) -> bool:
    if not cfg.require_weld_intent_confirmed:
        return True
    return joint.get("weld_intent_confirmed") is True or joint.get("joint_id") in operator_confirmed


def scene_planning_candidates(scene_joints: Sequence[Mapping[str, Any]], welded: Collection[str],
                              blocked: Mapping[str, str], cfg: SupervisorConfig) -> List[str]:
    """Joint IDs worth requesting a plan for (scene-usable, not welded, not blocked), sorted."""
    return sorted(j["joint_id"] for j in scene_joints
                  if not is_dismissed(j) and j["joint_id"] not in welded and j["joint_id"] not in blocked
                  and not scene_joint_reasons(j, cfg))


def choose_next_joint(
    scene_joints: Sequence[Mapping[str, Any]],
    welded: Collection[str],
    blocked: Mapping[str, str],
    trajectories: Mapping[str, Mapping[str, Any]],
    operator_confirmed: Collection[str],
    last_welded_endpoints: Optional[Sequence[Point]],
    cfg: SupervisorConfig,
    fixture_requirements: Optional[Mapping[str, FixtureAngleRequirement]] = None,
    current_fixture_angle_rad: Optional[float] = None,
) -> ChoiceResult:
    records: List[CandidateRecord] = []
    new_blocked: Dict[str, str] = {}
    eligible: List[Tuple[str, bool, float]] = []  # (joint_id, shares, time)
    unresolved = False
    intent_only = False

    for j in sorted(scene_joints, key=lambda x: x["joint_id"]):
        jid = j["joint_id"]
        if is_dismissed(j):
            records.append(CandidateRecord(jid, "dismissed", ("STATUS_REJECTED_BY_TEAM5",)))
            continue
        if jid in welded:
            records.append(CandidateRecord(jid, "welded"))
            continue
        unresolved = True
        if jid in blocked:
            records.append(CandidateRecord(jid, "blocked", (blocked[jid],)))
            continue
        scene_reasons = scene_joint_reasons(j, cfg)
        if scene_reasons:
            records.append(CandidateRecord(jid, "scene_ineligible", tuple(scene_reasons)))
            continue
        traj = trajectories.get(jid)
        if traj is None:
            new_blocked[jid] = "NO_VALID_TRAJECTORY"
            records.append(CandidateRecord(jid, "blocked", ("NO_VALID_TRAJECTORY",)))
            continue
        ok, code, msg = trajectory_eligibility(traj, cfg)
        if not ok:
            new_blocked[jid] = code
            records.append(CandidateRecord(jid, "blocked", (code, msg)))
            continue
        t = estimated_time_s(traj)
        shares = (shares_endpoint(joint_endpoints(j), last_welded_endpoints, cfg.adjacent_endpoint_tolerance_m)
                  if last_welded_endpoints else False)
        if not intent_confirmed(j, operator_confirmed, cfg):
            intent_only = True
            records.append(CandidateRecord(jid, "intent_unconfirmed", (Reason.WELD_INTENT_UNCONFIRMED,), t, shares))
            continue
        eligible.append((jid, shares, t))
        records.append(CandidateRecord(jid, "eligible", (), t, shares))

    cands = tuple(records)

    if not eligible:
        if not unresolved:
            return ChoiceResult("COMPLETE", Reason.JOB_COMPLETE, None, None, cands, new_blocked,
                                reason_text="All candidate joints are welded or dismissed. " + _summary(cands))
        if intent_only:
            return ChoiceResult("PAUSE_INTENT", Reason.WELD_INTENT_UNCONFIRMED, None, None, cands, new_blocked,
                                reason_text="No joint has confirmed weld intent. " + _summary(cands))
        return ChoiceResult("PAUSE_BLOCKED", Reason.ALL_JOINTS_BLOCKED, None, None, cands, new_blocked,
                            reason_text="All remaining joints are blocked or ineligible. " + _summary(cands))

    pool = eligible
    criterion = "only_candidate" if len(pool) == 1 else None
    best_share = min(s for _, s, _ in pool)
    pool1 = [e for e in pool if e[1] == best_share]
    if len(pool1) < len(pool) and criterion is None and len(pool1) == 1:
        criterion = "shared_endpoint"
    best_t = min(t for _, _, t in pool1)
    pool2 = [e for e in pool1 if e[2] == best_t]
    if criterion is None and len(pool2) < len(pool1) and len(pool2) == 1:
        criterion = "time"
    selected = sorted(e[0] for e in pool2)[0]
    if criterion is None:
        criterion = "tie_break"  # still tied after adjacency and time; alphabetical decided

    needs_rot, rot_to = False, None
    if cfg.fixture_rotation_enabled and fixture_requirements and selected in fixture_requirements:
        req = fixture_requirements[selected].required_angle_rad
        if current_fixture_angle_rad is None or abs(req - current_fixture_angle_rad) > cfg.fixture_angle_tolerance_rad:
            needs_rot, rot_to = True, req

    text = (f"Selected {selected} by criterion '{criterion}'. {_summary(cands)}"
            + (f" Fixture rotation to {rot_to} rad required first." if needs_rot else ""))
    return ChoiceResult("SELECTED", Reason.JOINT_SELECTED, selected, criterion, cands, new_blocked,
                        needs_rot, rot_to, text)


def _summary(cands: Sequence[CandidateRecord]) -> str:
    parts = []
    for c in cands:
        detail = c.status
        if c.status in ("eligible", "intent_unconfirmed"):
            detail += f" t={c.estimated_time_s}s shares_endpoint={'yes' if c.shares_endpoint else 'no'}"
        elif c.reasons:
            detail += ": " + ",".join(c.reasons[:1])
        parts.append(f"{c.joint_id}[{detail}]")
    return f"Candidates considered ({len(cands)}): " + "; ".join(parts) + "."
