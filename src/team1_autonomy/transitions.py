"""Legal-transition table for the Team 1 supervisor, as data.

Every row has an ID (T1..Tn), a guard name and the action (decision) it emits.
`kind == "transition"` rows change state (or are an explicit self-loop such as the
scan retry); `kind == "hold"` rows are `no_op` cycles that keep the state because
the supervisor must emit exactly one decision per cycle.

Single decision per cycle (section C): sequences that used to be "pause, then
plan" are two rows on two cycles, e.g. EXECUTING -replan-> REPLANNING (cycle n),
then REPLANNING -request_plan-> PLANNING (cycle n+1).

Deviation from the brief (approved by the project lead): row PLANNING->PLANNING
(`plan_next_joint`) was ADDED, because Team 6 plans one seam per call and no
other row lets the supervisor plan more than one joint.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from .constants import Action
from .states import SupervisoryState as S


@dataclass(frozen=True)
class TransitionRow:
    id: str
    from_state: S
    to_state: S
    guard: str
    action: str
    kind: str  # "transition" | "hold"
    description: str


_RAW = [
    # (from, to, guard, action, kind, description)
    (S.SCANNING, S.SCANNING, "scan_request", Action.REQUEST_SCAN, "transition",
     "Initial scan request, or retry after a bad scene while retries remain"),
    (S.SCANNING, S.PLANNING, "scene_accepted", Action.REQUEST_PLAN, "transition",
     "Scene passed the gate and has an eligible candidate joint; ask Team 6 to plan it"),
    (S.SCANNING, S.PAUSED, "scan_unrecoverable", Action.REQUEST_HUMAN, "transition",
     "Scan retries exhausted or scan request timed out"),
    (S.SCANNING, S.FAULT, "safety_fault", Action.STOP, "transition",
     "E-stop / PLC / robot fault / safety.faults entry"),
    (S.SCANNING, S.SCANNING, "awaiting_scene", Action.NO_OP, "hold",
     "Scan requested, waiting for Team 5"),

    (S.PLANNING, S.PLANNING, "plan_next_joint", Action.REQUEST_PLAN, "transition",
     "ADDED ROW: trajectory for the outstanding joint received; request the next joint"),
    (S.PLANNING, S.VALIDATING, "plan_set_complete", Action.NO_OP, "transition",
     "Every scene-eligible joint has a plan or is blocked; at least one plan is usable"),
    (S.PLANNING, S.REPLANNING, "scene_geometry_changed", Action.REPLAN, "transition",
     "A newer accepted scene changed the seam geometry; cached plans are obsolete"),
    (S.PLANNING, S.PAUSED, "plan_unrecoverable", Action.REQUEST_HUMAN, "transition",
     "All joints blocked, trajectory input rejected by the gate, or plan request timed out"),
    (S.PLANNING, S.FAULT, "safety_fault", Action.STOP, "transition", "Safety fault"),
    (S.PLANNING, S.PLANNING, "awaiting_trajectory", Action.NO_OP, "hold",
     "Waiting for Team 6 trajectory"),

    (S.VALIDATING, S.READY, "joint_selected", Action.NO_OP, "transition",
     "Joint chooser selected an eligible joint"),
    (S.VALIDATING, S.REPLANNING, "scene_geometry_changed", Action.REPLAN, "transition",
     "A newer accepted scene changed the seam geometry"),
    (S.VALIDATING, S.PAUSED, "no_eligible_joint", Action.REQUEST_HUMAN, "transition",
     "No eligible joint (weld intent unconfirmed, or all blocked)"),
    (S.VALIDATING, S.FAULT, "safety_fault", Action.STOP, "transition", "Safety fault"),

    (S.READY, S.EXECUTING, "gates_passed", Action.EXECUTE_WELD, "transition",
     "Hard gates E1..E7 all pass; authorise execute_weld"),
    (S.READY, S.EXECUTING, "gates_passed_rotate", Action.ROTATE_FIXTURE, "transition",
     "Gates pass and the chosen joint needs a different fixture angle (flag-controlled, default off)"),
    (S.READY, S.COMPLETE, "all_joints_welded", Action.COMPLETE_JOB, "transition",
     "Every candidate joint is welded and none is blocked"),
    (S.READY, S.PAUSED, "gate_failed", Action.REQUEST_HUMAN, "transition",
     "A hard gate failed (first failure gives the reason code), or joints remain but all are blocked"),
    (S.READY, S.FAULT, "safety_fault", Action.STOP, "transition", "Safety fault"),

    (S.EXECUTING, S.READY, "command_completed_joints_remain", Action.NO_OP, "transition",
     "Tracker saw decision_id == pending AND status completed; joints remain"),
    (S.EXECUTING, S.COMPLETE, "command_completed_all_welded", Action.COMPLETE_JOB, "transition",
     "Command completed and no joint remains or is blocked"),
    (S.EXECUTING, S.REPLANNING, "replan_requested", Action.REPLAN, "transition",
     "Team 4 REQUEST_REPLAN, or deviation norm above d_replan_m (backstop)"),
    (S.EXECUTING, S.PAUSED, "command_failed", Action.PAUSE_EXECUTION, "transition",
     "Team 2 reported the pending command failed"),
    (S.EXECUTING, S.PAUSED, "command_timeout", Action.PAUSE_EXECUTION, "transition",
     "First command timeout (Team 2 timed_out, or elapsed > timeout_s)"),
    (S.EXECUTING, S.PAUSED, "input_unusable", Action.PAUSE_EXECUTION, "transition",
     "Required cell_state missing, stale or rejected by the gate"),
    (S.EXECUTING, S.PAUSED, "process_anomaly", Action.PAUSE_EXECUTION, "transition",
     "Team 3 ANOMALY with supervisory_team1.alert true"),
    (S.EXECUTING, S.PAUSED, "correction_pause", Action.PAUSE_EXECUTION, "transition",
     "Team 4 REQUEST_PAUSE or within_limits=false"),
    (S.EXECUTING, S.FAULT, "safety_fault", Action.STOP, "transition", "Safety fault"),
    (S.EXECUTING, S.FAULT, "repeated_timeout", Action.STOP, "transition",
     "Second consecutive command timeout"),
    (S.EXECUTING, S.EXECUTING, "awaiting_command", Action.NO_OP, "hold",
     "Command accepted / in_progress; keep waiting"),

    (S.REPLANNING, S.PLANNING, "replan_issue", Action.REQUEST_PLAN, "transition",
     "Ask Team 6 to plan the next joint (the interrupted joint is retried until its replan limit)"),
    (S.REPLANNING, S.PAUSED, "nothing_to_replan", Action.REQUEST_HUMAN, "transition",
     "Replan limit exceeded or no joint left to plan"),
    (S.REPLANNING, S.FAULT, "safety_fault", Action.STOP, "transition", "Safety fault"),

    (S.PAUSED, S.SCANNING, "human_resume", Action.RESUME, "transition",
     "Explicit human resume; previous safe state was SCANNING"),
    (S.PAUSED, S.PLANNING, "human_resume", Action.RESUME, "transition",
     "Explicit human resume; previous safe state was PLANNING"),
    (S.PAUSED, S.VALIDATING, "human_resume", Action.RESUME, "transition",
     "Explicit human resume; previous safe state was VALIDATING"),
    (S.PAUSED, S.READY, "human_resume", Action.RESUME, "transition",
     "Explicit human resume; previous safe state was READY (EXECUTING resumes to READY)"),
    (S.PAUSED, S.REPLANNING, "human_resume", Action.RESUME, "transition",
     "Explicit human resume; previous safe state was REPLANNING"),
    (S.PAUSED, S.FAULT, "safety_fault", Action.STOP, "transition", "Safety fault while paused"),
    (S.PAUSED, S.PAUSED, "awaiting_human", Action.NO_OP, "hold",
     "Paused; resume needs explicit human confirmation"),

    (S.FAULT, S.SCANNING, "human_reset", Action.REQUEST_SCAN, "transition",
     "Explicit human reset with a fresh, safe cell_state. Nothing automatic leaves FAULT"),
    (S.FAULT, S.FAULT, "fault_latched", Action.NO_OP, "hold", "FAULT latched"),

    (S.COMPLETE, S.COMPLETE, "job_complete", Action.NO_OP, "hold", "Terminal state"),
]

TRANSITIONS: Tuple[TransitionRow, ...] = tuple(
    TransitionRow(f"T{i}", f, t, g, a, k, d) for i, (f, t, g, a, k, d) in enumerate(_RAW, start=1)
)

_BY_ID: Dict[str, TransitionRow] = {r.id: r for r in TRANSITIONS}
_BY_KEY: Dict[Tuple[S, S, str], TransitionRow] = {(r.from_state, r.to_state, r.guard): r for r in TRANSITIONS}
_LEGAL_PAIRS = {(r.from_state, r.to_state) for r in TRANSITIONS if r.kind == "transition"}

# States a human may resume into. EXECUTING is deliberately not a resume target:
# a paused weld is re-gated through READY.
RESUME_TARGETS = (S.SCANNING, S.PLANNING, S.VALIDATING, S.READY, S.REPLANNING)


def legal(from_state: S, to_state: S) -> bool:
    """True if a state-changing (or explicit self-loop) transition row exists."""
    return (S(from_state), S(to_state)) in _LEGAL_PAIRS


def find_row(from_state: S, to_state: S, guard: str) -> TransitionRow:
    try:
        return _BY_KEY[(S(from_state), S(to_state), guard)]
    except KeyError:
        raise KeyError(f"no transition row {S(from_state).value}->{S(to_state).value} guard={guard!r}") from None


def row_by_id(row_id: str) -> TransitionRow:
    return _BY_ID[row_id]


def hold_row(state: S) -> Optional[TransitionRow]:
    for r in TRANSITIONS:
        if r.kind == "hold" and r.from_state == state:
            return r
    return None


def resume_state_for(previous: S) -> Optional[S]:
    """Stored 'previous safe state' for a pause that starts in `previous`."""
    previous = S(previous)
    if previous == S.EXECUTING:
        return S.READY
    if previous in RESUME_TARGETS:
        return previous
    return None
