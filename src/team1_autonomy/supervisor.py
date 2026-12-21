#!/usr/bin/env python3
"""
Team 1 - Cognitive Autonomy and Supervisory Decisions
Deterministic, rule-based supervisor. Follows VENTEK Consolidated Architecture Baseline v0.1.

  step(inputs, now) -> Decision     PURE: never mutates the supervisor, never reads the wall clock
  apply(decision)                   the only place state changes (also persists and logs)

Every cycle, in this fixed order:
  1. safety (e-stop, plc_ok, robot_state fault, any safety.faults entry) -> FAULT / "stop".
     E-stop and PLC are independent and authoritative: Team 1 reacts and logs, never overrides.
  2. required inputs (gate / staleness) for the current state -> PAUSED
  3. state-specific rules (transition table in transitions.py)
Fail closed: missing, stale, invalid or unknown never means "proceed".
"""

from __future__ import annotations

import copy
import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from jsonschema import Draft7Validator

from .command_tracker import CommandTracker, Outcome
from .config import SupervisorConfig, in_memory_config
from .constants import Action, Reason
from .decision_log import DecisionLog
from .sequencer import (
    ChoiceResult, FixtureAngleRequirement, choose_next_joint, intent_confirmed, is_dismissed,
    joint_endpoints, scene_planning_candidates, shares_endpoint,
    trajectory_eligibility,
)
from .states import SupervisoryState
from .transitions import RESUME_TARGETS, find_row, legal, resume_state_for
from .validation import InputGate, SCHEMAS_DIR, format_utc, parse_rfc3339

import json
import os

S = SupervisoryState

__all__ = ["SupervisoryState", "SupervisorStateMachine", "StepInputs", "OperatorInput", "Decision",
           "IllegalTransition", "StaleDecision", "DecisionSchemaError"]


class IllegalTransition(ValueError):
    """Raised by build_decision when asked for a transition that is not in the table."""


class StaleDecision(RuntimeError):
    """The supervisor changed (another decision applied, or an operator event) after step() built this decision."""


class DecisionSchemaError(RuntimeError):
    """A decision Team 1 built failed its own schema. This is a bug; never publish it."""


@dataclass(frozen=True)
class OperatorInput:
    """Explicit human input channel (transport still an open question)."""
    resume_by: Optional[str] = None  # operator id confirming a resume from PAUSED
    reset_by: Optional[str] = None   # operator id confirming a reset from FAULT


@dataclass(frozen=True)
class StepInputs:
    """Messages that arrived since the last cycle (None = nothing new). Weld-intent confirmations
    are NOT here: they are recorded with SupervisorStateMachine.confirm_weld_intent()."""
    scene: Optional[Mapping[str, Any]] = None
    trajectory: Optional[Mapping[str, Any]] = None
    cell_state: Optional[Mapping[str, Any]] = None
    process_feedback: Optional[Mapping[str, Any]] = None
    correction: Optional[Mapping[str, Any]] = None
    operator: OperatorInput = OperatorInput()
    # INTERNAL, rotate path only (config.fixture_rotation_enabled). Not part of any frozen contract.
    fixture_requirements: Mapping[str, FixtureAngleRequirement] = field(default_factory=dict)


@dataclass
class RuntimeState:
    state: S = S.SCANNING
    resume_state: Optional[S] = None
    held: Dict[str, Dict[str, Any]] = field(default_factory=dict)   # latest ACCEPTED payload per stream
    last_seq: Dict[str, int] = field(default_factory=dict)          # not persisted (see docs)
    plan_geometry: Optional[Dict[str, List[List[float]]]] = None    # joint_id -> [start, end] as planned
    plan_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    trajectory_bindings: Dict[str, str] = field(default_factory=dict)  # trajectory_id -> joint_id
    seen_trajectory_ids: List[str] = field(default_factory=list)
    awaiting_plan_joint: Optional[str] = None
    replan_target: Optional[str] = None
    request_issued_at: Optional[str] = None
    scan_requested: bool = False
    scan_attempts: int = 0
    welded: List[str] = field(default_factory=list)
    blocked: Dict[str, str] = field(default_factory=dict)
    last_welded_endpoints: Optional[List[List[float]]] = None
    operator_confirmations: Dict[str, str] = field(default_factory=dict)
    replan_counts: Dict[str, int] = field(default_factory=dict)
    active_joint: Optional[str] = None
    active_trajectory_id: Optional[str] = None
    active_revision: Optional[int] = None

    def clone(self) -> "RuntimeState":
        return copy.deepcopy(self)

    def persisted(self) -> Dict[str, Any]:
        return {"state": self.state.value, "resume_state": self.resume_state.value if self.resume_state else None,
                "welded": sorted(self.welded), "blocked": dict(sorted(self.blocked.items())),
                "last_welded_endpoints": self.last_welded_endpoints,
                "operator_confirmations": dict(sorted(self.operator_confirmations.items())),
                "replan_counts": dict(sorted(self.replan_counts.items()))}


@dataclass(frozen=True)
class Decision:
    payload: Dict[str, Any]
    transition_id: str
    runtime: RuntimeState = field(repr=False)
    ops: Tuple[Tuple[Any, ...], ...] = field(repr=False)
    log_records: Tuple[Dict[str, Any], ...] = field(repr=False)
    base: Tuple[int, int] = field(default=(0, 0), repr=False)  # (decision counter, operator-event count) at step()

    def to_json(self) -> str:
        from .decision_log import canonical_json
        return canonical_json(self.payload)


class _Ctx:
    """Scratch space for one step(): works on a CLONE of the runtime state."""

    def __init__(self, rt: RuntimeState, inputs: StepInputs, now: dt.datetime) -> None:
        self.rt = rt
        self.inputs = inputs
        self.now = now
        self.start_state = rt.state
        self.accepted: Dict[str, Dict[str, Any]] = {}
        self.rejected: Dict[str, Any] = {}          # stream -> GateResult
        self.rejected_fault_evidence = False
        self.new_trajectory: Optional[Dict[str, Any]] = None
        self.ops: List[Tuple[Any, ...]] = []
        self.notes: List[str] = []
        self.gates: List[Dict[str, Any]] = []
        self.records: List[Dict[str, Any]] = []
        self.choice: Optional[ChoiceResult] = None


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in v))


def _fault_evidence(cell: Any) -> Optional[str]:
    """Parse-tolerant safety check on a cell_state-like object; returns text if it shows a fault."""
    if not isinstance(cell, dict):
        return None
    safety = cell.get("safety")
    robot = cell.get("robot")
    reasons = []
    if isinstance(safety, dict):
        if safety.get("estop_active") is True:
            reasons.append("estop_active")
        if safety.get("plc_ok") is False:
            reasons.append("plc_ok=false")
        faults = safety.get("faults")
        if isinstance(faults, list) and faults:
            reasons.append("faults=" + ",".join(str(f) for f in faults))
    if isinstance(robot, dict) and robot.get("robot_state") == "fault":
        reasons.append("robot_state=fault")
    return "; ".join(reasons) if reasons else None


def _geometry(scene: Mapping[str, Any]) -> Dict[str, List[List[float]]]:
    return {j["joint_id"]: [list(j["start_point_m"]), list(j["end_point_m"])]
            for j in scene.get("candidate_joints", [])}


class SupervisorStateMachine:
    """
    Deterministic supervisor for the VENTEK cell.

    Default construction is in-memory (no files). For persistence and restart recovery pass
    `config=load_config()`: then the state file and JSONL log are used and any previous state
    is recovered (initial_state is ignored when a previous state exists).
    """

    def __init__(self, initial_state: SupervisoryState = SupervisoryState.SCANNING,
                 config: Optional[SupervisorConfig] = None,
                 clock: Optional[Callable[[], dt.datetime]] = None) -> None:
        self.config = config or in_memory_config()
        # The clock is used ONLY by build_decision / confirm_weld_intent / recovery, never by step().
        self._clock = clock or (lambda: dt.datetime.now(dt.timezone.utc))
        self.gate = InputGate(self.config)
        with open(os.path.join(SCHEMAS_DIR, "decision.schema.json"), "r", encoding="utf-8") as fh:
            self._decision_validator = Draft7Validator(json.load(fh), format_checker=self.gate.format_checker)
        self.tracker = CommandTracker(self.config.state_file, self.config.log_file)
        self.log = DecisionLog(self.config.log_file)
        self.rt = RuntimeState(state=SupervisoryState(initial_state))
        self.transition_log: List[Dict[str, Any]] = []
        self.active_decision_id: Optional[str] = None
        self.recovery_info: Optional[Dict[str, Any]] = None
        self._event_count = 0  # operator events recorded outside step() (weld-intent confirmations)
        if self.config.state_file or self.config.log_file:
            self._recover()

    # ------------------------------------------------------------------ compatibility surface
    @property
    def state(self) -> SupervisoryState:
        return self.rt.state

    @state.setter
    def state(self, value: SupervisoryState) -> None:
        self.rt.state = SupervisoryState(value)

    @property
    def seq(self) -> int:
        return self.tracker.seq

    @property
    def command_counter(self) -> int:
        return self.tracker.counter

    @property
    def active_trajectory_id(self) -> Optional[str]:
        return self.rt.active_trajectory_id

    @property
    def active_joint_id(self) -> Optional[str]:
        return self.rt.active_joint

    def get_timestamp_utc(self) -> str:
        return format_utc(self._clock())

    def next_decision_id(self) -> str:
        return self.tracker.peek_next()[0]

    # ------------------------------------------------------------------ restart recovery
    def _recover(self) -> None:
        status = self.tracker.load()
        if status == "fresh":
            return
        extra = self.tracker.extra if status == "loaded" else {}
        prior = extra.get("state")
        self.rt.welded = list(extra.get("welded", []))
        self.rt.blocked = dict(extra.get("blocked", {}))
        self.rt.last_welded_endpoints = extra.get("last_welded_endpoints")
        self.rt.operator_confirmations = dict(extra.get("operator_confirmations", {}))
        self.rt.replan_counts = dict(extra.get("replan_counts", {}))
        pending = self.tracker.pending
        if status == "corrupt":
            new_state, why = S.PAUSED, "state file missing or unreadable; previous state unknown"
        elif prior in (S.FAULT.value, S.COMPLETE.value):
            new_state, why = S(prior), f"{prior} is latched across restarts"
        elif prior == S.SCANNING.value and pending is None:
            new_state, why = S.SCANNING, "restarted while scanning; nothing to resume"
        else:
            new_state, why = S.PAUSED, "restart during an active job; held inputs were lost, human must resume"
        self.rt.state = new_state
        self.rt.resume_state = S.SCANNING if new_state == S.PAUSED else None
        self.recovery_info = {"load_status": status, "prior_state": prior, "new_state": new_state.value,
                              "pending_command": pending.decision_id if pending else None, "why": why,
                              "counter": self.tracker.counter, "seq": self.tracker.seq}
        self.log.append({"kind": "event", "event": Reason.RESTART_RECOVERY, "t": format_utc(self._clock()),
                         **self.recovery_info})
        self._persist()

    def _persist(self) -> None:
        self.tracker.extra = self.rt.persisted()
        self.tracker.save()

    # ------------------------------------------------------------------ operator events
    def confirm_weld_intent(self, joint_id: str, operator_id: str, now: Optional[dt.datetime] = None) -> None:
        """Record an operator's confirmation that `joint_id` is meant to be welded (gate E3). Logged."""
        if not isinstance(joint_id, str) or not joint_id.strip():
            raise ValueError("joint_id must be a non-empty string")
        if not isinstance(operator_id, str) or not operator_id.strip():
            raise ValueError("operator_id must be a non-empty string")
        scene = self.rt.held.get("scene")
        if scene is None or joint_id not in {j["joint_id"] for j in scene.get("candidate_joints", [])}:
            raise ValueError(f"unknown joint {joint_id!r}: not in the latest accepted scene")
        self.rt.operator_confirmations[joint_id] = operator_id
        self._event_count += 1
        self.log.append({"kind": "event", "event": Reason.WELD_INTENT_RECORDED, "joint_id": joint_id,
                         "operator_id": operator_id, "t": format_utc(now or self._clock())})
        self._persist()

    # ------------------------------------------------------------------ the pure core
    def step(self, inputs: StepInputs, now: dt.datetime) -> Decision:
        """Decide. Does NOT mutate this object and does not read the wall clock."""
        if now.tzinfo is None:
            raise ValueError("`now` must be timezone-aware")
        ctx = _Ctx(self.rt.clone(), inputs, now)
        self._ingest(ctx)

        state = ctx.rt.state
        if state == S.COMPLETE:
            # Terminal: no table row leaves COMPLETE and nothing is pending, so a safety fault here cannot be
            # "stopped" by Team 1; it is logged so the event is visible (E-stop/PLC stay authoritative).
            fault = self._safety_fault(ctx)
            if fault:
                ctx.notes.append(f"{Reason.SAFETY_FAULT}: {fault} observed while COMPLETE; no motion is "
                                 "possible from Team 1 in this state")
            return self._hold(ctx, "job_complete", Reason.JOB_COMPLETE_HOLD,
                              "Job complete; terminal state", streams=())
        if state != S.FAULT:
            fault = self._safety_fault(ctx)
            if fault:
                return self._to_fault(ctx, "safety_fault", Reason.SAFETY_FAULT,
                                      f"Safety fault: {fault}. E-stop/PLC are authoritative; Team 1 only "
                                      "reacts and logs.", streams=("cell_state",), cancel_pending=True)
        handler = {
            S.SCANNING: self._scanning, S.PLANNING: self._planning, S.VALIDATING: self._validating,
            S.READY: self._ready, S.EXECUTING: self._executing, S.REPLANNING: self._replanning,
            S.PAUSED: self._paused, S.FAULT: self._fault,
        }[state]
        return handler(ctx)

    def apply(self, decision: Decision) -> None:
        """Make the state change a decision describes. Applying a decision twice raises."""
        payload = decision.payload
        if decision.base != (self.tracker.counter, self._event_count):
            raise StaleDecision(f"{payload['decision_id']} was built on an older supervisor state")
        self.tracker.commit_decision(payload["decision_id"], payload["seq"])  # raises on duplicates
        # Operation kinds are built only inside this class, from the five below, so the "no branch matched" arc of
        # the last elif is unreachable today (defence in depth: an unknown kind would be skipped, not applied).
        for op in decision.ops:
            kind = op[0]
            if kind == "register":
                self.tracker.register(**op[1])
            elif kind == "observe":
                self.tracker.observe(op[1])
            elif kind == "resolve":
                self.tracker.resolve(op[1])
            elif kind == "cancel":
                self.tracker.cancel()
            elif kind == "clear_timeouts":
                self.tracker.timeout_count = 0
        self.rt = decision.runtime
        self.active_decision_id = payload["decision_id"]
        self.transition_log.append({
            "from_state": payload["state"], "to_state": payload["next_state"],
            "decision_id": payload["decision_id"], "reason_code": payload["reason_code"],
            "timestamp": payload["timestamp"], "transition_id": decision.transition_id})
        self._persist()
        for rec in decision.log_records:
            self.log.append(rec)

    # ------------------------------------------------------------------ ingest / safety helpers
    def _ingest(self, ctx: _Ctx) -> None:
        rt = ctx.rt
        for stream in ("cell_state", "scene", "trajectory", "process_feedback", "correction"):
            payload = getattr(ctx.inputs, stream)
            if payload is None:
                continue
            res = self.gate.check(stream, payload, ctx.now, rt.last_seq.get(stream))
            if not res.ok:
                ctx.rejected[stream] = res
                if stream == "cell_state" and _fault_evidence(payload):
                    ctx.rejected_fault_evidence = True
                ctx.records.append({"kind": "rejected_input", "t": format_utc(ctx.now), "state": rt.state.value,
                                    "stream": stream, "reason_code": res.code, "message": res.message,
                                    "seq": res.seq, "age_s": None if res.age_s is None else round(res.age_s, 6),
                                    "producer": payload.get("producer") if isinstance(payload, dict) else None})
                continue
            if stream == "trajectory":
                ctx.new_trajectory = copy.deepcopy(dict(payload))
                continue
            rt.held[stream] = copy.deepcopy(dict(payload))
            rt.last_seq[stream] = payload["seq"]
            ctx.accepted[stream] = rt.held[stream]

    def _safety_fault(self, ctx: _Ctx) -> Optional[str]:
        held = _fault_evidence(ctx.rt.held.get("cell_state"))
        if held:
            return held
        if ctx.rejected_fault_evidence:
            return "evidence of a fault in a payload the gate rejected (treated as a fault; fail closed)"
        return None

    def _fresh(self, ctx: _Ctx, stream: str) -> bool:
        p = ctx.rt.held.get(stream)
        return p is not None and self.gate.is_fresh(p, ctx.now)

    def _required_cell_state(self, ctx: _Ctx) -> Optional[Tuple[str, str]]:
        """None if a fresh, accepted cell_state is available, else (reason_code, text)."""
        if "cell_state" in ctx.rejected:
            r = ctx.rejected["cell_state"]
            return Reason.INPUT_REJECTED, f"cell_state rejected by input gate: {r.code}: {r.message}"
        if "cell_state" not in ctx.rt.held:
            return Reason.REQUIRED_INPUT_MISSING, "no cell_state has been accepted"
        if not self._fresh(ctx, "cell_state"):
            age = self.gate.age_s(ctx.rt.held["cell_state"], ctx.now)
            return Reason.REQUIRED_INPUT_STALE, (f"cell_state is {age:.3f}s old; stale_after_s is "
                                                 f"{self.config.stale_after_s}s")
        return None

    # ------------------------------------------------------------------ decision construction
    def _inputs_used(self, ctx: _Ctx, streams: Sequence[str], trajectory_id: Optional[str] = None) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        names = {"scene": "scene_seq", "cell_state": "cell_state_seq",
                 "process_feedback": "process_feedback_seq", "correction": "correction_seq"}
        for s in streams:
            held = ctx.rt.held.get(s)
            if s in ("process_feedback", "correction") and held is not None and not self._fresh(ctx, s):
                continue  # an old advisory message was not used for this decision
            if held is not None and s in names:
                out[names[s]] = held["seq"]
        if trajectory_id:
            out["trajectory_id"] = trajectory_id
        return out

    def _advisory(self, ctx: _Ctx) -> Dict[str, Any]:
        """What Team 3 / Team 4 said, for the log. Unknown is recorded as NOT_AVAILABLE, never as normal."""
        pf = ctx.rt.held.get("process_feedback")
        if "process_feedback" in ctx.rejected:
            process = "REJECTED_" + ctx.rejected["process_feedback"].code
        elif pf is None:
            process = "NOT_AVAILABLE"
        else:
            dq = pf["data_quality"]["status"]
            if dq in ("STALE", "INVALID"):
                process = f"DATA_{dq}_IGNORED"
            elif not self.gate.is_fresh(pf, ctx.now):
                process = "OLD_IGNORED"
            elif pf["anomaly"]["status"] == "NOT_AVAILABLE" and pf["predictions"]["status"] == "NOT_AVAILABLE":
                process = "NOT_AVAILABLE"
            else:
                process = pf["anomaly"]["status"]
        corr = ctx.rt.held.get("correction")
        return {"process": process, "process_seq": pf["seq"] if pf else None,
                "correction_seq": corr["seq"] if corr else None}

    def _decide(self, ctx: _Ctx, guard: str, to_state: S, reason_code: str, reason_text: str,
                streams: Sequence[str] = (), trajectory_id: Optional[str] = None,
                joint: Optional[str] = None, traj_ref: Optional[str] = None,
                fixture_angle: Optional[float] = None, requires_human: bool = False,
                timeout_s: float = 0.0, ops: Sequence[Tuple[Any, ...]] = ()) -> Decision:
        rt = ctx.rt
        row = find_row(ctx.start_state, to_state, guard)  # every decision must be a table row
        decision_id, seq = self.tracker.peek_next()
        payload = {
            "schema_version": "0.1", "producer": "team1", "timestamp": format_utc(ctx.now), "seq": seq,
            "frame_id": "robot_base", "valid": True, "decision_id": decision_id,
            "state": ctx.start_state.value, "next_state": to_state.value, "action": row.action,
            "target": {"joint_id": joint, "trajectory_ref": traj_ref, "fixture_angle_rad": fixture_angle},
            "reason_code": reason_code, "reason_text": reason_text,
            "inputs_used": self._inputs_used(ctx, streams, trajectory_id),
            "requires_human": requires_human, "timeout_s": float(timeout_s),
        }
        errs = sorted(self._decision_validator.iter_errors(payload), key=lambda e: list(map(str, e.path)))
        if errs:
            raise DecisionSchemaError(f"decision failed its own schema: {errs[0].message}")
        rt.state = to_state
        all_ops: List[Tuple[Any, ...]] = list(ctx.ops) + list(ops)
        if row.action in Action.MOTION_COMMANDS:
            all_ops.append(("register", dict(
                decision_id=decision_id, action=row.action, joint_id=joint, trajectory_id=traj_ref,
                issued_at=ctx.now, timeout_s=timeout_s, fixture_angle_rad=fixture_angle)))
        record = {
            "kind": "decision", "t": format_utc(ctx.now), "transition_id": row.id, "guard": guard,
            "decision": payload, "gates": ctx.gates, "advisory": self._advisory(ctx), "notes": ctx.notes,
            "thresholds": self.config.thresholds(),
            "candidates": ctx.choice.candidates_log() if ctx.choice else [],
            "criterion": ctx.choice.criterion if ctx.choice else None,
        }
        return Decision(payload, row.id, rt, tuple(all_ops), tuple(ctx.records + [record]),
                        (self.tracker.counter, self._event_count))

    def _hold(self, ctx: _Ctx, guard: str, reason_code: str, reason_text: str, streams: Sequence[str] = (),
              requires_human: bool = False, ops: Sequence[Tuple[Any, ...]] = ()) -> Decision:
        return self._decide(ctx, guard, ctx.start_state, reason_code, reason_text, streams,
                            requires_human=requires_human, ops=ops)

    def _pause(self, ctx: _Ctx, guard: str, reason_code: str, reason_text: str,
               streams: Sequence[str] = (), ops: Sequence[Tuple[Any, ...]] = (),
               joint: Optional[str] = None, cancel_pending: bool = True) -> Decision:
        rt = ctx.rt
        rt.resume_state = resume_state_for(ctx.start_state)
        rt.scan_attempts = 0
        pend_ops = list(ops)
        if cancel_pending and self.tracker.pending is not None and not any(o[0] in ("resolve", "cancel") for o in ops):
            pend_ops.append(("cancel",))
        return self._decide(ctx, guard, S.PAUSED, reason_code, reason_text, streams,
                            joint=joint, requires_human=True, ops=pend_ops)

    def _to_fault(self, ctx: _Ctx, guard: str, reason_code: str, reason_text: str, streams: Sequence[str] = (),
                  cancel_pending: bool = False, ops: Sequence[Tuple[Any, ...]] = ()) -> Decision:
        rt = ctx.rt
        rt.resume_state = None
        rt.awaiting_plan_joint = None
        pend_ops = list(ops)
        if cancel_pending and self.tracker.pending is not None and not any(o[0] in ("resolve", "cancel") for o in ops):
            pend_ops.append(("cancel",))
        return self._decide(ctx, guard, S.FAULT, reason_code, reason_text, streams,
                            requires_human=True, ops=pend_ops)

    # ------------------------------------------------------------------ planning helpers
    def _scene_joints(self, rt: RuntimeState) -> List[Dict[str, Any]]:
        scene = rt.held.get("scene")
        return list(scene["candidate_joints"]) if scene else []

    def _next_to_plan(self, rt: RuntimeState) -> Optional[str]:
        joints = self._scene_joints(rt)
        by_id = {j["joint_id"]: j for j in joints}
        cands = [c for c in scene_planning_candidates(joints, set(rt.welded), rt.blocked, self.config)
                 if c not in rt.plan_cache]
        if not cands:
            return None

        def key(jid: str) -> Tuple[int, str]:
            shares = bool(rt.last_welded_endpoints and shares_endpoint(
                joint_endpoints(by_id[jid]), rt.last_welded_endpoints, self.config.adjacent_endpoint_tolerance_m))
            return (1 if shares else 0, jid)

        return sorted(cands, key=key)[0]

    def _geometry_changed(self, rt: RuntimeState, scene: Mapping[str, Any]) -> Optional[str]:
        """Compare a newly accepted scene with the geometry the plans were made for."""
        if rt.plan_geometry is None:
            return None
        new = _geometry(scene)
        if set(new) != set(rt.plan_geometry):
            return f"joint set changed: planned {sorted(rt.plan_geometry)}, now {sorted(new)}"
        tol = self.config.d_replan_m
        for jid, planned in rt.plan_geometry.items():
            for p, q in zip(planned, new[jid]):
                if math.dist(p, q) > tol:
                    return f"{jid} endpoint moved {math.dist(p, q) * 1000:.2f} mm (> d_replan_m {tol * 1000:.2f} mm)"
        return None

    def _reset_plans(self, rt: RuntimeState) -> None:
        rt.plan_cache.clear()
        rt.trajectory_bindings.clear()
        rt.blocked.clear()
        rt.operator_confirmations.clear()
        rt.awaiting_plan_joint = None

    def _choose(self, ctx: _Ctx) -> ChoiceResult:
        rt = ctx.rt
        cell = rt.held.get("cell_state")
        angle = cell["fixture"]["angle_rad"] if cell else None
        choice = choose_next_joint(
            self._scene_joints(rt), set(rt.welded), rt.blocked, rt.plan_cache, set(rt.operator_confirmations),
            rt.last_welded_endpoints, self.config, ctx.inputs.fixture_requirements, angle)
        ctx.choice = choice
        return choice

    # ------------------------------------------------------------------ state handlers
    def _request_timed_out(self, ctx: _Ctx) -> bool:
        issued = ctx.rt.request_issued_at
        if not issued:
            return False
        return (ctx.now - parse_rfc3339(issued)).total_seconds() > self.config.request_timeout_s

    def _scanning(self, ctx: _Ctx) -> Decision:
        rt, cfg = ctx.rt, self.config
        scene = ctx.accepted.get("scene")
        bad_code = bad_text = None
        if "scene" in ctx.rejected:
            r = ctx.rejected["scene"]
            bad_code, bad_text = r.code, f"scene rejected by input gate: {r.message}"
        elif scene is not None:
            ok, code, msg = self.evaluate_scene(scene)
            if ok:
                rt.scan_attempts = 0
                self._reset_plans(rt)
                rt.plan_geometry = _geometry(scene)
                first = self._next_to_plan(rt)
                if first is None:
                    bad_code, bad_text = Reason.NO_ELIGIBLE_JOINTS, "scene is usable but no joint is left to plan"
                else:
                    rt.awaiting_plan_joint = first
                    rt.request_issued_at = format_utc(ctx.now)
                    return self._decide(
                        ctx, "scene_accepted", S.PLANNING, Reason.PLAN_REQUESTED,
                        f"{msg}. Requesting a plan for {first}.", ("scene",), joint=first,
                        timeout_s=cfg.request_timeout_s)
            else:
                bad_code, bad_text = code, msg
        if bad_code:
            rt.scan_attempts += 1
            if rt.scan_attempts <= cfg.scan_retries:
                rt.scan_requested = True
                rt.request_issued_at = format_utc(ctx.now)
                return self._decide(
                    ctx, "scan_request", S.SCANNING, Reason.SCAN_RETRY,
                    f"Bad scan {rt.scan_attempts} of {cfg.scan_retries + 1} ({bad_code}: {bad_text}); "
                    f"retry {rt.scan_attempts} of {cfg.scan_retries}.", ("scene",), timeout_s=cfg.request_timeout_s)
            return self._pause(ctx, "scan_unrecoverable", Reason.SCAN_RETRIES_EXHAUSTED,
                               f"Scan failed {rt.scan_attempts} times ({cfg.scan_retries} retries used); last "
                               f"problem {bad_code}: {bad_text}. Human review required.", ("scene",))
        if not rt.scan_requested:
            rt.scan_requested = True
            rt.request_issued_at = format_utc(ctx.now)
            return self._decide(ctx, "scan_request", S.SCANNING, Reason.START_SCAN,
                                "Requesting perception scan", (), timeout_s=cfg.request_timeout_s)
        if self._request_timed_out(ctx):
            return self._pause(ctx, "scan_unrecoverable", Reason.REQUEST_TIMEOUT,
                               f"No scene within request_timeout_s {cfg.request_timeout_s}s")
        return self._hold(ctx, "awaiting_scene", Reason.AWAITING_SCENE, "Waiting for Team 5 scene")

    def _planning(self, ctx: _Ctx) -> Decision:
        rt, cfg = ctx.rt, self.config
        scene = ctx.accepted.get("scene")
        if scene is not None:
            why = self._geometry_changed(rt, scene)
            if why:
                return self._start_replan(ctx, "scene_geometry_changed", why)
        if "trajectory" in ctx.rejected:
            r = ctx.rejected["trajectory"]
            return self._pause(ctx, "plan_unrecoverable", Reason.INPUT_REJECTED,
                               f"trajectory rejected by input gate: {r.code}: {r.message}", ("scene",))
        traj = ctx.new_trajectory
        if traj is not None:
            tid = traj["trajectory_id"]
            joint = rt.awaiting_plan_joint
            if tid in rt.seen_trajectory_ids:
                ctx.notes.append(f"{Reason.TRAJECTORY_ID_REUSED}: {tid} already used; ignored")
            elif joint is None:
                ctx.notes.append(f"unsolicited trajectory {tid}: no plan request outstanding; ignored")
            else:
                rt.seen_trajectory_ids.append(tid)
                rt.trajectory_bindings[tid] = joint
                rt.awaiting_plan_joint = None
                ok, code, msg = trajectory_eligibility(traj, cfg)
                if ok:
                    rt.plan_cache[joint] = traj
                    ctx.notes.append(f"{joint}: trajectory {tid} accepted")
                else:
                    rt.blocked[joint] = code
                    ctx.notes.append(f"{joint}: trajectory {tid} unusable, joint blocked: {code}: {msg}")
                nxt = self._next_to_plan(rt)
                if nxt:
                    rt.awaiting_plan_joint = nxt
                    rt.request_issued_at = format_utc(ctx.now)
                    return self._decide(
                        ctx, "plan_next_joint", S.PLANNING, Reason.PLAN_NEXT_JOINT,
                        f"Trajectory {tid} for {joint}: {code if not ok else 'accepted'}. Requesting plan for {nxt}.",
                        ("scene",), trajectory_id=tid, joint=nxt, timeout_s=cfg.request_timeout_s)
                if rt.plan_cache:
                    return self._decide(
                        ctx, "plan_set_complete", S.VALIDATING, Reason.PLAN_SET_COMPLETE,
                        f"Planning finished: {sorted(rt.plan_cache)} planned, blocked: {dict(sorted(rt.blocked.items()))}",
                        ("scene",), trajectory_id=tid)
                return self._pause(ctx, "plan_unrecoverable", Reason.ALL_JOINTS_BLOCKED,
                                   f"No usable trajectory: blocked {dict(sorted(rt.blocked.items()))}",
                                   ("scene",))
        if self._request_timed_out(ctx):
            return self._pause(ctx, "plan_unrecoverable", Reason.REQUEST_TIMEOUT,
                               f"No trajectory within request_timeout_s {cfg.request_timeout_s}s")
        return self._hold(ctx, "awaiting_trajectory", Reason.AWAITING_TRAJECTORY,
                          f"Waiting for Team 6 trajectory for {rt.awaiting_plan_joint}", ("scene",))

    def _start_replan(self, ctx: _Ctx, guard: str, why: str) -> Decision:
        """PLANNING/VALIDATING -> REPLANNING on a scene geometry change: everything planned is obsolete."""
        rt = ctx.rt
        scene = rt.held["scene"]
        self._reset_plans(rt)
        rt.plan_geometry = _geometry(scene)
        rt.replan_target = None
        return self._decide(ctx, guard, S.REPLANNING, Reason.SCENE_GEOMETRY_CHANGED,
                            f"Scene geometry changed since planning ({why}); cached plans and weld-intent "
                            "confirmations discarded.", ("scene",))

    def _validating(self, ctx: _Ctx) -> Decision:
        rt = ctx.rt
        scene = ctx.accepted.get("scene")
        if scene is not None:
            why = self._geometry_changed(rt, scene)
            if why:
                return self._start_replan(ctx, "scene_geometry_changed", why)
        choice = self._choose(ctx)
        rt.blocked.update(choice.new_blocked)
        if choice.outcome == "SELECTED":
            j = choice.selected
            return self._decide(ctx, "joint_selected", S.READY, Reason.JOINT_SELECTED, choice.reason_text,
                                ("scene",), trajectory_id=rt.plan_cache[j]["trajectory_id"], joint=j,
                                traj_ref=rt.plan_cache[j]["trajectory_id"])
        code = Reason.WELD_INTENT_UNCONFIRMED if choice.outcome == "PAUSE_INTENT" else Reason.ALL_JOINTS_BLOCKED
        return self._pause(ctx, "no_eligible_joint", code, choice.reason_text, ("scene",))

    def _gates(self, ctx: _Ctx, joint: str) -> Optional[Tuple[str, str]]:
        """Hard gates E1..E7 for execute_weld / rotate_fixture. First failure wins; all results are logged."""
        rt, cfg = ctx.rt, self.config
        failure: Optional[Tuple[str, str]] = None

        def gate(name: str, fail: Optional[Tuple[str, str]]) -> None:
            nonlocal failure
            ctx.gates.append({"gate": name, "ok": fail is None, "code": fail[0] if fail else "PASS",
                              "message": fail[1] if fail else ""})
            if fail and failure is None:
                failure = fail

        scene = rt.held.get("scene")
        e1 = None
        if scene is None or scene.get("calibration_status") != "VERIFIED":
            e1 = (Reason.CALIBRATION_UNVERIFIED,
                  f"calibration_status is {scene.get('calibration_status') if scene else 'NOT_AVAILABLE'}; must be VERIFIED")
        gate("E1_calibration_verified", e1)

        gate("E2_inputs_gated_and_fresh", self._required_cell_state(ctx))

        j = next((x for x in self._scene_joints(rt) if x["joint_id"] == joint), None)
        e3 = None
        # defence in depth, unreachable today because _ready only calls _gates for the joint the chooser selected,
        # and choose_next_joint (same scene, same confirmations, same cfg, same cycle) selects a joint only if
        # intent_confirmed() is True for it and it is in the scene. Kept so the gate list stays complete and
        # independent of the chooser.
        if j is None or not intent_confirmed(j, set(rt.operator_confirmations), cfg):
            e3 = (Reason.WELD_INTENT_UNCONFIRMED, f"weld intent for {joint} is not confirmed")
        gate("E3_weld_intent_confirmed", e3)

        e4 = None
        traj = rt.plan_cache.get(joint)
        if traj is None:
            e4 = (Reason.TRAJECTORY_MISMATCH, f"no cached trajectory for {joint}")
        elif rt.trajectory_bindings.get(traj["trajectory_id"]) != joint:
            e4 = (Reason.TRAJECTORY_MISMATCH,
                  f"trajectory {traj['trajectory_id']} is not bound to {joint} (stale or foreign id)")
        elif not trajectory_eligibility(traj, cfg)[0]:
            e4 = trajectory_eligibility(traj, cfg)[1:]
        elif scene is not None and self._geometry_changed(rt, scene):
            e4 = (Reason.SCENE_GEOMETRY_CHANGED, "scene no longer matches the geometry that was planned: "
                  + str(self._geometry_changed(rt, scene)))
        gate("E4_trajectory_valid_and_matches_scene", e4)

        e5 = None
        cell = rt.held.get("cell_state")
        if cell is None:
            e5 = (Reason.REQUIRED_INPUT_MISSING, "no cell_state")
        else:
            ok, code, msg = self.evaluate_cell_readiness(cell)
            if not ok:
                e5 = (code, msg)
        gate("E5_clamps_fixture_locked_robot_idle_plc_ok", e5)

        e6 = None
        if self.tracker.pending is not None:
            e6 = (Reason.PENDING_COMMAND_UNRESOLVED, f"command {self.tracker.pending.decision_id} is still unresolved")
        gate("E6_no_pending_command", e6)

        e7 = self._advisory_stop(ctx, traj["trajectory_id"] if traj else None)
        gate("E7_advisory_not_a_stop_reason", e7)
        return failure

    def _advisory_stop(self, ctx: _Ctx, trajectory_id: Optional[str]) -> Optional[Tuple[str, str]]:
        rt, cfg = ctx.rt, self.config
        corr = rt.held.get("correction")
        if corr and self._fresh(ctx, "correction") and corr["trajectory_id"] == trajectory_id:
            if corr["action_requested"] in ("REQUEST_PAUSE", "REQUEST_REPLAN") or corr["within_limits"] is False:
                return Reason.ADVISORY_STOP_ACTIVE, (
                    f"Team 4 correction {corr['seq']} asks {corr['action_requested']} "
                    f"(within_limits={corr['within_limits']})")
        pf = rt.held.get("process_feedback")
        if pf and cfg.anomaly_pause_enabled and self._fresh(ctx, "process_feedback"):
            if pf["data_quality"]["status"] not in ("STALE", "INVALID") and \
                    pf["anomaly"]["status"] == "ANOMALY" and pf["supervisory_team1"]["alert"] is True:
                return Reason.ADVISORY_STOP_ACTIVE, f"Team 3 anomaly alert active (seq {pf['seq']})"
        return None

    def _ready(self, ctx: _Ctx) -> Decision:
        rt, cfg = ctx.rt, self.config
        choice = self._choose(ctx)
        rt.blocked.update(choice.new_blocked)
        if choice.outcome == "COMPLETE":
            return self._decide(ctx, "all_joints_welded", S.COMPLETE, Reason.JOB_COMPLETE,
                                choice.reason_text, ("scene", "cell_state"))
        if choice.outcome != "SELECTED":
            code = Reason.WELD_INTENT_UNCONFIRMED if choice.outcome == "PAUSE_INTENT" else Reason.ALL_JOINTS_BLOCKED
            return self._pause(ctx, "gate_failed", code, choice.reason_text, ("scene", "cell_state"))
        joint = choice.selected
        failure = self._gates(ctx, joint)
        traj_id = rt.plan_cache[joint]["trajectory_id"]
        if failure:
            code, msg = failure
            return self._pause(ctx, "gate_failed", code, f"execute blocked for {joint}: {msg}",
                               ("scene", "cell_state"), joint=joint)
        rt.active_joint, rt.active_trajectory_id = joint, traj_id
        rt.active_revision = cfg.initial_trajectory_revision
        streams = ("scene", "cell_state", "process_feedback", "correction")
        if choice.needs_rotation:
            return self._decide(
                ctx, "gates_passed_rotate", S.EXECUTING, Reason.FIXTURE_ROTATION_REQUIRED,
                f"All gates pass. {choice.reason_text}", streams, trajectory_id=traj_id, joint=joint,
                traj_ref=traj_id, fixture_angle=choice.rotate_to_rad, timeout_s=cfg.command_timeout_default_s)
        return self._decide(
            ctx, "gates_passed", S.EXECUTING, Reason.TRAJECTORY_VALIDATED_CELL_READY,
            f"All hard gates E1-E7 pass. {choice.reason_text}", streams, trajectory_id=traj_id,
            joint=joint, traj_ref=traj_id, timeout_s=cfg.command_timeout_default_s)

    def _executing(self, ctx: _Ctx) -> Decision:
        rt, cfg = ctx.rt, self.config
        streams = ("scene", "cell_state", "process_feedback", "correction")
        pend = self.tracker.pending
        problem = self._required_cell_state(ctx)
        if problem:
            return self._pause(ctx, "input_unusable", problem[0], f"Required input unusable in EXECUTING: {problem[1]}",
                               ("cell_state",), joint=rt.active_joint)
        if pend is None:
            return self._pause(ctx, "input_unusable", Reason.NO_PENDING_COMMAND_IN_EXECUTING,
                               "EXECUTING but no command is pending", ("cell_state",), joint=rt.active_joint)
        cell = rt.held["cell_state"]
        a = self.tracker.assess(cell["last_command"], ctx.now)
        if a.id_mismatch:
            ctx.notes.append(f"{Reason.COMMAND_ID_MISMATCH_LOGGED}: {a.message}; not used for advancement")
        tid, jid = pend.trajectory_id, pend.joint_id

        if a.outcome == Outcome.FAILED:
            return self._pause(ctx, "command_failed", Reason.COMMAND_FAILED_PAUSE,
                               f"Command {pend.decision_id} failed: {a.message}", ("cell_state",),
                               ops=[("resolve", Outcome.FAILED)], joint=jid)
        if a.outcome == Outcome.TIMED_OUT:
            count = self.tracker.timeout_count + 1
            if count >= cfg.timeouts_before_fault:
                return self._to_fault(ctx, "repeated_timeout", Reason.COMMAND_TIMEOUT_FAULT,
                                      f"Command {pend.decision_id} timed out ({a.message}); consecutive timeout "
                                      f"{count} of {cfg.timeouts_before_fault}", ("cell_state",),
                                      ops=[("resolve", Outcome.TIMED_OUT)])
            return self._pause(ctx, "command_timeout", Reason.COMMAND_TIMEOUT_PAUSE,
                               f"Command {pend.decision_id} timed out ({a.message}); timeout {count} of "
                               f"{cfg.timeouts_before_fault}", ("cell_state",),
                               ops=[("resolve", Outcome.TIMED_OUT)], joint=jid)
        if a.outcome == Outcome.COMPLETED:
            return self._completed(ctx, pend, streams)

        # --- command still in progress: advisory checks (Team 3 / Team 4) ---
        ops: List[Tuple[Any, ...]] = [("observe", a.observed_status)]
        pf_pause = self._process_pause(ctx)
        if pf_pause:
            return self._pause(ctx, "process_anomaly", pf_pause[0], pf_pause[1], streams, joint=jid)
        corr = ctx.accepted.get("correction")
        if corr is not None:
            if (corr["trajectory_id"], corr["trajectory_revision"], corr["joint_id"]) != (
                    rt.active_trajectory_id, rt.active_revision, rt.active_joint):
                ctx.notes.append(
                    f"{Reason.CORRECTION_MISMATCH}: correction {corr['seq']} is for "
                    f"{corr['trajectory_id']}/rev {corr['trajectory_revision']}/{corr['joint_id']}, active is "
                    f"{rt.active_trajectory_id}/rev {rt.active_revision}/{rt.active_joint}; ignored")
            else:
                dec = self._correction_decision(ctx, corr, streams)
                if dec:
                    return dec
        elif "correction" in ctx.rejected:
            r = ctx.rejected["correction"]
            ctx.notes.append(f"correction rejected by input gate ({r.code}); ignored")
        return self._hold(ctx, "awaiting_command", Reason.WAITING_FOR_COMMAND,
                          f"Waiting for completion of {pend.decision_id} ({a.message})", streams, ops=ops)

    def _process_pause(self, ctx: _Ctx) -> Optional[Tuple[str, str]]:
        cfg = self.config
        pf = ctx.accepted.get("process_feedback")
        if "process_feedback" in ctx.rejected:
            r = ctx.rejected["process_feedback"]
            ctx.notes.append(f"process_feedback rejected by input gate ({r.code}); advisory ignored")
            if cfg.pause_on_process_data_degraded:
                return Reason.PROCESS_DATA_DEGRADED, f"Team 3 data rejected ({r.code}) and pause_on_process_data_degraded is set"
            return None
        if pf is None:
            return None
        dq = pf["data_quality"]["status"]
        if dq in ("STALE", "INVALID", "DEGRADED"):
            ctx.notes.append(f"process data_quality {dq}: advisory ignored, not gated on")
            if cfg.pause_on_process_data_degraded:
                return Reason.PROCESS_DATA_DEGRADED, f"Team 3 data_quality is {dq} and pause_on_process_data_degraded is set"
            return None
        if pf["anomaly"]["status"] == "NOT_AVAILABLE" and pf["predictions"]["status"] == "NOT_AVAILABLE":
            ctx.notes.append("process: NOT_AVAILABLE (unknown; never treated as good quality)")
            return None
        if pf["anomaly"]["status"] == "ANOMALY" and pf["supervisory_team1"]["alert"] is True:
            if cfg.anomaly_pause_enabled:
                return Reason.PROCESS_ANOMALY_ALERT, (
                    f"Team 3 anomaly alert (seq {pf['seq']}, {pf['supervisory_team1']['reason_code']}); human review")
            ctx.notes.append("Team 3 anomaly alert ignored: anomaly_pause_enabled is false")
        return None

    def _correction_decision(self, ctx: _Ctx, corr: Mapping[str, Any], streams: Sequence[str]) -> Optional[Decision]:
        """Team 4 correction during EXECUTING. A correction is NEVER forwarded to execution here."""
        rt, cfg = ctx.rt, self.config
        ok, code, msg = self.evaluate_correction(corr)
        norm = _norm(corr["measurement"]["deviation_m"])
        ctx.notes.append(f"correction {corr['seq']}: {code} (deviation {norm * 1000:.3f} mm)")
        if code in (Reason.REPLAN_REQUESTED, Reason.DEVIATION_ABOVE_REPLAN_LIMIT):
            jid = rt.active_joint
            if rt.replan_counts.get(jid, 0) >= cfg.replans_before_block:
                return self._pause(ctx, "correction_pause", Reason.REPLAN_LIMIT_EXCEEDED,
                                   f"{jid} already replanned {rt.replan_counts.get(jid, 0)} times "
                                   f"(replans_before_block {cfg.replans_before_block}); human review. Trigger: {msg}",
                                   streams, joint=jid)
            rt.replan_counts[jid] = rt.replan_counts.get(jid, 0) + 1
            rt.replan_target = jid
            rt.plan_cache.pop(jid, None)
            rt.active_joint = rt.active_trajectory_id = rt.active_revision = None
            return self._decide(ctx, "replan_requested", S.REPLANNING, code,
                                f"{msg} (deviation {norm * 1000:.2f} mm). Replanning {jid}.", streams,
                                joint=jid, ops=[("cancel",)])
        if code in (Reason.PAUSE_REQUESTED, Reason.OFFSET_EXCEEDS_LIMITS, Reason.CORRECTION_INVALID):
            return self._pause(ctx, "correction_pause", code, msg, streams, joint=rt.active_joint)
        return None  # CORRECTION_BOUNDED / NO_CORRECTION: logged only, state unchanged

    def _completed(self, ctx: _Ctx, pend: Any, streams: Sequence[str]) -> Decision:
        rt = ctx.rt
        ops: List[Tuple[Any, ...]] = [("resolve", Outcome.COMPLETED)]
        jid, tid = pend.joint_id, pend.trajectory_id
        if pend.action == Action.EXECUTE_WELD and jid:
            # defence in depth, unreachable today because rt.welded is appended only here and in the restart
            # resolution in _paused, and each of those also resolves the single pending command; a command is
            # therefore never completed for a joint that is already welded. The check keeps the list free of duplicates.
            if jid not in rt.welded:
                rt.welded.append(jid)
            j = next((x for x in self._scene_joints(rt) if x["joint_id"] == jid), None)
            if j:
                rt.last_welded_endpoints = [list(j["start_point_m"]), list(j["end_point_m"])]
            rt.plan_cache.pop(jid, None)
        rt.active_joint = rt.active_trajectory_id = rt.active_revision = None
        choice = self._choose(ctx)
        rt.blocked.update(choice.new_blocked)
        if choice.outcome == "COMPLETE":
            return self._decide(ctx, "command_completed_all_welded", S.COMPLETE, Reason.WELD_COMPLETED_SUCCESSFULLY,
                                f"Command {pend.decision_id} confirmed completed by Team 2; all joints welded. "
                                + choice.reason_text, streams, joint=jid, traj_ref=tid, ops=ops)
        return self._decide(ctx, "command_completed_joints_remain", S.READY, Reason.COMMAND_COMPLETED_JOINTS_REMAIN,
                            f"Command {pend.decision_id} confirmed completed by Team 2; joints remain. "
                            + choice.reason_text, streams, joint=jid, traj_ref=tid, ops=ops)

    def _replanning(self, ctx: _Ctx) -> Decision:
        rt, cfg = ctx.rt, self.config
        target = rt.replan_target
        if target and (target in rt.welded or target in rt.blocked):
            # defence in depth, unreachable today because replan_target is set in the same step that makes the joint
            # active-and-unwelded, nothing between that step and this one welds or blocks a joint, and this handler
            # clears it on entry. Falls back to the next joint that still needs a plan.
            target = None
        if target is None:
            target = self._next_to_plan(rt)
        rt.replan_target = None
        if target is None:
            return self._pause(ctx, "nothing_to_replan", Reason.NOTHING_TO_REPLAN,
                               "No joint left to plan after replan request; human review", ("scene",))
        rt.awaiting_plan_joint = target
        rt.request_issued_at = format_utc(ctx.now)
        return self._decide(ctx, "replan_issue", S.PLANNING, Reason.REPLAN_ISSUED,
                            f"Replan: requesting a new plan for {target}", ("scene",), joint=target,
                            timeout_s=cfg.request_timeout_s)

    def _paused(self, ctx: _Ctx) -> Decision:
        rt, cfg = ctx.rt, self.config
        op = ctx.inputs.operator
        # An unresolved command left by a restart is resolved from Team 2's next cell_state, never replayed.
        pend = self.tracker.pending
        if pend is not None:
            cell = rt.held.get("cell_state")
            a = self.tracker.assess(cell["last_command"] if cell and self._fresh(ctx, "cell_state") else None, ctx.now)
            if a.outcome == Outcome.COMPLETED:
                if pend.action == Action.EXECUTE_WELD and pend.joint_id and pend.joint_id not in rt.welded:
                    rt.welded.append(pend.joint_id)
                return self._hold(ctx, "awaiting_human", Reason.PENDING_RESOLVED_AFTER_RESTART,
                                  f"Pending {pend.decision_id} reported completed by Team 2", ("cell_state",),
                                  True, ops=[("resolve", Outcome.COMPLETED)])
            if a.outcome == Outcome.FAILED:
                return self._hold(ctx, "awaiting_human", Reason.PENDING_RESOLVED_AFTER_RESTART,
                                  f"Pending {pend.decision_id} reported failed by Team 2: {a.message}",
                                  ("cell_state",), True, ops=[("resolve", Outcome.FAILED)])
            if a.outcome == Outcome.TIMED_OUT:
                return self._hold(ctx, "awaiting_human", Reason.PENDING_RESOLVED_AFTER_RESTART,
                                  f"Pending {pend.decision_id} has no confirmed outcome ({a.message}); cancelled, "
                                  "joint stays unwelded for human review", ("cell_state",), True, ops=[("cancel",)])
            return self._hold(ctx, "awaiting_human", Reason.RESUME_BLOCKED,
                              f"Resume blocked: command {pend.decision_id} unresolved ({a.message})",
                              ("cell_state",), True)
        if op.resume_by:
            blocker = None
            problem = self._required_cell_state(ctx)
            if problem:
                blocker = f"resume needs a fresh, accepted cell_state: {problem[1]}"
            elif rt.resume_state not in RESUME_TARGETS:
                blocker = f"no stored safe state to resume to ({rt.resume_state})"
            if blocker:
                return self._hold(ctx, "awaiting_human", Reason.RESUME_BLOCKED, f"Resume by {op.resume_by} refused: {blocker}",
                                  ("cell_state",), True)
            target = rt.resume_state
            rt.resume_state = None
            rt.scan_attempts = 0
            rt.scan_requested = False
            rt.request_issued_at = format_utc(ctx.now)
            return self._decide(ctx, "human_resume", target, Reason.RESUME_CONFIRMED,
                                f"Explicit human resume confirmed by {op.resume_by}; returning to {target.value}",
                                ("cell_state",), requires_human=False)
        return self._hold(ctx, "awaiting_human", Reason.AWAITING_HUMAN_RESUME,
                          "Paused; waiting for explicit human resume confirmation", ("cell_state",), True)

    def _fault(self, ctx: _Ctx) -> Decision:
        rt = ctx.rt
        op = ctx.inputs.operator
        if op.reset_by:
            problem = self._required_cell_state(ctx)
            fault = _fault_evidence(rt.held.get("cell_state"))
            if problem or fault or ctx.rejected_fault_evidence:
                why = problem[1] if problem else f"safety still shows: {fault or 'fault evidence'}"
                return self._hold(ctx, "fault_latched", Reason.RESET_BLOCKED,
                                  f"Reset by {op.reset_by} refused: {why}", ("cell_state",), True)
            self._reset_plans(rt)
            rt.resume_state = None
            rt.scan_attempts = 0
            rt.scan_requested = True
            rt.replan_target = None
            rt.request_issued_at = format_utc(ctx.now)
            return self._decide(ctx, "human_reset", S.SCANNING, Reason.FAULT_RESET_CONFIRMED,
                                f"Explicit human reset by {op.reset_by} with fresh, safe cell_state; rescanning",
                                ("cell_state",), timeout_s=self.config.request_timeout_s,
                                ops=[("clear_timeouts",)])
        return self._hold(ctx, "fault_latched", Reason.FAULT_LATCHED,
                          "FAULT latched; nothing automatic leaves FAULT. Human reset required",
                          ("cell_state",), True)

    # ------------------------------------------------------------------ guards (hardened; return shape unchanged)
    def evaluate_scene(self, scene: Dict[str, Any]) -> Tuple[bool, str, str]:
        """Guard: Team 5 scene. Checks every candidate joint (valid, status, confidence), not just the first."""
        if not scene.get("valid", False):
            return False, Reason.SCENE_DATA_INVALID, "Scene payload marked invalid by producer"
        if scene.get("calibration_status") != "VERIFIED":
            return (False, Reason.CALIBRATION_UNVERIFIED,
                    f"Camera calibration is {scene.get('calibration_status')}; cannot plan on unverified frame")
        joints = scene.get("candidate_joints", [])
        if not joints:
            return False, Reason.NO_CANDIDATE_JOINTS, "Vision pipeline returned zero candidate weld joints"
        live = [j for j in joints if j.get("valid") is True and not is_dismissed(j)]
        if not live:
            return (False, Reason.NO_ELIGIBLE_JOINTS,
                    "No candidate joint is both valid and not REJECTED by the producer")
        ok = [j for j in live if j.get("confidence", 0.0) >= self.config.min_joint_confidence]
        if not ok:
            best = max(j.get("confidence", 0.0) for j in live)
            return (False, Reason.LOW_GEOMETRY_CONFIDENCE,
                    f"Best candidate confidence {best} is below {self.config.min_joint_confidence:.2f} threshold")
        return True, Reason.SCENE_VALIDATED, "Valid candidate seam found with verified calibration"

    def evaluate_trajectory(self, trajectory: Dict[str, Any]) -> Tuple[bool, str, str]:
        """Guard: Team 6 trajectory. See sequencer.trajectory_eligibility for the full rule set."""
        return trajectory_eligibility(trajectory, self.config)

    def evaluate_cell_readiness(self, cell_state: Dict[str, Any]) -> Tuple[bool, str, str]:
        """Guard: Team 2 cell state before authorising execution (robot must be idle; 'ready' is not a schema value)."""
        if not cell_state.get("valid", False):
            return False, Reason.CELL_STATE_INVALID, "Cell state marked invalid"
        safety = cell_state.get("safety", {})
        robot = cell_state.get("robot", {})
        faults = safety.get("faults") or []
        if (safety.get("estop_active", True) or not safety.get("plc_ok", False) or faults
                or robot.get("robot_state") == "fault"):
            return (False, Reason.SAFETY_INTERLOCK_FAULT,
                    f"Safety fault active: estop={safety.get('estop_active')} plc_ok={safety.get('plc_ok')} "
                    f"robot_state={robot.get('robot_state')} faults={', '.join(map(str, faults))}")
        if cell_state.get("clamps", {}).get("state") != "locked":
            return (False, Reason.CLAMPS_NOT_LOCKED,
                    f"Clamps state is {cell_state.get('clamps', {}).get('state')}; must be locked")
        if cell_state.get("fixture", {}).get("state") != "locked":
            return (False, Reason.FIXTURE_NOT_LOCKED,
                    f"Fixture state is {cell_state.get('fixture', {}).get('state')}; must be locked")
        if robot.get("robot_state") != "idle":
            return False, Reason.ROBOT_NOT_IDLE, f"Robot state is {robot.get('robot_state')}; expected idle"
        return True, Reason.CELL_READY, "Cell state, interlocks, clamps and fixtures verified ready"

    def evaluate_acknowledgement(self, cell_state: Dict[str, Any], expected_id: str) -> Tuple[bool, str, str]:
        """Guard: command lifecycle. accepted / in_progress / timed_out / unknown are NOT completion."""
        last = cell_state.get("last_command", {})
        cmd_id, status = last.get("decision_id"), last.get("status")
        if cmd_id != expected_id:
            return (False, Reason.COMMAND_ID_MISMATCH,
                    f"Expected acknowledgement for {expected_id}, but received {cmd_id}")
        if status == "completed":
            return True, Reason.COMMAND_COMPLETED, f"Command {cmd_id} successfully acknowledged and completed"
        if status == "failed":
            return False, Reason.COMMAND_EXECUTION_FAILED, last.get("message", "Command execution failed in cell")
        if status == "timed_out":
            return False, Reason.COMMAND_TIMED_OUT, f"Command {cmd_id} timed out in the cell"
        if status in ("accepted", "in_progress"):
            return False, Reason.COMMAND_IN_PROGRESS, f"Command {cmd_id} is still {status}"
        return False, Reason.COMMAND_STATUS_UNKNOWN, f"Command {cmd_id} has unknown status {status!r}"

    def evaluate_correction(self, correction: Dict[str, Any]) -> Tuple[bool, str, str]:
        """Guard: Team 4 proposal. ok=True means 'bounded; may be sent to Team 6 for revalidation', never 'execute it'."""
        if not correction.get("valid", False):
            return False, Reason.CORRECTION_INVALID, "Correction data marked invalid"
        action = correction.get("action_requested")
        if action == "REQUEST_REPLAN":
            return False, Reason.REPLAN_REQUESTED, correction.get("reason", "Team 4 requested replan due to deviation")
        if action == "REQUEST_PAUSE":
            return False, Reason.PAUSE_REQUESTED, correction.get("reason", "Team 4 requested pause")
        if not correction.get("within_limits", False):
            return False, Reason.OFFSET_EXCEEDS_LIMITS, "Correction offset exceeds allowable limits envelope"
        dev = (correction.get("measurement") or {}).get("deviation_m")
        if dev is not None and _norm(dev) > self.config.d_replan_m:
            return (False, Reason.DEVIATION_ABOVE_REPLAN_LIMIT,
                    f"Deviation {_norm(dev) * 1000:.2f} mm exceeds Team 1 backstop d_replan_m "
                    f"{self.config.d_replan_m * 1000:.2f} mm")
        if action == "NO_CORRECTION":
            return True, Reason.NO_CORRECTION, "Team 4 proposes no correction"
        return True, Reason.CORRECTION_BOUNDED, "Correction proposal is bounded and valid for revalidation"

    # ------------------------------------------------------------------ legacy decision builder
    def build_decision(
        self, action: str, next_state: SupervisoryState, reason_code: str, reason_text: str,
        inputs_used: Dict[str, Any], target_joint: Optional[str] = None, target_traj: Optional[str] = None,
        fixture_angle: Optional[float] = None, requires_human: bool = False, timeout_s: float = 60.0,
        now: Optional[dt.datetime] = None,
    ) -> Dict[str, Any]:
        """Legacy API (kept for existing callers). Unlike before it refuses transitions that are not
        in the table. It applies the state change itself; prefer step()/apply().
        Uses the injected clock (wall clock only if none was injected)."""
        next_state = SupervisoryState(next_state)
        cur = self.rt.state
        hold = next_state == cur and action == Action.NO_OP
        if not hold and not legal(cur, next_state):
            self.log.append({"kind": "event", "event": Reason.ILLEGAL_TRANSITION, "t": format_utc(now or self._clock()),
                             "from_state": cur.value, "to_state": next_state.value, "action": action,
                             "reason_code": reason_code})
            raise IllegalTransition(f"{cur.value} -> {next_state.value} is not a legal transition")
        decision_id, seq = self.tracker.peek_next()
        payload = {
            "schema_version": "0.1", "producer": "team1", "timestamp": format_utc(now or self._clock()),
            "seq": seq, "frame_id": "robot_base", "valid": True, "decision_id": decision_id,
            "state": cur.value, "next_state": next_state.value, "action": action,
            "target": {"joint_id": target_joint, "trajectory_ref": target_traj, "fixture_angle_rad": fixture_angle},
            "reason_code": reason_code, "reason_text": reason_text, "inputs_used": inputs_used,
            "requires_human": requires_human, "timeout_s": float(timeout_s),
        }
        errs = list(self._decision_validator.iter_errors(payload))
        if errs:
            raise DecisionSchemaError(errs[0].message)
        self.tracker.commit_decision(decision_id, seq)
        self.active_decision_id = decision_id
        self.transition_log.append({
            "from_state": cur.value, "to_state": next_state.value, "decision_id": decision_id,
            "reason_code": reason_code, "timestamp": payload["timestamp"], "transition_id": None})
        self.rt.state = next_state
        self._persist()
        self.log.append({"kind": "decision", "t": payload["timestamp"], "transition_id": None,
                         "guard": Reason.LEGACY_DECISION, "decision": payload, "gates": [], "notes": [],
                         "thresholds": self.config.thresholds(), "candidates": [], "criterion": None})
        return payload
