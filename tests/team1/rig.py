"""A small producer-side simulator for driving the supervisor in tests (injected clock, auto seq)."""

import copy
import dataclasses

from src.team1_autonomy.config import SupervisorConfig
from src.team1_autonomy.supervisor import OperatorInput, StepInputs, SupervisorStateMachine
from src.team1_autonomy.validation import make_format_checker
from tests.team1 import helpers as h

import json
import os
from jsonschema import Draft7Validator

with open(os.path.join(h.PKG_ROOT, "integration", "schemas", "decision.schema.json")) as _fh:
    _DECISION_VALIDATOR = Draft7Validator(json.load(_fh), format_checker=make_format_checker())


def cfg(**kw):
    return dataclasses.replace(SupervisorConfig(state_file=None, log_file=None), **kw)


A = h.joint("A", (0.40, 0.00, 0.8), (0.50, 0.00, 0.8), intent=False)
B = h.joint("B", (0.50, 0.005, 0.8), (0.60, 0.00, 0.8), intent=False)   # adjacent to A (shares a corner)
C = h.joint("C", (0.40, 0.30, 0.8), (0.50, 0.30, 0.8), intent=False)    # far from both


class Rig:
    def __init__(self, config=None, supervisor=None, start=h.T0):
        self.sup = supervisor or SupervisorStateMachine(config=config or cfg())
        self.now = start
        self.seqs = {}
        self.history = []   # decision payloads, in order
        self.decisions = []
        self.cell_kw = {}

    # ---- payload factories (stamped with the rig clock, auto seq) ----
    def _seq(self, stream):
        self.seqs[stream] = self.seqs.get(stream, 0) + 1
        return self.seqs[stream]

    def cell(self, **kw):
        merged = {**self.cell_kw, **kw}
        return h.cell_state(self.now, seq=self._seq("cell_state"), **merged)

    def scene(self, joints=None, **kw):
        return h.scene(self.now, seq=self._seq("scene"), joints=joints if joints is not None else [copy.deepcopy(A)], **kw)

    def traj(self, traj_id, duration=14.0, **val):
        return h.trajectory(self.now, traj_id=traj_id, duration=duration, **val)

    def pf(self, **kw):
        return h.process_feedback(self.now, seq=self._seq("process_feedback"), **kw)

    def corr(self, **kw):
        return h.correction(self.now, seq=self._seq("correction"), **kw)

    # ---- driving ----
    def go(self, scene=None, trajectory=None, cell="auto", pf=None, corr=None, resume=None, reset=None,
           dt=0.1, fixture_requirements=None, **cell_kw):
        self.now = self.now + h.dt.timedelta(seconds=dt)
        if cell == "auto":
            cell = self.cell(**cell_kw)
        elif cell is False:
            cell = None
        inputs = StepInputs(scene=scene, trajectory=trajectory, cell_state=cell, process_feedback=pf,
                            correction=corr, operator=OperatorInput(resume_by=resume, reset_by=reset),
                            fixture_requirements=fixture_requirements or {})
        d = self.sup.step(inputs, self.now)
        errs = list(_DECISION_VALIDATOR.iter_errors(d.payload))
        assert not errs, errs
        self.sup.apply(d)
        self.history.append(d.payload)
        self.decisions.append(d)
        return d.payload

    @property
    def state(self):
        return self.sup.state.value

    @property
    def last(self):
        return self.history[-1]

    def confirm(self, *joint_ids, operator="op1"):
        for j in joint_ids:
            self.sup.confirm_weld_intent(j, operator, self.now)

    def drive_to_validating_or_ready(self, joints, confirm=True, durations=None, **val):
        """SCANNING -> request_scan -> scene -> plan every joint. Stops after the PLANNING->VALIDATING decision."""
        durations = durations or {}
        self.go()  # request_scan
        d = self.go(scene=self.scene(joints))
        assert d["next_state"] == "PLANNING", d
        if confirm:
            self.confirm(*[j["joint_id"] for j in joints])
        while d["next_state"] == "PLANNING":
            jid = d["target"]["joint_id"]
            d = self.go(trajectory=self.traj(f"traj_{jid}", durations.get(jid, 14.0), **val))
        return d

    def drive_to_ready(self, joints, confirm=True, durations=None, **val):
        d = self.drive_to_validating_or_ready(joints, confirm, durations, **val)
        assert d["next_state"] == "VALIDATING", d
        d = self.go()
        assert d["next_state"] == "READY", d
        return d

    def drive_to_executing(self, joints, **kw):
        self.drive_to_ready(joints, **kw)
        d = self.go()
        assert d["action"] == "execute_weld", d
        return d

    def complete(self, decision, status="completed", **extra):
        return self.go(last_id=decision["decision_id"], last_status=status, **extra)
