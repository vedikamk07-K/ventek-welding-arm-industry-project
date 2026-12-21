#!/usr/bin/env python3
"""
VENTEK End-to-End Vertical Slice Pipeline
Integrates Teams 1 through 6 into a reproducible baseline simulation pipeline.
Follows VENTEK Consolidated Architecture Baseline v0.1.
"""

import datetime as dt
from typing import Dict, Any, Optional, Tuple, List
from src.team1_autonomy import SupervisorStateMachine, SupervisoryState
from src.team1_autonomy.supervisor import StepInputs
from src.team2_orchestration import CellOrchestrator
from src.team3_multimodal import MultimodalAnalytics
from src.team4_adaptive import AdaptiveController
from src.team5_vision import VisionPerception
from src.team6_planning import TrajectoryPlanner


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)

class VentekIntegrationPipeline:
    """
    Executes the consolidated end-to-end slice:
    Team 1 (Supervisor) -> Team 5 (Perception) -> Team 6 (Planning)
    -> Team 2 (Orchestration) -> Team 3 (Analytics) -> Team 4 (Adaptation)
    -> Supervisory closure and logs.

    Team 1 is driven only through step()/apply(): one decision per cycle, nothing else changes its state
    (except the simulated operator's weld-intent confirmation, see run_happy_path).
    The supervisor runs in memory (no files are written).
    """

    OPERATOR_ID = "simulated_operator"

    def __init__(self, perception_calibration: str = "VERIFIED"):
        self.supervisor = SupervisorStateMachine(clock=_utc_now)
        self.cell = CellOrchestrator()
        self.analytics = MultimodalAnalytics()
        self.adaptation = AdaptiveController()
        self.perception = VisionPerception(calibration_status=perception_calibration)
        self.planner = TrajectoryPlanner()

    def _cycle(self, results: Dict[str, Any], step: str, **streams: Any) -> Dict[str, Any]:
        """One supervisor cycle with a fresh cell_state unless one is given; returns the decision payload."""
        if "cell_state" not in streams:
            streams["cell_state"] = self.cell.get_state_payload()
        decision = self.supervisor.step(StepInputs(**streams), _utc_now())
        self.supervisor.apply(decision)
        results["events"].append({"step": step, "decision": decision.payload})
        return decision.payload

    @staticmethod
    def _fail(results: Dict[str, Any], what: str, decision: Dict[str, Any]) -> Dict[str, Any]:
        results["error"] = f"{what}: {decision['action']} -> {decision['next_state']} ({decision['reason_code']}) {decision['reason_text']}"
        return results

    def run_happy_path(self) -> Dict[str, Any]:
        """
        Executes Scenario 1: Nominal Happy Path
        1. Supervisor starts the job (request_scan) in SCANNING.
        2. Perception produces a scene with a candidate seam.
        3. Supervisor accepts the scene -> PLANNING (request_plan for that joint).
        4. A simulated operator confirms weld intent (the scene only says CANDIDATE_REQUIRES_CONFIRMATION).
        5. Planner produces a validated trajectory; supervisor -> VALIDATING -> READY.
        6. READY with all gates passing -> EXECUTING (execute_weld).
        7. Cell executes the simulated trajectory -> completed acknowledgement.
        8. Analytics gives advisory feedback; adaptation evaluates a nominal deviation.
        9. Supervisor sees the completed command -> COMPLETE (complete_job).
        """
        results: Dict[str, Any] = {"events": [], "success": False}

        # 1. Supervisor requests the scan
        d = self._cycle(results, "1_scan_requested")
        if d["action"] != "request_scan":
            return self._fail(results, "Scan was not requested", d)

        # 2. Team 5 scans the scene
        scene = self.perception.scan_scene()
        results["events"].append({"step": "2_scene_published", "scene": scene})

        # 3. Supervisor evaluates the scene and asks Team 6 for a plan
        d = self._cycle(results, "3_plan_requested", scene=scene)
        if d["action"] != "request_plan":
            return self._fail(results, "Scene check failed", d)
        joint_id = d["target"]["joint_id"]
        candidate = next(j for j in scene["candidate_joints"] if j["joint_id"] == joint_id)

        # 4. Simulated operator confirms weld intent for that joint
        self.supervisor.confirm_weld_intent(joint_id, self.OPERATOR_ID, _utc_now())
        results["events"].append({"step": "3b_operator_intent_confirmed", "joint_id": joint_id,
                                  "operator_id": self.OPERATOR_ID, "simulated": True})

        # 5. Team 6 plans the trajectory; supervisor validates it
        trajectory = self.planner.plan_seam(candidate)
        results["events"].append({"step": "4_trajectory_published", "trajectory": trajectory})
        d = self._cycle(results, "4a_trajectory_evaluated", trajectory=trajectory)
        if d["next_state"] != "VALIDATING":
            return self._fail(results, "Trajectory check failed", d)
        d = self._cycle(results, "4b_validating")
        if d["next_state"] != "READY":
            return self._fail(results, "Validation did not reach READY", d)

        # 6. READY: all gates must pass for execute_weld
        exec_decision = self._cycle(results, "5_execution_authorized")
        if exec_decision["action"] != "execute_weld":
            return self._fail(results, "Execution not authorised", exec_decision)

        # 7. Team 2 executes the weld in simulation
        executed_state = self.cell.execute_command(exec_decision, trajectory)
        results["events"].append({"step": "6_cell_executed", "cell_state": executed_state})

        # 8. Team 3 analytics (advisory)
        feedback = self.analytics.analyze(executed_state)
        results["events"].append({"step": "7_analytics_feedback", "feedback": feedback})

        # 9. Team 4 adaptation check (simulated nominal deviation of 0.1mm)
        nominal_wp = trajectory["waypoints"][1]["tcp_position_m"]
        observed_wp = [nominal_wp[0], nominal_wp[1] + 0.0001, nominal_wp[2]]
        correction = self.adaptation.process_deviation(
            trajectory_id=trajectory["trajectory_id"],
            trajectory_revision=1,
            joint_id=joint_id,
            planned_position_m=nominal_wp,
            observed_position_m=observed_wp
        )
        results["events"].append({"step": "8_adaptation_evaluated", "correction": correction})

        # 10. Supervisor sees the completed command (and the advisory streams) and closes the job
        complete_decision = self._cycle(results, "9_job_completed", cell_state=executed_state,
                                        process_feedback=feedback, correction=correction)
        if complete_decision["action"] != "complete_job":
            return self._fail(results, "Job not completed", complete_decision)

        results["rejected_inputs"] = [r for r in self.supervisor.log.records if r["kind"] == "rejected_input"]
        results["success"] = True
        return results
