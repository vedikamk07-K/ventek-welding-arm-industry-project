"""Optional ROS 2 wrapper around SupervisorStateMachine. NOT TESTED against a ROS 2 install.

Thin by design: subscribe (JSON strings) -> step() -> apply() -> publish decision JSON. No decision logic lives here.
Importing this module never requires rclpy; constructing the node does.

Topic names and the operator channel are ASSUMPTIONS: the baseline only proposes `/cell/process_feedback`.
JSON strings on std_msgs/String are used because no typed ventek_msgs package exists yet (open question).
"""

import datetime as dt
import json
from typing import Any, Dict, Optional

from .supervisor import OperatorInput, StepInputs, SupervisorStateMachine

try:  # pragma: no cover - rclpy is not available in the test environment
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    RCLPY_AVAILABLE = True
except ImportError:  # pragma: no cover
    rclpy = None
    Node = object
    String = None
    RCLPY_AVAILABLE = False

# ASSUMPTION: names other than /cell/process_feedback are not in the baseline; override with ROS parameters.
DEFAULT_TOPICS = {
    "scene": "/perception/scene",
    "trajectory": "/planning/trajectory",
    "cell_state": "/cell/state",
    "process_feedback": "/cell/process_feedback",
    "correction": "/adaptation/correction",
    "operator": "/team1/operator_input",     # ASSUMPTION: invented channel, see docs/teams/team1_open_questions.md
    "decision": "/supervisor/decision",
}
STREAMS = ("scene", "trajectory", "cell_state", "process_feedback", "correction")


class SupervisorNode(Node):  # pragma: no cover - needs ROS 2
    """Runs one supervisor cycle per timer tick using the newest message of each stream."""

    def __init__(self, supervisor: Optional[SupervisorStateMachine] = None, period_s: float = 0.1):
        if not RCLPY_AVAILABLE:
            raise RuntimeError("rclpy is not installed; SupervisorNode needs a ROS 2 environment")
        super().__init__("team1_supervisor")
        from .config import load_config
        self.supervisor = supervisor or SupervisorStateMachine(config=load_config())
        self._latest: Dict[str, Optional[Dict[str, Any]]] = {k: None for k in STREAMS}
        self._operator = OperatorInput()
        topics = {k: self.declare_parameter(f"topic_{k}", v).value for k, v in DEFAULT_TOPICS.items()}
        for stream in STREAMS:
            self.create_subscription(String, topics[stream], self._make_cb(stream), 10)
        self.create_subscription(String, topics["operator"], self._on_operator, 10)
        self._pub = self.create_publisher(String, topics["decision"], 10)
        self.create_timer(period_s, self._tick)

    def _make_cb(self, stream: str):
        def cb(msg: "String") -> None:
            try:
                self._latest[stream] = json.loads(msg.data)
            except ValueError:
                self._latest[stream] = {"__unparseable__": True}   # the input gate rejects and logs it
        return cb

    def _on_operator(self, msg: "String") -> None:
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        now = dt.datetime.now(dt.timezone.utc)
        confirm = data.get("confirm_weld_intent")
        if confirm:
            try:
                self.supervisor.confirm_weld_intent(confirm["joint_id"], confirm["operator_id"], now)
            except (KeyError, ValueError) as exc:
                self.get_logger().warning(f"weld-intent confirmation refused: {exc}")
        self._operator = OperatorInput(resume_by=data.get("resume_by"), reset_by=data.get("reset_by"))

    def _tick(self) -> None:
        now = dt.datetime.now(dt.timezone.utc)
        inputs = StepInputs(operator=self._operator, **self._latest)
        decision = self.supervisor.step(inputs, now)
        self.supervisor.apply(decision)
        self._pub.publish(String(data=decision.to_json()))
        self._latest = {k: None for k in STREAMS}      # each message is consumed once
        self._operator = OperatorInput()


def main() -> None:  # pragma: no cover
    if not RCLPY_AVAILABLE:
        raise SystemExit("rclpy is not installed")
    rclpy.init()
    node = SupervisorNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":  # pragma: no cover
    main()
