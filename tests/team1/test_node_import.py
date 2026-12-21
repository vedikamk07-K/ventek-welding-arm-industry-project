"""node.py must import without rclpy and refuse to build a node without it (it is untested against ROS 2)."""

import pytest

from src.team1_autonomy import node


def test_node_module_imports_without_ros():
    assert node.DEFAULT_TOPICS["process_feedback"] == "/cell/process_feedback"
    assert set(node.STREAMS) == {"scene", "trajectory", "cell_state", "process_feedback", "correction"}


@pytest.mark.skipif(node.RCLPY_AVAILABLE, reason="rclpy present")
def test_constructing_the_node_without_rclpy_fails_loudly():
    with pytest.raises(RuntimeError):
        node.SupervisorNode()
