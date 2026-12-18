"""gesture_mode: the control arm in which agents behave the same but publish no gesture."""

from __future__ import annotations

import pytest

pytest.importorskip("arena_humansim_msgs")
pytest.importorskip("rclpy")

from collections.abc import Iterator

from rclpy.parameter import Parameter

from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.core.interaction_manager import check_gesture_mode
from arena_humansim.params import CONTACT_ENABLED, GESTURE_DISABLED, GESTURE_ENABLED
from arena_humansim.utils.scenario import ScenarioConfig


@pytest.fixture
def node(minimal_scenario: ScenarioConfig) -> Iterator[AgentManager]:
    from tests.integration._helpers import build_manager

    manager = build_manager(minimal_scenario, node_name="gesture_mode")
    yield manager
    manager.destroy_node()


def _set(node: AgentManager, **params: object):
    results = node.set_parameters([Parameter(name, value=value) for name, value in params.items()])
    return next((r for r in results if not r.successful), results[0])


def _mode(node: AgentManager) -> str:
    return node.get_parameter("gesture_mode").value


def test_gesture_mode_switches_and_rejects_unknown(node: AgentManager) -> None:
    assert _set(node, gesture_mode=GESTURE_DISABLED).successful
    assert _mode(node) == GESTURE_DISABLED
    assert _set(node, gesture_mode=GESTURE_ENABLED).successful
    assert _mode(node) == GESTURE_ENABLED

    result = _set(node, gesture_mode="off")
    assert not result.successful and "gesture_mode" in result.reason
    assert _mode(node) == GESTURE_ENABLED


def test_a_mode_switch_republishes_the_latched_gestures(node: AgentManager) -> None:
    node.tick()
    assert _set(node, gesture_mode=GESTURE_ENABLED).successful
    assert not node._gestures_dirty
    assert _set(node, gesture_mode=GESTURE_DISABLED).successful
    assert node._gestures_dirty


def test_unrelated_parameters_pass_through(node: AgentManager) -> None:
    assert _set(node, contact_mode=CONTACT_ENABLED, locomotion_standing_distance=1.2).successful
    assert _mode(node) == GESTURE_ENABLED


def test_check_gesture_mode_passes_known_and_rejects_unknown() -> None:
    assert check_gesture_mode(GESTURE_DISABLED) == GESTURE_DISABLED
    with pytest.raises(ValueError, match="gesture_mode"):
        check_gesture_mode("off")
