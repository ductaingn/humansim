from __future__ import annotations

from collections.abc import Callable

import attrs
from arena_humansim.core.agent_manager import AgentManager
from arena_humansim.utils.scenario import AgentConfig, ScenarioConfig
from arena_humansim.utils.types import Pose2D


def _deferred(agent_id: int, x: float, spawn_tick: int) -> AgentConfig:
    return AgentConfig(agent_id=agent_id, spawn_pose=Pose2D(x=x), desired_velocity=1.3, agent_radius=0.35, spawn_tick=spawn_tick)


def test_pending_scenario_spawns_fire_on_schedule(manager_factory: Callable[..., AgentManager], minimal_scenario: ScenarioConfig) -> None:
    scenario = attrs.evolve(minimal_scenario, agents=[_deferred(101, 0.0, 1), _deferred(102, 1.0, 6), _deferred(103, 2.0, 11)])
    mgr = manager_factory(scenario, node_name="test_staggered_spawn")
    assert mgr._agents == {}

    mgr.tick()
    assert mgr._agents == {}

    mgr.tick()
    assert 101 in mgr._agents
    assert 102 not in mgr._agents
    assert 103 not in mgr._agents

    for _ in range(5):
        mgr.tick()
    assert 102 in mgr._agents
    assert 103 not in mgr._agents

    for _ in range(5):
        mgr.tick()
    assert 103 in mgr._agents
    assert len(mgr._pending_scenario_spawns) == 0


def test_pending_scenario_spawns_empty_is_noop(manager_factory: Callable[..., AgentManager], minimal_scenario: ScenarioConfig) -> None:
    mgr = manager_factory(minimal_scenario, node_name="test_staggered_spawn_noop")
    assert len(mgr._pending_scenario_spawns) == 0
    for _ in range(5):
        mgr.tick()
    assert mgr._agents == {}
