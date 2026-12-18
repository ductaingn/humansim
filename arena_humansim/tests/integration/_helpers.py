from __future__ import annotations

from collections.abc import Iterable

from arena_humansim.core.agent_manager import AgentManager, scenario_parameters
from arena_humansim.params import MODE_SUBSYSTEM
from arena_humansim.utils.scenario import ScenarioConfig
from rclpy.parameter import Parameter


def build_manager(
    scenario: ScenarioConfig,
    node_name: str = "test_manager",
    extra_params: Iterable[Parameter] | None = None,
) -> AgentManager:
    overrides: list[Parameter] = [
        *scenario_parameters(scenario),
        Parameter("mode", Parameter.Type.STRING, MODE_SUBSYSTEM),
        Parameter("publish_markers", Parameter.Type.INTEGER, 0),
        Parameter("profile_phases", Parameter.Type.BOOL, True),
    ]
    if extra_params:
        overrides.extend(extra_params)

    mgr = AgentManager(parameter_overrides=overrides, namespace=f"/{node_name}")

    mgr._apply_scenario(scenario)
    return mgr
