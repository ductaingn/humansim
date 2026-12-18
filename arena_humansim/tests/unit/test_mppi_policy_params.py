from __future__ import annotations

import pytest

from arena_humansim.local_planner.robot.mppi import MPPIPlanner


def test_policy_params_set_the_given_fields_and_keep_the_rest() -> None:
    planner = MPPIPlanner()
    default = planner.config
    planner.apply_policy_params('{"seed": 4, "samples": 16}')
    assert planner.config.samples == 16
    assert planner.config.horizon_s == default.horizon_s


@pytest.mark.parametrize("params", ["[1]", "not json", '{"sample": 16}'])
def test_invalid_policy_params_raise_a_value_error_and_change_nothing(params: str) -> None:
    planner = MPPIPlanner()
    default = planner.config
    with pytest.raises(ValueError):
        planner.apply_policy_params(params)
    assert planner.config == default
