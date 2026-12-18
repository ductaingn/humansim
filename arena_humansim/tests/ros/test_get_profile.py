from __future__ import annotations

from collections.abc import Iterator

import pytest
from rclpy.parameter import Parameter

from tests.ros._helpers import (
    GetProfile,
    RemoveAgents,
    ResetSimulation,
    RosTestSystem,
    SpawnAgents,
    make_get_profile_request,
    make_remove_request,
    make_reset_request,
    make_spawn_request,
    make_system,
)

pytestmark = pytest.mark.ros


@pytest.fixture(scope="module")
def system(rclpy_context: object) -> Iterator[RosTestSystem]:
    profiled = make_system(client_node_name="get_profile_client", parameter_overrides=[Parameter("profile_phases", value=True)])
    profiled.call(ResetSimulation, "reset", make_reset_request())
    yield profiled
    profiled.shutdown()


def _clear_profile(system: RosTestSystem) -> None:
    system.call(GetProfile, "get_profile", make_get_profile_request(reset=True))


def test_get_profile_empty_before_ticks(system: RosTestSystem) -> None:
    system.call(ResetSimulation, "reset", make_reset_request())
    _clear_profile(system)
    resp = system.call(GetProfile, "get_profile", make_get_profile_request(reset=False))
    assert list(resp.phase_names) == []
    assert list(resp.phase_means_ms) == []
    assert list(resp.phase_p95s_ms) == []


def test_get_profile_after_ticks(system: RosTestSystem) -> None:
    system.call(ResetSimulation, "reset", make_reset_request())
    system.call(RemoveAgents, "remove_agents", make_remove_request([]))
    system.call(
        SpawnAgents,
        "spawn_agents",
        make_spawn_request([{"x": 0.0, "y": 0.0}]),
    )
    _clear_profile(system)
    system.tick_manager(5)

    resp = system.call(GetProfile, "get_profile", make_get_profile_request(reset=False))
    assert len(resp.phase_names) > 0
    assert len(resp.phase_names) == len(resp.phase_means_ms) == len(resp.phase_p95s_ms)
    for mean in resp.phase_means_ms:
        assert mean >= 0.0
    for p95 in resp.phase_p95s_ms:
        assert p95 >= 0.0
    assert resp.n_agents == system.manager._pool.n
    assert resp.n_ticks >= 1


def test_get_profile_reset_flag_clears_accum(system: RosTestSystem) -> None:
    _clear_profile(system)
    system.tick_manager(3)
    resp = system.call(GetProfile, "get_profile", make_get_profile_request(reset=True))
    assert len(resp.phase_names) > 0

    resp_empty = system.call(GetProfile, "get_profile", make_get_profile_request(reset=False))
    assert list(resp_empty.phase_names) == []
