from __future__ import annotations

from pathlib import Path

import pytest
from arena_humansim.utils.evaluation.branch import TAKEN, Branch, Candidates, Episode, decision_points, replay, simulate, world_velocities

WINDOW = 100
PASS_LEFT = ((0.5, 0.5),) * 40 + ((0.5, -0.5),) * 40 + ((0.5, 0.0),) * 20

SCENARIO = """
name: branch_head_on
simulation: {seed: 1, dt: 0.05, bt_tick_interval: 5, max_ticks: 700, execution_mode: master}
flow:
  sources:
    - pose: {x: 7.0, y: 0.0, theta: 3.14159}
      shape: {type: circle, radius: 0.5}
      rate_profile: [{t: 0.0, rate: 0.4}]
      max_concurrent: 4
      agent_template: {desired_velocity_min: 1.0, desired_velocity_max: 1.2, agent_radius: 0.25, agent_type: adult, sink_affinity: [{sink_idx: 0, weight: 1.0}]}
    - pose: {x: -7.0, y: 40.0, theta: 0.0}
      shape: {type: circle, radius: 0.5}
      rate_profile: [{t: 0.0, rate: 0.4}]
      max_concurrent: 4
      agent_template: {desired_velocity_min: 1.0, desired_velocity_max: 1.2, agent_radius: 0.25, agent_type: adult, sink_affinity: [{sink_idx: 1, weight: 1.0}]}
  sinks:
    - {pose: {x: -8.0, y: 0.0, theta: 0.0}, shape: {type: circle, radius: 0.8}, absorption_radius: 0.8, capacity: -1}
    - {pose: {x: 8.0, y: 40.0, theta: 0.0}, shape: {type: circle, radius: 0.8}, absorption_radius: 0.8, capacity: -1}
agents:
  - agent_id: -1
    kind: 1
    policy: mppi
    agent_type: robot
    spawn_pose: {x: -7.0, y: 0.3, theta: 0.0}
    goal_sequence: [{x: 9.0, y: 0.3}]
interaction_scripts: []
"""


@pytest.fixture(scope="module")
def episode(tmp_path_factory: pytest.TempPathFactory) -> Episode:
    path = Path(tmp_path_factory.mktemp("branch")) / "branch_head_on.yaml"
    path.write_text(SCENARIO)
    return Episode(world=str(path), seed=3)


def test_a_head_on_flow_gives_decision_points_with_a_recorded_window(episode: Episode) -> None:
    run = simulate(episode)
    points = decision_points(episode, run, WINDOW)
    assert points
    for p in points:
        assert len(p.taken_velocities) == WINDOW
        assert p.taken in ("stop", "pass_left", "pass_right")
        assert not any(run.contact[: p.step + 1])


def test_the_taken_path_under_the_own_streams_reproduces_the_run_exactly(episode: Episode) -> None:
    run = simulate(episode)
    point = decision_points(episode, run, WINDOW)[0]
    sham = simulate(episode, Branch(step=point.step, velocities=point.taken_velocities))
    assert sham.pos == run.pos
    assert sham.contact == run.contact
    assert replay(point, TAKEN, None, Candidates(controls={"pass_left": PASS_LEFT})).agrees(point.recorded)


def test_a_candidate_drives_the_window_and_repeats_under_its_label_seed(episode: Episode) -> None:
    run = simulate(episode)
    point = decision_points(episode, run, WINDOW)[0]
    velocities = world_velocities(PASS_LEFT, point.theta, point.dt)
    first = simulate(episode, Branch(step=point.step, velocities=velocities, seed=101))
    again = simulate(episode, Branch(step=point.step, velocities=velocities, seed=101))
    assert first.commanded[point.step + 1 : point.step + 101] == list(velocities)
    assert first.commanded[point.step + 101] != velocities[-1]
    assert first.pos[: point.step + 1] == run.pos[: point.step + 1]
    assert first.pos == again.pos
    assert first.nearby == again.nearby
