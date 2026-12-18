from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from arena_humansim.utils.evaluation.branch import (
    TAKEN,
    Candidates,
    DecisionPoint,
    Episode,
    Outcome,
    Run,
    classify_taken,
    decision_points,
    label_row,
    replay_plan,
    sham_verdicts,
    world_velocities,
)
from arena_humansim.utils.evaluation.cli.branch import _world, summary

DT = 0.05
NAMES = ("stop", "pass_left", "pass_right")


def _file(tmp_path: Path, dt: float, maneuvers: dict[str, list[list[float]]]) -> Path:
    path = tmp_path / "candidates.json"
    path.write_text(json.dumps({"dt": dt, "maneuvers": maneuvers}))
    return path


def test_candidates_hold_each_step_for_the_simulation_ticks_it_spans(tmp_path: Path) -> None:
    candidates = Candidates.load(_file(tmp_path, 0.1, {"stop": [[0.0, 0.0]] * 3, "pass_left": [[0.5, 0.5], [0.5, -0.5], [0.5, 0.0]]}), DT)
    assert candidates.names == ("stop", "pass_left")
    assert candidates.window == 6
    assert candidates.controls["pass_left"] == ((0.5, 0.5), (0.5, 0.5), (0.5, -0.5), (0.5, -0.5), (0.5, 0.0), (0.5, 0.0))


@pytest.mark.parametrize(
    ("dt", "maneuvers", "match"),
    [
        (0.075, {"stop": [[0.0, 0.0]]}, "whole number"),
        (0.025, {"stop": [[0.0, 0.0]]}, "whole number"),
        (0.1, {"stop": [[0.0, 0.0]], "pass_left": [[0.5, 0.0]] * 2}, "differ in length"),
        (0.1, {TAKEN: [[0.0, 0.0]]}, "none named"),
        (0.1, {}, "at least one"),
    ],
)
def test_candidates_reject_a_file_they_cannot_replay(tmp_path: Path, dt: float, maneuvers: dict[str, list[list[float]]], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Candidates.load(_file(tmp_path, dt, maneuvers), DT)


def test_world_velocities_turn_from_the_given_heading() -> None:
    velocities = world_velocities([(0.5, 0.5)] * 3, math.pi / 2, DT)
    assert velocities[0] == pytest.approx((0.0, 0.5))
    assert velocities[1][0] < 0.0
    assert math.hypot(*velocities[2]) == pytest.approx(0.5)


def test_a_world_argument_declares_its_density() -> None:
    assert _world("sparse=nav/sparse/robot_crossing") == ("sparse", "nav/sparse/robot_crossing")
    assert _world("/abs/scenario.yaml") == ("", "/abs/scenario.yaml")


def _run(robot: list[tuple[float, float]], peds: list[dict[int, tuple[float, float]]], contact: list[bool] | None = None) -> Run:
    run = Run(dt=DT, robot_id=-1, goal=(100.0, 0.0))
    run.pos = robot
    run.theta = [0.0] * len(robot)
    run.commanded = [(0.5, 0.0)] * len(robot)
    run.contact = contact or [False] * len(robot)
    run.nearby = peds
    return run


def _straight(steps: int, speed: float) -> list[tuple[float, float]]:
    return [(speed * DT * k, 0.0) for k in range(steps)]


def test_a_robot_that_barely_advances_took_the_stop_option() -> None:
    run = _run(_straight(130, 0.1), [{1: (2.0, 0.0)}] * 130)
    assert classify_taken(run, 10, 1, 100) == "stop"


@pytest.mark.parametrize(("ped_y", "taken"), [(0.6, "pass_right"), (-0.6, "pass_left")])
def test_a_moving_robot_passed_on_the_side_away_from_the_pedestrian(ped_y: float, taken: str) -> None:
    run = _run(_straight(130, 1.0), [{1: (4.0, ped_y)}] * 130)
    assert classify_taken(run, 10, 1, 100) == taken


def test_decision_points_fire_on_entry_ahead_and_keep_their_spacing() -> None:
    steps = 400
    robot = _straight(steps, 1.0)
    peds = []
    for k in range(steps):
        x = robot[k][0]
        seen = {1: (5.0, 0.2), 2: (x - 1.0, 0.0)}
        if k >= 150:
            seen[3] = (x + 2.5, -0.5)
        if k >= 170:
            seen[4] = (x + 2.0, 0.5)
        peds.append(seen)
    run = _run(robot, peds)
    points = decision_points(Episode(world="nav/sparse/w", seed=1, density="sparse"), run, 100)
    assert [(p.step, p.pedestrian) for p in points] == [(41, 1), (150, 3)]
    assert points[0].taken_velocities == tuple(run.commanded[42:142])
    assert points[0].t_d == pytest.approx(2.05)
    assert points[0].episode.density == "sparse"


def test_no_decision_point_after_a_contact() -> None:
    steps = 300
    contact = [False] * steps
    contact[20] = True
    run = _run(_straight(steps, 1.0), [{1: (5.0, 0.0)}] * steps, contact)
    assert decision_points(Episode(world="w", seed=1), run, 100) == []


def test_outcome_counts_contact_in_the_ten_seconds_after_the_decision_and_success_over_the_run() -> None:
    contact = [False] * 400
    contact[350] = True
    run = _run(_straight(400, 1.0), [{}] * 400, contact)
    run.goal_step = 390
    assert run.outcome(100) == Outcome(collided_10s=False, success=False, time_to_goal=pytest.approx(14.5))
    assert run.outcome(200).collided_10s


def _point(seed: int, recorded: Outcome, taken: str = "pass_left", world: str = "nav/dense/w") -> DecisionPoint:
    return DecisionPoint(episode=Episode(world=world, seed=seed, density="dense"), step=10, dt=DT, pedestrian=1, taken=taken, theta=0.0, taken_velocities=((0.5, 0.0),), recorded=recorded)


def test_replay_plan_runs_candidates_under_each_label_seed_and_the_sham_three_ways() -> None:
    plan = replay_plan([_point(1, Outcome(False, True, 3.0))], [101, 102], NAMES)
    assert len(plan) == len(NAMES) * 2 + 1 + 2 * 2
    assert sum(1 for _, c, s, _ in plan if c == TAKEN and s is None) == 1
    with pytest.raises(ValueError, match="disjoint"):
        replay_plan([_point(101, Outcome(False, True, 3.0))], [101, 102], NAMES)


def test_sham_passes_only_when_the_own_run_reproduces_and_every_label_seed_agrees() -> None:
    good = _point(1, Outcome(False, True, 3.0))
    bad = _point(2, Outcome(False, True, 3.0), taken="stop")
    nan = Outcome(True, False, math.nan)
    results = [
        (good, TAKEN, None, 0, Outcome(False, True, 3.0)),
        (good, TAKEN, 101, 0, nan),
        (good, TAKEN, 101, 1, nan),
        (good, "stop", 101, 0, nan),
        (bad, TAKEN, None, 0, Outcome(False, True, 3.0)),
        (bad, TAKEN, 101, 0, Outcome(False, True, 4.0)),
        (bad, TAKEN, 101, 1, Outcome(False, True, 4.5)),
    ]
    verdicts = {v.point.episode.seed: v for v in sham_verdicts(results, [101])}
    assert verdicts[1].passed
    assert verdicts[2].reproduces and not verdicts[2].passed
    assert summary(list(verdicts.values())) == ["dense    pass_left   1/1 = 100.0%", "dense    stop        0/1 = 0.0%", "all                  1/2 = 50.0%"]


def test_label_row_names_the_own_seed_and_leaves_a_missed_goal_empty() -> None:
    point = _point(4, Outcome(False, True, 3.0))
    row = label_row(point, TAKEN, None, 0, Outcome(True, False, math.nan))
    assert row["seed"] == 4
    assert row["time_to_goal"] == ""
    assert row["sham"] == 1
    assert label_row(point, "stop", 101, 0, Outcome(False, True, 2.0))["sham"] == 0
