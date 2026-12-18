"""Branch replay of a robot's pedestrian approaches: each candidate maneuver is imposed at the decision point under fixed pedestrian seeds and scored, and a sham replay of the taken path gates the labels."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import attrs
import numpy as np

from arena_humansim.core.pool import KIND_ROBOT
from arena_humansim.utils.evaluation.robots import GOAL_REACH_THRESHOLD_M, ContactTracker
from arena_humansim.utils.scenario import ScenarioConfig, load_scenario
from arena_humansim.utils.scenario_discovery import find_scenario_path

if TYPE_CHECKING:
    from arena_humansim.core.agent_manager import AgentManager

TAKEN = "taken"
COLLISION_WINDOW_S = 10.0
APPROACH_RADIUS_M = 3.0
APPROACH_HALF_ANGLE = math.pi / 2.0
DECISION_SPACING_S = 5.0
YIELD_PROGRESS_M = 1.0
TRACK_RADIUS_M = 6.0


@attrs.frozen(hash=False)
class Candidates:
    """Maneuvers imposed at a decision point, (speed, yaw rate) per simulation tick, all of one length that is the window."""

    controls: dict[str, tuple[tuple[float, float], ...]]

    @classmethod
    def load(cls, path: Path, dt: float) -> Candidates:
        """Read a `{"dt": s, "maneuvers": {name: [[speed, yaw rate], ...]}}` JSON file and hold each control for the simulation ticks its step spans."""
        blob = json.loads(path.read_text())
        ratio = float(blob["dt"]) / dt
        hold = round(ratio)
        if hold < 1 or abs(ratio - hold) > 1e-9:
            raise ValueError(f"{path}: candidate step {blob['dt']} s is not a whole number of simulation steps of {dt} s")
        controls = {name: tuple((float(v), float(w)) for v, w in seq for _ in range(hold)) for name, seq in blob["maneuvers"].items()}
        if not controls or TAKEN in controls:
            raise ValueError(f"{path}: needs at least one maneuver and none named {TAKEN!r}, got {sorted(controls)}")
        if len({len(seq) for seq in controls.values()}) != 1:
            raise ValueError(f"{path}: maneuvers differ in length {[len(seq) for seq in controls.values()]}")
        return cls(controls=controls)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.controls)

    @property
    def window(self) -> int:
        return len(next(iter(self.controls.values())))


def world_velocities(controls: Sequence[tuple[float, float]], theta: float, dt: float) -> tuple[tuple[float, float], ...]:
    """World-frame velocity per tick of a (speed, yaw rate) sequence started at heading `theta`."""
    arr = np.asarray(controls, dtype=np.float64)
    headings = theta + np.concatenate([[0.0], np.cumsum(arr[:-1, 1] * dt)])
    return tuple((float(v * math.cos(h)), float(v * math.sin(h))) for v, h in zip(arr[:, 0], headings, strict=True))


@attrs.frozen
class Episode:
    world: str
    seed: int
    density: str = ""
    robot_policy: str = "mppi"

    @property
    def id(self) -> str:
        return f"{self.world.replace('/', '_')}__{self.robot_policy}__{self.seed}"


@attrs.frozen
class Branch:
    step: int
    velocities: tuple[tuple[float, float], ...]
    seed: int | None = None


@attrs.frozen
class Outcome:
    collided_10s: bool
    success: bool
    time_to_goal: float

    def agrees(self, other: Outcome) -> bool:
        same_time = (math.isnan(self.time_to_goal) and math.isnan(other.time_to_goal)) or self.time_to_goal == other.time_to_goal
        return self.collided_10s == other.collided_10s and self.success == other.success and same_time


@attrs.define
class Run:
    """One simulated episode, state n after n ticks: robot pose and commanded velocity, contact with a pedestrian, and pedestrians near the robot."""

    dt: float
    robot_id: int
    goal: tuple[float, float]
    pos: list[tuple[float, float]] = attrs.field(factory=list)
    theta: list[float] = attrs.field(factory=list)
    commanded: list[tuple[float, float]] = attrs.field(factory=list)
    contact: list[bool] = attrs.field(factory=list)
    nearby: list[dict[int, tuple[float, float]]] = attrs.field(factory=list)
    contacts: ContactTracker = attrs.field(factory=ContactTracker)
    goal_step: int | None = None

    @property
    def last_step(self) -> int:
        return len(self.pos) - 1

    def outcome(self, step: int) -> Outcome:
        """Collision within 10 s after state `step`, success over the whole run, time to goal after `step`."""
        end = min(self.last_step, step + round(COLLISION_WINDOW_S / self.dt))
        collided = any(self.contact[step + 1 : end + 1])
        reached = self.goal_step is not None
        success = reached and not any(self.contact[: (self.goal_step or 0) + 1])
        time_to_goal = (self.goal_step - step) * self.dt if self.goal_step is not None else math.nan
        return Outcome(collided_10s=collided, success=success, time_to_goal=time_to_goal)


@attrs.frozen
class DecisionPoint:
    episode: Episode
    step: int
    dt: float
    pedestrian: int
    taken: str
    theta: float
    taken_velocities: tuple[tuple[float, float], ...]
    recorded: Outcome

    @property
    def t_d(self) -> float:
        return self.step * self.dt

    @property
    def id(self) -> str:
        return f"{self.episode.id}__{self.step}"


def _scenario(world: str) -> tuple[Path, ScenarioConfig]:
    path = find_scenario_path(world)
    return path, load_scenario(str(path))


def scenario_dt(world: str) -> float:
    return float(_scenario(world)[1].simulation.dt)


def _manager(episode: Episode, path: Path, scenario: ScenarioConfig) -> AgentManager:
    from rclpy.parameter import Parameter

    from arena_humansim.core.agent_manager import AgentManager, scenario_parameters
    from arena_humansim.params import MODE_MASTER

    overrides = [
        *scenario_parameters(scenario, seed=episode.seed),
        Parameter("mode", Parameter.Type.STRING, MODE_MASTER),
        Parameter("rtf", Parameter.Type.DOUBLE, 0.0),
        Parameter("publish_markers", Parameter.Type.INTEGER, 0),
        Parameter("robot_policy", Parameter.Type.STRING, episode.robot_policy),
        Parameter("scenario", Parameter.Type.STRING, str(path)),
    ]
    return AgentManager(parameter_overrides=overrides)


def simulate(episode: Episode, branch: Branch | None = None) -> Run:
    """Run the episode from tick 0 under its own seed, apply `branch` once `branch.step` ticks have run, and stop at the goal or at max_ticks."""
    path, scenario = _scenario(episode.world)
    robots = [a for a in scenario.agents if int(a.kind) == KIND_ROBOT]
    if len(robots) != 1 or not robots[0].goal_sequence:
        raise ValueError(f"{episode.world}: branch replay needs exactly one robot with a goal, found {len(robots)}")
    goal = (float(robots[0].goal_sequence[-1].x), float(robots[0].goal_sequence[-1].y))
    mgr = _manager(episode, path, scenario)
    try:
        pool = mgr.pool
        robot_id = next(int(pool.agent_ids[i]) for i in range(pool.n) if int(pool.kind[i]) == KIND_ROBOT)
        run = Run(dt=float(scenario.simulation.dt), robot_id=robot_id, goal=goal)
        _observe(run, mgr, (0.0, 0.0))
        for step in range(int(scenario.simulation.max_ticks)):
            if branch is not None and step == branch.step:
                if branch.seed is not None:
                    mgr.reroot(branch.seed)
                mgr.impose_velocities(robot_id, branch.velocities)
            mgr.tick()
            _observe(run, mgr, mgr.commanded_velocity(robot_id))
            if run.goal_step is not None:
                break
        return run
    finally:
        mgr.destroy_node()


def _observe(run: Run, mgr: AgentManager, commanded: tuple[float, float]) -> None:
    pool = mgr.pool
    n = pool.n
    r = pool.idx(run.robot_id)
    x, y = float(pool.pos[r, 0]), float(pool.pos[r, 1])
    humans = pool.kind[:n] != KIND_ROBOT
    gaps = np.hypot(pool.pos[:n, 0] - x, pool.pos[:n, 1] - y)
    contact = run.contacts.step(pool.agent_ids[:n][humans], gaps[humans], pool.agent_radius[r] + pool.agent_radius[:n][humans])
    near = np.flatnonzero(humans & (gaps <= TRACK_RADIUS_M))
    run.pos.append((x, y))
    run.theta.append(float(pool.theta[r]))
    run.commanded.append(commanded)
    run.contact.append(contact)
    run.nearby.append({int(pool.agent_ids[i]): (float(pool.pos[i, 0]), float(pool.pos[i, 1])) for i in near})
    if run.goal_step is None and math.hypot(x - run.goal[0], y - run.goal[1]) <= GOAL_REACH_THRESHOLD_M:
        run.goal_step = run.last_step


def _ahead(run: Run, step: int) -> dict[int, float]:
    x, y = run.pos[step]
    theta = run.theta[step]
    out = {}
    for pid, (px, py) in run.nearby[step].items():
        dist = math.hypot(px - x, py - y)
        bearing = math.atan2(py - y, px - x) - theta
        if dist <= APPROACH_RADIUS_M and abs(math.atan2(math.sin(bearing), math.cos(bearing))) <= APPROACH_HALF_ANGLE:
            out[pid] = dist
    return out


def classify_taken(run: Run, step: int, pedestrian: int, window: int) -> str:
    """Option the robot took in the `window` ticks after `step`: stop when it advanced under 1 m along its heading, else the side it passed the pedestrian on."""
    x, y = run.pos[step]
    theta = run.theta[step]
    ex, ey = run.pos[step + window]
    if (ex - x) * math.cos(theta) + (ey - y) * math.sin(theta) < YIELD_PROGRESS_M:
        return "stop"
    closest: tuple[float, float] | None = None
    for k in range(step, step + window + 1):
        seen = run.nearby[k].get(pedestrian)
        if seen is None:
            continue
        rx, ry = run.pos[k]
        h = run.theta[k]
        dx, dy = seen[0] - rx, seen[1] - ry
        lateral = -dx * math.sin(h) + dy * math.cos(h)
        dist = math.hypot(dx, dy)
        if closest is None or dist < closest[0]:
            closest = (dist, lateral)
    if closest is None:
        return "stop"
    return "pass_right" if closest[1] > 0.0 else "pass_left"


def decision_points(episode: Episode, run: Run, window: int) -> list[DecisionPoint]:
    """Steps where a pedestrian first comes within 3 m ahead, at least 5 s apart, before any contact and with `window` ticks of the run left."""
    spacing = round(DECISION_SPACING_S / run.dt)
    points: list[DecisionPoint] = []
    before: dict[int, float] = {}
    last = -spacing
    for step in range(1, run.last_step - window + 1):
        if run.contact[step]:
            break
        ahead = _ahead(run, step)
        entering = {pid: d for pid, d in ahead.items() if pid not in before}
        before = ahead
        if not entering or step - last < spacing:
            continue
        pedestrian = min(entering, key=lambda pid: (entering[pid], pid))
        points.append(
            DecisionPoint(
                episode=episode,
                step=step,
                dt=run.dt,
                pedestrian=pedestrian,
                taken=classify_taken(run, step, pedestrian, window),
                theta=run.theta[step],
                taken_velocities=tuple(run.commanded[step + 1 : step + window + 1]),
                recorded=run.outcome(step),
            )
        )
        last = step
    return points


def replay(point: DecisionPoint, candidate: str, seed: int | None, candidates: Candidates) -> Outcome:
    """Restore the episode to the decision point, impose the candidate under label seed `seed` (None keeps the episode's own streams), and score it."""
    if candidate == TAKEN:
        velocities = point.taken_velocities
    else:
        velocities = world_velocities(candidates.controls[candidate], point.theta, point.dt)
    run = simulate(point.episode, Branch(step=point.step, velocities=velocities, seed=seed))
    return run.outcome(point.step)


_worker_ready = False


def init_worker() -> None:
    """Start rclpy in a branch worker process with DDS discovery off and warnings only."""
    global _worker_ready
    if _worker_ready:
        return
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "OFF"
    import rclpy

    rclpy.init(args=["--ros-args", "--log-level", "warn"])
    _worker_ready = True


def factual_job(episode: Episode, window: int) -> tuple[Episode, Outcome, list[DecisionPoint]]:
    init_worker()
    run = simulate(episode)
    return episode, run.outcome(0), decision_points(episode, run, window)


def replay_job(point: DecisionPoint, candidate: str, seed: int | None, repeat: int, candidates: Candidates) -> tuple[DecisionPoint, str, int | None, int, Outcome]:
    init_worker()
    return point, candidate, seed, repeat, replay(point, candidate, seed, candidates)


def replay_plan(points: Iterable[DecisionPoint], label_seeds: Sequence[int], names: Sequence[str]) -> list[tuple[DecisionPoint, str, int | None, int]]:
    """Every candidate under every label seed, the taken path once under the episode's own streams, and the taken path twice under every label seed."""
    plan: list[tuple[DecisionPoint, str, int | None, int]] = []
    for point in points:
        if point.episode.seed in label_seeds:
            raise ValueError(f"label seeds {list(label_seeds)} must be disjoint from the episode seed {point.episode.seed}")
        plan.extend((point, candidate, seed, 0) for candidate in names for seed in label_seeds)
        plan.append((point, TAKEN, None, 0))
        plan.extend((point, TAKEN, seed, repeat) for seed in label_seeds for repeat in (0, 1))
    return plan


@attrs.frozen
class ShamVerdict:
    point: DecisionPoint
    reproduces: bool
    agreeing_seeds: int
    label_seeds: int

    @property
    def passed(self) -> bool:
        return self.reproduces and self.agreeing_seeds == self.label_seeds


def sham_verdicts(results: Iterable[tuple[DecisionPoint, str, int | None, int, Outcome]], label_seeds: Sequence[int]) -> list[ShamVerdict]:
    """Per decision point: the own-stream sham reproduces the recorded outcome, and both sham runs agree under each label seed."""
    own: dict[str, Outcome] = {}
    pairs: dict[tuple[str, int], dict[int, Outcome]] = {}
    points: dict[str, DecisionPoint] = {}
    for point, candidate, seed, repeat, outcome in results:
        if candidate != TAKEN:
            continue
        points[point.id] = point
        if seed is None:
            own[point.id] = outcome
        else:
            pairs.setdefault((point.id, seed), {})[repeat] = outcome
    verdicts = []
    for pid, point in points.items():
        agreeing = sum(1 for seed in label_seeds if len(runs := pairs.get((pid, seed), {})) == 2 and runs[0].agrees(runs[1]))
        reproduces = pid in own and own[pid].agrees(point.recorded)
        verdicts.append(ShamVerdict(point=point, reproduces=reproduces, agreeing_seeds=agreeing, label_seeds=len(label_seeds)))
    return verdicts


LABEL_COLUMNS: tuple[str, ...] = ("episode_id", "world", "density", "episode_seed", "decision_id", "t_d", "decision_type", "candidate", "seed", "repeat", "collided_10s", "success", "time_to_goal", "sham")


def label_row(point: DecisionPoint, candidate: str, seed: int | None, repeat: int, outcome: Outcome) -> dict[str, object]:
    return {
        "episode_id": point.episode.id,
        "world": point.episode.world,
        "density": point.episode.density,
        "episode_seed": point.episode.seed,
        "decision_id": point.id,
        "t_d": round(point.t_d, 6),
        "decision_type": point.taken,
        "candidate": candidate,
        "seed": point.episode.seed if seed is None else seed,
        "repeat": repeat,
        "collided_10s": int(outcome.collided_10s),
        "success": int(outcome.success),
        "time_to_goal": "" if math.isnan(outcome.time_to_goal) else round(outcome.time_to_goal, 6),
        "sham": int(candidate == TAKEN),
    }
