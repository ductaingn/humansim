from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import attrs
import numpy as np

from arena_humansim.core.agents import BaseAgent
from arena_humansim.utils.rng import derive_seed
from arena_humansim.utils.types import Pose2D, Segments

from ..base import RobotPolicy

if TYPE_CHECKING:
    from arena_humansim.core.pool import AgentPool


@attrs.define
class MPPIConfig:
    samples: int = 128
    horizon_s: float = 3.0
    replan_ticks: int = 2
    v_std: float = 0.3
    omega_std: float = 0.6
    omega_max: float = 1.2
    temperature: float = 0.15
    weight_goal: float = 1.0
    weight_progress: float = 0.6
    weight_heading: float = 0.3
    weight_pedestrian: float = 12.0
    weight_wall: float = 8.0
    weight_effort: float = 0.05
    weight_collision: float = 1000.0
    influence_distance: float = 0.9
    sensing_range: float = 8.0


@attrs.define
class _RobotState:
    rng: np.random.Generator
    nominal: np.ndarray
    command: tuple[float, float] = (0.0, 0.0)
    calls: int = 0


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def rollout(x: float, y: float, theta: float, controls: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Unicycle positions (samples, horizon + 1, 2) and headings (samples, horizon + 1) of (speed, yaw rate) sequences."""
    samples, horizon = controls.shape[0], controls.shape[1]
    headings = np.empty((samples, horizon + 1))
    headings[:, 0] = theta
    headings[:, 1:] = theta + np.cumsum(controls[..., 1] * dt, axis=1)
    steps = controls[..., 0:1] * np.stack([np.cos(headings[:, :-1]), np.sin(headings[:, :-1])], axis=-1) * dt
    positions = np.empty((samples, horizon + 1, 2))
    positions[:, 0, 0] = x
    positions[:, 0, 1] = y
    positions[:, 1:] = positions[:, :1] + np.cumsum(steps, axis=1)
    return positions, headings


def _segment_distances(points: np.ndarray, walls: np.ndarray) -> np.ndarray:
    a = walls[None, :, 0:2]
    ab = walls[None, :, 2:4] - a
    ap = points[:, None, :] - a
    t = np.clip(np.sum(ap * ab, axis=-1) / np.maximum(np.sum(ab * ab, axis=-1), 1e-12), 0.0, 1.0)
    nearest = a + t[..., None] * ab
    return np.linalg.norm(points[:, None, :] - nearest, axis=-1)


class MPPIPlanner(RobotPolicy):
    """Receding-horizon MPPI over unicycle (speed, yaw rate) controls with constant-velocity pedestrian prediction."""

    bypasses_kinematic_constraints: bool = True
    needs_global_subgoal: bool = True
    supports_pool: bool = False

    def __init__(self, seed: int = 0, config: MPPIConfig | None = None) -> None:
        self._seed = int(seed)
        self._config = config or MPPIConfig()
        self._pool: AgentPool | None = None
        self._walls = np.zeros((0, 4))
        self._robots: dict[int, _RobotState] = {}

    @property
    def config(self) -> MPPIConfig:
        return self._config

    def attach(self, pool: AgentPool) -> None:
        self._pool = pool

    def set_walls(self, segments: Segments) -> None:
        self._walls = np.array([[a[0], a[1], b[0], b[1]] for a, b in segments], dtype=np.float64).reshape(-1, 4)

    def apply_policy_params(self, params_json: str) -> None:
        blob = json.loads(params_json)
        known = {"seed", *attrs.fields_dict(MPPIConfig)}
        if not isinstance(blob, dict) or not set(blob) <= known:
            raise ValueError(f"mppi policy_params must be a JSON object with keys among {sorted(known)}, got {params_json!r}")
        if "seed" in blob:
            self._seed = int(blob.pop("seed"))
        self._config = attrs.evolve(self._config, **blob)
        self._robots.clear()

    def _state(self, aid: int, horizon: int, v_nominal: float) -> _RobotState:
        state = self._robots.get(aid)
        if state is None or state.nominal.shape[0] != horizon:
            nominal = np.zeros((horizon, 2))
            nominal[:, 0] = v_nominal
            state = _RobotState(rng=np.random.default_rng(derive_seed(self._seed, f"mppi/{aid}")), nominal=nominal)
            self._robots[aid] = state
        return state

    def _neighbors(self, aid: int, x: float, y: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pool = self._pool
        if pool is None or pool.n == 0:
            return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
        n = pool.n
        pos = pool.pos[:n]
        near = (pool.agent_ids[:n] != aid) & (np.hypot(pos[:, 0] - x, pos[:, 1] - y) <= self._config.sensing_range)
        return pos[near].copy(), pool.vel[:n][near].copy(), pool.agent_radius[:n][near].copy()

    def _costs(
        self,
        positions: np.ndarray,
        headings: np.ndarray,
        controls: np.ndarray,
        goal: Pose2D,
        radius: float,
        others: tuple[np.ndarray, np.ndarray, np.ndarray],
        dt: float,
    ) -> np.ndarray:
        cfg = self._config
        horizon = controls.shape[1]
        target = np.array([goal.x, goal.y])
        delta = target[None, :] - positions[:, -1, :]
        cost = cfg.weight_goal * np.linalg.norm(delta, axis=1)
        cost += cfg.weight_heading * np.abs(_wrap(np.arctan2(delta[:, 1], delta[:, 0]) - headings[:, -1]))
        cost += cfg.weight_progress * np.linalg.norm(target[None, None, :] - positions, axis=-1).mean(axis=1)
        o_pos, o_vel, o_rad = others
        if len(o_pos):
            times = np.arange(horizon + 1) * dt
            predicted = o_pos[None, :, :] + times[:, None, None] * o_vel[None, :, :]
            gap = np.linalg.norm(positions[:, :, None, :] - predicted[None, :, :, :], axis=-1) - (radius + o_rad)[None, None, :]
            cost += cfg.weight_pedestrian * np.sum(np.clip(cfg.influence_distance - gap, 0.0, None) ** 2, axis=(1, 2))
            cost += cfg.weight_collision * np.sum(gap < 0.0, axis=(1, 2))
        if len(self._walls):
            gap = _segment_distances(positions.reshape(-1, 2), self._walls).reshape(*positions.shape[:2], -1) - radius
            cost += cfg.weight_wall * np.sum(np.clip(cfg.influence_distance - gap, 0.0, None) ** 2, axis=(1, 2))
            cost += cfg.weight_collision * np.sum(gap < 0.0, axis=(1, 2))
        cost += cfg.weight_effort * (controls[..., 0] ** 2 + 0.3 * controls[..., 1] ** 2).sum(axis=1) / horizon
        return cost

    def _plan(self, state: _RobotState, x: float, y: float, theta: float, goal: Pose2D, v_max: float, radius: float, others: tuple[np.ndarray, np.ndarray, np.ndarray], dt: float) -> None:
        cfg = self._config
        horizon = state.nominal.shape[0]
        noise = state.rng.normal(size=(cfg.samples, horizon, 2))
        noise[..., 0] *= cfg.v_std
        noise[..., 1] *= cfg.omega_std
        controls = state.nominal[None, ...] + noise
        controls[..., 0] = np.clip(controls[..., 0], 0.0, v_max)
        controls[..., 1] = np.clip(controls[..., 1], -cfg.omega_max, cfg.omega_max)
        positions, headings = rollout(x, y, theta, controls, dt)
        costs = self._costs(positions, headings, controls, goal, radius, others, dt)
        weights = np.exp(-(costs - costs.min()) / cfg.temperature)
        weights /= weights.sum()
        mean = np.tensordot(weights, controls, axes=1)
        v, w = float(mean[0, 0]), float(mean[0, 1])
        heading = theta + w * dt
        state.command = (v * math.cos(heading), v * math.sin(heading))
        state.nominal = np.concatenate([mean[1:], mean[-1:]], axis=0)

    def compute(
        self,
        agents: Sequence[BaseAgent],
        global_goals: dict[int, Pose2D],
        dt: float = 1.0,
    ) -> dict[int, tuple[float, float]]:
        cfg = self._config
        plan_dt = cfg.replan_ticks * dt
        horizon = max(1, round(cfg.horizon_s / plan_dt))
        out: dict[int, tuple[float, float]] = {}
        for agent in agents:
            aid = int(agent.state.agent_id)
            v_max = float(min(agent.params.desired_velocity, agent.params.max_velocity))
            state = self._state(aid, horizon, v_max)
            goal = global_goals.get(aid)
            if state.calls % cfg.replan_ticks == 0:
                if goal is None:
                    state.command = (0.0, 0.0)
                else:
                    pool = self._pool
                    if pool is not None:
                        i = pool.idx(aid)
                        x, y, theta = float(pool.pos[i, 0]), float(pool.pos[i, 1]), float(pool.theta[i])
                    else:
                        x, y, theta = agent.state.pose.x, agent.state.pose.y, agent.state.pose.theta
                    self._plan(state, x, y, theta, goal, v_max, float(agent.params.agent_radius), self._neighbors(aid, x, y), plan_dt)
            state.calls += 1
            out[aid] = state.command
        return out
