"""No agent changes the side of a wall it stands beside, however hard a crowd pushes."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

from arena_humansim.collision.wall_projection import WallProjectionResolver
from arena_humansim.core.agents.base import BaseAgent
from arena_humansim.core.pool import AgentPool
from arena_humansim.utils.types import Segments

_MARGIN = 0.01
_RADIUS = 0.25
_CLEAR = _RADIUS + _MARGIN
_DT = 0.05
_SPEED = 1.3
_WALL: Segments = [((0.0, -9.0), (0.0, 9.0))]


def _crowd(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent], positions: list[tuple[float, float]]) -> AgentPool:
    pool = pool_empty(capacity=max(2, len(positions)))
    for i, (x, y) in enumerate(positions):
        pool.add_agent(agent_factory(i + 1, x=x, y=y))
        pool.agent_radius[i] = _RADIUS
        pool.policy_idx[i] = 0
    return pool


def _resolver(walls: Segments) -> WallProjectionResolver:
    resolver = WallProjectionResolver(margin=_MARGIN)
    resolver.set_walls(walls)
    return resolver


def _crossings(start: np.ndarray, end: np.ndarray, walls: Segments) -> int:
    count = 0
    for a, b in walls:
        (ax, ay), (bx, by) = a, b
        ex, ey = bx - ax, by - ay
        before = ex * (start[:, 1] - ay) - ey * (start[:, 0] - ax)
        after = ex * (end[:, 1] - ay) - ey * (end[:, 0] - ax)
        for i in np.flatnonzero(before * after < 0.0):
            hit = start[i] + before[i] / (before[i] - after[i]) * (end[i] - start[i])
            u = ((hit[0] - ax) * ex + (hit[1] - ay) * ey) / (ex * ex + ey * ey)
            count += 0.0 <= u <= 1.0
    return count


def _press(resolver: WallProjectionResolver, pool: AgentPool, goal: tuple[float, float], walls: Segments, ticks: int) -> int:
    n = pool.n
    crossings = 0
    for _ in range(ticks):
        to_goal = np.array(goal) - pool.pos[:n]
        pool.vel[:n] = _SPEED * to_goal / np.maximum(np.linalg.norm(to_goal, axis=1, keepdims=True), 1e-9)
        start = pool.pos[:n].copy()
        pool.pos[:n] += pool.vel[:n] * _DT
        resolver.resolve(pool)
        crossings += _crossings(start, pool.pos[:n], walls)
    return crossings


def test_agent_shoved_past_a_wall_stays_on_its_side(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    pool = _crowd(pool_empty, agent_factory, [(-0.1, 0.0), (-0.12, 0.0), (-0.14, 0.0)])
    free = _crowd(pool_empty, agent_factory, [(-0.1, 0.0), (-0.12, 0.0), (-0.14, 0.0)])

    _resolver([]).resolve(free)
    _resolver(_WALL).resolve(pool)

    assert free.pos[0, 0] > 0.0
    assert np.all(pool.pos[:3, 0] <= -_CLEAR + 1e-9)


@pytest.mark.parametrize(
    ("walls", "goal"),
    [
        (_WALL, (-5.0, 2.0)),
        ([((0.0, 0.0), (9.0, 0.0)), ((0.0, 0.0), (0.0, 9.0))], (-2.0, -2.0)),
        ([((0.0, -9.0), (0.0, 9.0)), ((-0.1, -9.0), (-0.1, 9.0))], (-5.0, 2.0)),
        ([((0.0, -9.0), (0.0, 9.0)), ((0.0, -9.0), (0.0, 9.0)), ((0.4, -9.0), (0.4, 9.0))], (-5.0, 2.0)),
    ],
    ids=["wall", "corner", "two_faces", "doubled_wall_in_a_narrow_gap"],
)
def test_pressed_crowd_never_crosses(walls: Segments, goal: tuple[float, float], pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    rng = np.random.default_rng(0)
    pool = _crowd(pool_empty, agent_factory, [(float(x), float(y)) for x, y in rng.uniform(0.5, 5.0, size=(150, 2))])

    assert _press(_resolver(walls), pool, goal, walls, ticks=300) == 0


def test_agent_walks_through_an_open_door(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    pool = _crowd(pool_empty, agent_factory, [(1.0, 0.0)])

    _press(_resolver([((0.0, -9.0), (0.0, -0.45)), ((0.0, 0.45), (0.0, 9.0))]), pool, (-3.0, 0.0), [], ticks=60)

    assert pool.pos[0, 0] < -_CLEAR


def test_agent_is_pushed_around_a_free_wall_end(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    positions = [(-0.05, 0.1), (-0.25, 0.1)]
    pool = _crowd(pool_empty, agent_factory, positions)

    _resolver([((0.0, 0.0), (0.0, -9.0))]).resolve(pool)

    assert pool.pos[0, 0] > 0.0


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_closing_door_pushes_to_the_side_of_the_center(side: float, pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    pool = _crowd(pool_empty, agent_factory, [(side * 0.05, 0.0), (side * 0.4, 0.0)])
    resolver = _resolver([])
    resolver.resolve(pool)
    pool.pos[0] = (side * 0.05, 0.0)

    resolver.set_walls(_WALL)
    for _ in range(3):
        resolver.resolve(pool)

    assert np.all(side * pool.pos[:2, 0] >= _CLEAR - 1e-9)


def test_agent_set_down_behind_a_wall_stays_there(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    pool = _crowd(pool_empty, agent_factory, [(-1.0, 0.0), (-1.4, 0.0)])
    resolver = _resolver(_WALL)
    resolver.resolve(pool)

    pool.pos[0] = (0.1, 0.0)
    resolver.resolve(pool)

    assert pool.pos[0] == pytest.approx((_CLEAR, 0.0), abs=1e-12)


def test_capsule_end_shoved_at_a_wall_stays_on_its_side(pool_empty: Callable[..., AgentPool], agent_factory: Callable[..., BaseAgent]) -> None:
    pool = _crowd(pool_empty, agent_factory, [(-0.4, 0.0), (-0.75, 0.0), (-0.8, 0.0)])
    pool.axial_offset[0] = 0.3

    _resolver(_WALL).resolve(pool)

    assert pool.pos[0, 0] + 0.3 * math.cos(pool.theta[0]) <= -_CLEAR + 1e-9
