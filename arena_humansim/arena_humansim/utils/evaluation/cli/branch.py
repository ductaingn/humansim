"""Branch replay labels for a robot's pedestrian approaches.

    evaluate branch --worlds sparse=nav/sparse/robot_crossing dense=nav/dense/robot_crossing --seeds 1-20 --candidates candidates.json --out <dir>

Runs every (world, seed) episode with the robot on `--robot_policy`, mines its decision points (a pedestrian first
within 3 m ahead of the robot), and replays each one with every maneuver of the candidates file imposed for its
length under every label seed, the taken path once under the episode's own streams and twice under every label
seed. Writes `<out>/labels.csv` (one row per decision point, candidate, seed and repeat), `<out>/sham.csv` (one
verdict per decision point) and `<out>/episodes.csv`, and prints the sham pass rate per density and decision type.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from arena_humansim.utils.evaluation.branch import (
    LABEL_COLUMNS,
    Candidates,
    DecisionPoint,
    Episode,
    Outcome,
    ShamVerdict,
    factual_job,
    label_row,
    replay_job,
    replay_plan,
    scenario_dt,
    sham_verdicts,
)


def _seeds(text: str) -> list[int]:
    out: list[int] = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    if not out:
        raise argparse.ArgumentTypeError(f"no seeds in {text!r}, expected e.g. 1-20 or 1,4,7")
    return out


def _world(text: str) -> tuple[str, str]:
    density, sep, world = text.rpartition("=")
    if sep and not density:
        raise argparse.ArgumentTypeError(f"empty density in {text!r}, expected DENSITY=WORLD or WORLD")
    return density, world


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evaluate branch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--worlds", nargs="+", type=_world, required=True, help="scenarios with one robot that has a goal, as DENSITY=WORLD or WORLD, e.g. sparse=nav/sparse/robot_crossing, the density labels the rows")
    p.add_argument("--candidates", type=Path, required=True, help='maneuver JSON file {"dt": step in s, "maneuvers": {name: [[speed in m/s, yaw rate in rad/s], ...]}}, every maneuver of one length, the window')
    p.add_argument("--seeds", type=_seeds, required=True, help="episode seeds per world, e.g. 1-20 or 1,4,7")
    p.add_argument("--label_seeds", type=_seeds, default=_seeds("101-105"), help="pedestrian seeds every candidate replays under, disjoint from --seeds (default 101-105)")
    p.add_argument("--robot_policy", default="mppi", help="robot policy that drives the episodes and takes back control after the window (default mppi)")
    p.add_argument("--max_points", type=int, default=0, help="decision points per world, taken round-robin over the episodes in time order, 0 keeps all (default 0)")
    p.add_argument("--workers", type=int, default=4, help="worker processes (default 4)")
    p.add_argument("--out", type=Path, required=True, help="output directory, created if missing")
    return p


def _pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))


def _factuals(args: argparse.Namespace, candidates: dict[str, Candidates]) -> tuple[list[tuple[Episode, Outcome, list[DecisionPoint]]], list[DecisionPoint]]:
    episodes = [Episode(world=w, seed=s, density=d, robot_policy=args.robot_policy) for d, w in args.worlds for s in args.seeds]
    done: list[tuple[Episode, Outcome, list[DecisionPoint]]] = []
    with _pool(args.workers) as pool:
        futures = [pool.submit(factual_job, e, candidates[e.world].window) for e in episodes]
        for i, fut in enumerate(as_completed(futures), 1):
            done.append(fut.result())
            print(f"factual {i}/{len(episodes)}", flush=True)
    worlds = [w for _, w in args.worlds]
    done.sort(key=lambda item: (worlds.index(item[0].world), item[0].seed))
    points: list[DecisionPoint] = []
    for world in worlds:
        ranked = sorted(((rank, e.seed, p) for e, _, ps in done if e.world == world for rank, p in enumerate(ps)), key=lambda item: item[:2])
        mined = [p for _, _, p in ranked]
        points.extend(mined[: args.max_points] if args.max_points > 0 else mined)
    return done, points


def _write_episodes(path: Path, done: list[tuple[Episode, Outcome, list[DecisionPoint]]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode_id", "world", "density", "seed", "robot_policy", "collided_10s", "success", "time_to_goal", "decision_points"])
        for e, o, ps in done:
            w.writerow([e.id, e.world, e.density, e.seed, e.robot_policy, int(o.collided_10s), int(o.success), "" if o.time_to_goal != o.time_to_goal else round(o.time_to_goal, 6), len(ps)])


def _write_sham(path: Path, verdicts: list[ShamVerdict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["decision_id", "world", "density", "decision_type", "t_d", "recorded_collided_10s", "recorded_success", "recorded_time_to_goal", "reproduces", "agreeing_seeds", "label_seeds", "passed"])
        for v in sorted(verdicts, key=lambda v: v.point.id):
            r = v.point.recorded
            w.writerow([v.point.id, v.point.episode.world, v.point.episode.density, v.point.taken, round(v.point.t_d, 6), int(r.collided_10s), int(r.success), "" if r.time_to_goal != r.time_to_goal else round(r.time_to_goal, 6), int(v.reproduces), v.agreeing_seeds, v.label_seeds, int(v.passed)])


def summary(verdicts: list[ShamVerdict]) -> list[str]:
    """Sham pass rate per density and decision type, one line each, then overall."""
    cells: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for v in verdicts:
        cells[(v.point.episode.density or v.point.episode.world, v.point.taken)].append(v.passed)
    lines = [f"{density:<8} {kind:<11} {sum(ok)}/{len(ok)} = {100.0 * sum(ok) / len(ok):.1f}%" for (density, kind), ok in sorted(cells.items())]
    passed = sum(v.passed for v in verdicts)
    if verdicts:
        lines.append(f"{'all':<8} {'':<11} {passed}/{len(verdicts)} = {100.0 * passed / len(verdicts):.1f}%")
    return lines


def main() -> None:
    args = _parser().parse_args(sys.argv[1:])
    overlap = set(args.seeds) & set(args.label_seeds)
    if overlap:
        sys.exit(f"--label_seeds {sorted(overlap)} also appear in --seeds, a label seed must differ from every episode seed")
    candidates = {w: Candidates.load(args.candidates, scenario_dt(w)) for _, w in args.worlds}
    names = next(iter(candidates.values())).names
    args.out.mkdir(parents=True, exist_ok=True)
    done, points = _factuals(args, candidates)
    _write_episodes(args.out / "episodes.csv", done)
    print(f"{len(points)} decision point(s) from {len(done)} episode(s)", flush=True)
    plan = replay_plan(points, args.label_seeds, names)
    results = []
    with _pool(args.workers) as pool, (args.out / "labels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        futures = [pool.submit(replay_job, *job, candidates[job[0].episode.world]) for job in plan]
        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            results.append(result)
            writer.writerow(label_row(*result))
            if i % 50 == 0 or i == len(plan):
                f.flush()
                print(f"replay {i}/{len(plan)}", flush=True)
    verdicts = sham_verdicts(results, args.label_seeds)
    _write_sham(args.out / "sham.csv", verdicts)
    print("sham pass rate per density and decision type:")
    for line in summary(verdicts):
        print(f"  {line}")
    print(f"BRANCH DONE {args.out}", flush=True)


if __name__ == "__main__":
    main()
