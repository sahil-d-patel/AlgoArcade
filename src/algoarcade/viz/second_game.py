"""The second-game panel (E9): Super Mario Land level progress per training window, the IQM over
seeds with its 95% bootstrap band, one curve per arm. Contract: docs/technical-plan.md,
Experiments and Visualization.

Level progress is the one scripts/e9.py reports: an episode's furthest x_tile in 1-1 (map 1.1).
A run's value in a window is the mean over the training episodes that ended in it. Only finished
runs count. The steps table keeps every fourth decision, so an episode's furthest tile can read a
few tiles short.
"""

import duckdb
import numpy as np
import plotly.graph_objects as go

from algoarcade.training import stats
from algoarcade.viz.comparison import CURRENT, iqm_curve
from algoarcade.viz.decomposition import WINDOW_STEPS

EXPERIMENT = "E9"
TEST = "test_e9_ppo_config_equals_the_firered_baseline_field_by_field"


def load(
    con: duckdb.DuckDBPyConnection, window_steps: int = WINDOW_STEPS
) -> dict[str, tuple[list[int], list[list[float]]]]:
    """Each arm's window end steps and its (seeds, windows) level progress. An arm keeps the
    windows every one of its seeds has an episode in."""
    rows = con.sql(
        f"""
        WITH finished AS (
            SELECT run_id, seed, arm FROM ({CURRENT})
            WHERE status = 'finished' AND experiment_id = $experiment
        ),
        furthest AS (
            SELECT run_id, env_idx, episode_id, max(x) AS x_tile
            FROM steps WHERE map_group = 1 AND map_num = 1
            GROUP BY ALL
        )
        SELECT arm, finished.seed, (env_steps - 1) // $window * $window + $window, avg(x_tile)
        FROM episodes JOIN finished USING (run_id) JOIN furthest USING (run_id, env_idx, episode_id)
        WHERE NOT is_eval
        GROUP BY ALL
        ORDER BY arm, seed, 3
        """,
        params={"experiment": EXPERIMENT, "window": window_steps},
    ).fetchall()
    points: dict[str, dict[int, dict[int, float]]] = {}
    for arm, seed, step, value in rows:
        points.setdefault(arm, {}).setdefault(seed, {})[step] = value
    arms = {}
    for arm, seeds in points.items():
        steps = sorted(set.intersection(*(set(by_step) for by_step in seeds.values())))
        if steps:
            arms[arm] = (steps, [[by_step[step] for step in steps] for by_step in seeds.values()])
    return arms


def figure(arms: dict[str, tuple[list[int], list[list[float]]]]) -> go.Figure:
    return iqm_curve(
        {arm: (steps, np.array(scores)) for arm, (steps, scores) in arms.items()},
        "Super Mario Land 1-1: IQM level progress, 95% bootstrap band",
        "environment steps",
        "level progress, furthest x_tile",
    )


def caption(arms: dict[str, tuple[list[int], list[list[float]]]]) -> str:
    if not arms:
        return f"{EXPERIMENT} has no finished runs, so there is no second-game result yet."
    seeds = ", ".join(f"{arm}: {len(scores)}" for arm, (_, scores) in arms.items())
    text = f"Seeds per arm, {seeds}."
    if min(len(scores) for _, scores in arms.values()) < stats.HEADLINE_SEEDS:
        text += " Exploratory: under five seeds."
    return (
        f"{text} The PPO config is FireRed's baseline, checked field by field by `{TEST}` "
        "in tests/training/test_e9.py."
    )
