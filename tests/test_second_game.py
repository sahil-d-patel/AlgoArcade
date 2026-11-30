from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from algoarcade.logs import fake
from algoarcade.logs.writer import RollingWriter, run_dir
from algoarcade.viz import second_game, site
from algoarcade.viz.runs_table import sortable_table

# Two windows of 8,192 fake steps hold 8 episodes of each walker.
pytestmark = pytest.mark.filterwarnings("ignore:.*seeds:UserWarning")
WINDOW = 16_384
ENV_STEPS = 32_768


def write(
    root: Path, arm: str, seed: int, experiment: str = "E9", finished: bool = True
) -> pa.Table:
    """A fake run whose every step is in map 1.1, so x is the x_tile. Returns its steps."""
    tables = fake.fake_run(
        f"{experiment}-{arm}-seed{seed}", seed, ENV_STEPS, experiment_id=experiment, arm=arm
    )
    steps = tables["steps"]
    for name in ("map_group", "map_num"):
        steps = steps.set_column(
            steps.schema.get_field_index(name), name, pa.array(np.ones(len(steps)), pa.int16())
        )
    tables["steps"] = steps
    if not finished:
        tables["runs"] = tables["runs"].slice(0, 1)
    for table, batch in tables.items():
        writer = RollingWriter(run_dir(f"{experiment}-{arm}-seed{seed}", root), table, "fake")
        writer.write(batch)
        writer.close()
    return steps


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, pa.Table]:
    root = tmp_path_factory.mktemp("second_game") / "runs"
    steps = write(root, "hold16", 0)
    for seed in range(1, 5):
        write(root, "hold16", seed)
    for seed in range(3):
        write(root, "hold8", seed)
    write(root, "hold8", 3, finished=False)
    write(root, "baseline", 0, experiment="E1")
    return root, steps


def test_progress_is_the_furthest_x_tile_per_episode_averaged_per_window(
    root: tuple[Path, pa.Table],
) -> None:
    path, steps = root
    arms = second_game.load(site.connect(path), WINDOW)
    windows, scores = arms["hold16"]
    assert windows == [WINDOW, 2 * WINDOW]
    assert np.array(scores).shape == (5, 2)
    rows = steps.to_pylist()
    furthest: dict[tuple[int, int], int] = {}
    for row in rows:
        key = (row["env_idx"], row["episode_id"])
        furthest[key] = max(furthest.get(key, 0), row["x"])
    episodes = (
        site.connect(path)
        .sql(
            "SELECT env_idx, episode_id, env_steps FROM episodes "
            "WHERE run_id = 'E9-hold16-seed0' AND NOT is_eval"
        )
        .fetchall()
    )
    first = [furthest[env, episode] for env, episode, end in episodes if end <= WINDOW]
    assert scores[0][0] == pytest.approx(np.mean(first))


def test_unfinished_and_other_experiments_are_left_out(root: tuple[Path, pa.Table]) -> None:
    arms = second_game.load(site.connect(root[0]), WINDOW)
    assert set(arms) == {"hold16", "hold8"}
    assert len(arms["hold8"][1]) == 3


def test_caption_prints_seed_counts_labels_exploratory_and_names_the_test(
    root: tuple[Path, pa.Table],
) -> None:
    arms = second_game.load(site.connect(root[0]), WINDOW)
    text = second_game.caption(arms)
    assert "hold16: 5, hold8: 3" in text
    assert "Exploratory: under five seeds" in text
    assert "test_e9_ppo_config_equals_the_firered_baseline_field_by_field" in text
    assert "Exploratory" not in second_game.caption({"hold16": arms["hold16"]})


def test_empty_panel_says_it_did_not_run(tmp_path: Path) -> None:
    assert "no finished runs" in second_game.caption(second_game.load(site.connect(tmp_path)))


def test_figure_has_a_band_and_a_line_per_arm(root: tuple[Path, pa.Table]) -> None:
    arms = second_game.load(site.connect(root[0]), WINDOW)
    assert len(list(second_game.figure(arms).data)) == 3 * len(arms)


def test_runs_table_has_a_header_to_click_and_escapes_values() -> None:
    html = sortable_table(pa.table({"run_id": ["<b>"], "steps": [None]}))
    assert "<th>run_id</th><th>steps</th>" in html
    assert "&lt;b&gt;" in html
    assert "<td></td>" in html
    assert "http" not in html
