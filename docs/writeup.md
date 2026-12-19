# AlgoArcade technical writeup

Draft. Each `[pending: results-v1]` marks something that waits for the results freeze. The three parts under `docs/writeup/` merge into this file in the final pull request (#45).

## Summary

[pending: results-v1] How far RL got on FireRed from S1 and S0, what the LLM arm did on seg_01 to seg_03, and which of E1 to E9 beat their baseline.

Exploratory, before the freeze: the baseline arm (PPO, symbolic observations, count bonus, from S1, 15M steps) ran 5 seeds on the training box. Its final evaluation return averaged 48.03 (SD 9.78). Every evaluation episode ended by truncation, no run earned a badge, and none passed a milestone the start state does not already have.

## Harness

See [harness.md](writeup/harness.md).

## Methods and results: RL

See [rl.md](writeup/rl.md): methods, trainer parity, and E1 to E6 and E9.

## The LLM arm

See [llm.md](writeup/llm.md): the tool ladder, E7, E8, cost, and what the comparison with RL supports.

## Trainer used by each arm

The Nov 14 parity gate passed (`docs/decisions.md`, 2026-11-14), and Stable-Baselines3 (SB3) PPO stayed the default runner. The trainer each arm used follows from the queue (`src/algoarcade/runqueue/train.py`) and from what the owned trainers refuse:

| Experiment and arm | Trainer |
|---|---|
| Baseline (E1 PPO, E2 symbolic, E3 count, E4 archive off) | SB3 PPO |
| E1 PQN | Owned PQN (`training/pqn.py`) |
| E2 pixels | SB3 PPO (the owned trainer has no CNN) |
| E3 none | SB3 PPO |
| E3 RND | Owned PPO with a second value head (`training/ppo.py`) |
| E4 archive on, E6 | SB3 PPO (the owned trainer refuses archive resets) |
| E5, E8, E9 | SB3 PPO |

E1 and E3 therefore change the trainer as well as the factor. The gate found no detectable difference between SB3 PPO and the owned PPO on CartPole, Super Mario Land and seg_02. It does not cover PQN, which has no SB3 counterpart. [pending: results-v1] Check each arm's `trainer` column in the runs table against this table.

## Machine used by each seed

We train on two machines, the training box (Windows, mGBA 0.10.2) and a Mac (mGBA 0.10.5). This is the split as queued on Dec 19, when some of these runs had not finished:

| Experiment and arm | Training box | Mac |
|---|---|---|
| Baseline (E1 PPO, E2 symbolic, E3 count, E4 archive off) | Seeds 0 to 4 | |
| E1 PQN | | Seeds 0 to 4 |
| E2 pixels | Seeds 0 to 4 | |
| E3 none, E3 RND | | Seeds 0 to 4 |
| E4 archive on | Seeds 0 to 4 | |
| E5 positive-only, E5 plus-penalties | Seeds 0 to 2 | |
| E6 from S1 | Seed 2 | Seeds 0 and 1 |
| E6 from S0 | | Seeds 0 and 1 |
| E9 `hold16` | Seed 0 | |

E1 and E3 therefore compare Mac runs with a baseline trained on the box. A replay from boot left the same RAM on both versions after 1,000 frames (`docs/decisions.md`, 2026-11-25). We have not trained the same arm and seed on both machines. [pending: results-v1] Check each run's `machine` column in the runs table against this table.

## Goals reached

[pending: results-v1] Every Must, Should and Stretch goal marked reached, partly reached or not run. Brock from S1, Brock from S0 and E8 are reported as they landed.

## Negative results

[pending: results-v1] Every arm in E1 to E9 that did not beat its baseline, with its statistics.

## Limitations

- Under five seeds: E5 (3 per arm), E6 (3 from S1, 2 from S0) and E8 (3 per arm). They are exploratory and report the mean, because the IQM equals the mean below 4 seeds.
- No arm and seed ran on both machines. E1 and E3 change the machine as well as the factor, E6 from S1 mixes both, and the parity gate ran on the Mac.
- 10 LLM attempts per cell. Ten successes in ten has an exact 95% lower bound of 0.69, so cells with overlapping intervals are not ranked ([llm.md](writeup/llm.md)).
- Success rates come from sampled actions. A greedy policy replays one episode from a fixed start state (`docs/decisions.md`, 2026-11-14).
- Gamma, the explore weight, `archive_p` and the other starting values are guesses from the technical plan, not tuned. E6 ran with the archive on because no E1 to E4 result was in when it was queued.
- Prior work is not like for like. pokemonred_puffer beat the game only with scripted helpers on. The PokeAgent action counts are for Emerald. We found no public RL result reaching Brock on FireRed. [pending: results-v1] Re-check before claiming a first.
- The Brock runs (E6) outlast the Nov 22 results freeze. [pending: results-v1] The step each had reached at the freeze.

## Next steps

[pending: results-v1] Written once the results are in.

## Reproduction

Everything runs through `uv`. FireRed needs `data/roms/firered.gba`, the start states (`scripts/capture_states.py`) and the map data (`scripts/fetch_maps.py`); `docs/setup.md` has the steps. Do not debug on the box: try a file locally with one environment and 1,000 steps, then queue it.

Submit the files in this order, so the arms that share the baseline train first and E6 from S1 trains ahead of E6 from S0 (`docs/setup.md`, Training box). `--dry-run` prints the runs without queueing them.

```sh
uv run python -m algoarcade.runqueue submit experiments/baseline.py
uv run python -m algoarcade.runqueue submit experiments/e4_archive.py
uv run python -m algoarcade.runqueue submit experiments/e1_pqn.py
uv run python -m algoarcade.runqueue submit experiments/e3_rnd.py
uv run python -m algoarcade.runqueue submit experiments/e2_observations.py
uv run python -m algoarcade.runqueue submit experiments/e5_penalties.py
uv run python -m algoarcade.runqueue submit experiments/e6_brock_s1.py
uv run python -m algoarcade.runqueue submit experiments/e6_brock_s0.py
uv run python -m algoarcade.runqueue submit experiments/e9_super_mario_land.py
uv run python -m algoarcade.runqueue run
```

E7 calls the Anthropic API and is not queued. E8 needs an LLM seg_05 attempt that reached its goal before the curriculum arm can start (the command is in `experiments/e8_curriculum.py`).

| Experiment | Experiment file | Seeds | Rebuild the table from the Parquet logs |
|---|---|---|---|
| Baseline arm | `experiments/baseline.py` (arm `v1`) | 0 to 4 | `uv run python -m algoarcade.viz.comparison` |
| E1 | `experiments/e1_pqn.py` (arm `pqn`) | 0 to 4 | `uv run python scripts/e1.py --runs-dir data/runs --out <png>` |
| E2 | `experiments/e2_observations.py` (arm `pixels`) | 0 to 4 | `uv run python -m algoarcade.viz.comparison` |
| E3 | `experiments/e3_rnd.py` (arms `none`, `rnd`; count is the baseline arm) | 0 to 4 | `uv run python -m algoarcade.viz.e3_e5` |
| E4 | `experiments/e4_archive.py` (arm `on`) | 0 to 4 | `uv run python -m algoarcade.viz.comparison` |
| E5 | `experiments/e5_penalties.py` (arms `positive-only`, `plus-penalties`) | 0 to 2 | `uv run python -m algoarcade.viz.e3_e5` |
| E6 from S1 | `experiments/e6_brock_s1.py` | 0 to 2 | `uv run python -m algoarcade.viz.registry` (furthest milestone per run) |
| E6 from S0 | `experiments/e6_brock_s0.py` | 0 to 1 | `uv run python -m algoarcade.viz.registry` |
| E7 | `uv run python -m algoarcade.agent.grid run --max-dollars <cap> --budget <total>` | 10 attempts per cell | `uv run python -m algoarcade.agent.grid summary` |
| E8 | `experiments/e8_curriculum.py` (arms `none`, `curriculum`) | 0 to 2 | `uv run python scripts/e8_summary.py` |
| E9 | `experiments/e9_super_mario_land.py` (arms `hold16`, `hold8`) | 0 to 7 | `uv run python scripts/e9.py data/runs/run_id=E9-*` |

E7's `<cap>` and `<total>`: [pending: results-v1].

`uv run poe results` checks `data/runs` against `docs/results-v1/manifest.json` and writes `docs/results-v1/headline.json`. The parity figure comes from `uv run python scripts/parity.py --runs-dir data/runs/parity --out <png>`.

## Sources

[pending: results-v1] The reference list for the claims under Limitations.
