# RL: methods and results

Draft for DOC-05 (#49). Each `[pending: results-v1]` marks a number that waits for the results freeze. Run ids must appear in `docs/results-v1/manifest.json`.

## Methods

### Environment

`AlgoArcadeEnv` (`src/algoarcade/envs/env.py`, `docs/harness-spec.md`). One decision is 24 frames: the button is held for 8 and released for 16. Super Mario Land holds for 16 of the 24 (`hold`; `docs/decisions.md`, 2026-11-20). There are 6 actions: up, down, left, right, A, B.

The observation is a dictionary. The symbolic mode, which every arm uses except E2's pixels, has two keys:

- `vector`: 7 FireRed features in [0, 1]: map group, map number, x, y, party count, party level sum, party HP fraction.
- `grid`: a 2 x 9 x 15 crop around the player, visited tiles and walkable tiles.

E2's pixels mode swaps the grid for the last three decisions' screens, 72 x 80 greyscale each, and adds SB3's NatureCNN. The symbolic policy has 44,359 parameters and the pixels policy 610,279.

Episodes start from a fixed save state and end only on the step budget, which is truncation: `terminated` is always False. S1 gets 71,680 decisions and S0 87,040. An episode never ends on the badge; it is scored as `goal_reached`. Evaluation always starts from the fixed state with the archive off, and `BASELINE_V1` samples its actions (`eval_deterministic` False).

### Reward

Five components pay by default. Each is named, logged as `reward_<name>`, and zero on the reset step and on a no-op step (`src/algoarcade/rewards/`). The weights are the starting guesses from the technical plan and were not tuned.

| Component | Weight | Pays for |
|---|---|---|
| events | 1.0 | each new story flag, from a whitelist of 7 |
| explore | 0.02 | each new `(map_group, map_num, x, y)` this episode (the count bonus) |
| level | 0.5 | a rise in the party level sum, up to a ceiling of 20 |
| badge | 10.0 | each new badge |
| milestone | 2.0 | each new one of the nine milestones (`starter_chosen` to `boulder_badge`) |

Off by default and turned on only in E5: `heal` 0.3, `blackout` -5.0, `anti_loop` -0.01, `anti_spam` -0.02, `time` -0.001.

### Training configuration

`BASELINE_V1` in `src/algoarcade/training/config.py`: the `firered` preset for 15M steps.

| Field | Value |
|---|---|
| Algorithm | PPO, SB3 `MultiInputPolicy` |
| Environments | 16 in `SubprocVecEnv`, spawn |
| Total steps | 15,000,000 |
| Learning rate | 0.0003 |
| `n_steps` | 2,048 per environment (32,768 per rollout) |
| `batch_size` | 4,096 |
| `n_epochs` | 3 |
| Gamma | 0.997 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Entropy coefficient | 0.01 |
| Value coefficient | 0.5 |
| Max grad norm | 0.5 |
| Observation normalization | on |
| Reward normalization | off |
| Checkpoint | every 500,000 steps |
| Evaluation | 5 sampled episodes at 7.5M steps and at the end |
| Archive | off |

Gamma is an explicit field and never the library's 0.99. The batch size is a guess. Each experiment changes one field of this config; E6 also sets 100M steps and the archive on.

### The other learners

- **PQN** (E1): CleanRL's `pqn.py` values at commit 1ed8062, with gamma set to 0.997 (`PQN_CLEANRL`). It keeps the baseline's 16 environments, step budget, observations and reward. Owned trainer (`training/pqn.py`). It was not retuned after the first curves.
- **RND** (E3): replaces the count bonus. Owned PPO with a second value head on the intrinsic return, `int_coef` 0.5 (the RND paper's 1:2 ratio, a guess) and `int_gamma` 0.99; the extrinsic gamma stays 0.997. The input is the tile, a bit per badge, a bit per milestone and the party level sum (`rnd_fields`); the input choice is a guess.
- **Archive resets** (E4, E6): each training reset loads an archived cell with probability `archive_p` 0.5, a guess. The cell carries the save state, the visited set and each progress term's best, so a reward pays nothing up to its best.

## Trainer parity

The TRN-07 gate compares SB3 PPO with the owned PPO at five seeds each (seeds 0 to 4), by the IQM of the deterministic evaluation return with a 95% bootstrap band. It passes when the bands meet at the last checkpoint and at 8 or more of 10 evenly spaced checkpoints. It was due Nov 8; it ran Nov 13 and 14 on the Mac, and passed on Nov 14 (`docs/decisions.md`, 2026-11-14).

![Trainer parity: SB3 PPO against the owned PPO on CartPole, Super Mario Land and seg_02_pallet](../figures/trn07-parity.png)

Final IQM with the 95% interval, SB3 against owned, 5 seeds each:

| Task | SB3 PPO | Owned PPO |
|---|---|---|
| CartPole | 500.0 [500.0, 500.0] | 500.0 [480.0, 500.0] |
| Super Mario Land, 2M steps | 1.9 [1.5, 2.4] | 1.7 [0.6, 2.5] |
| seg_02_pallet, 1M steps | 0.2 [0.1, 0.2] | 0.2 [0.2, 0.2] |

The bands met at all 10 checkpoints on every task. Neither trainer learns seg_02 in 1M steps, so that task tests little. The gate does not cover PQN or RND's second value head.

Trainer for each arm: SB3 PPO for the baseline, E1's PPO, E2 (both arms), E3's none and count, E4 (both arms), E5, E6 and E9; the owned PQN for E1's PQN arm; the owned PPO with a second value head for E3's RND arm. [pending: results-v1] Confirm against the `trainer` column of the runs table.

## Results

The statistic for every row is the IQM over seeds with its 95% percentile bootstrap interval (`algoarcade.training.stats.describe`), the seed count n, and the probability of improvement over the baseline arm. A run's score is the mean `milestone_count` over its last checkpoint's evaluation episodes. E5 and E6 are exploratory and report the mean. A losing or tied arm sits in the same table as the winner.

### Baseline (exploratory, pre-freeze)

The baseline arm ran on the training box from S1: 5 seeds, 15M steps each. The final evaluation return was 45.65, 48.72, 59.35, 33.17 and 53.26 per seed, mean 48.03 (SD 9.78). Every evaluation episode was truncated, no seed earned a badge, and no seed reached a milestone past the 4 that S1 already has. [pending: results-v1] IQM, interval and run ids.

### E1: PPO against PQN

Question: policy gradient or value-based learning, with the same sampling. Arms: PPO (the baseline arm) and PQN. Seeds: 0 to 4. The arms differ in trainer too (see Trainer parity).

[pending: results-v1] Table: arm, n, IQM [95% interval], probability of improvement, run ids.

### E2: symbolic observation against pixels

Question: does a symbolic observation match pixels. Arms: symbolic (the baseline arm) and pixels. Seeds: 0 to 4. The pixels policy adds a CNN, which E2 cannot remove.

[pending: results-v1] Table.

### E3: none, count, RND

Question: does learned novelty beat counts. Arms: none (the baseline reward without explore), count (the baseline arm), RND. Seeds: 0 to 4.

[pending: results-v1] Table.

### E4: archive resets

Question: does returning to the frontier help. Arms: archive off (the baseline arm) and on at `archive_p` 0.5. Seeds: 0 to 4.

[pending: results-v1] Table.

### E5: penalties (exploratory)

Question: do penalties help or hurt. Arms: positive-only and plus-penalties (heal, blackout, anti_loop, anti_spam, time at their starting weights). Seeds: 0 to 2, so the result is exploratory and reports the mean.

[pending: results-v1] Table.

### E6: how far does the best config get (exploratory)

Question: how far does the baseline with the archive on get, for 100M steps. From S1: seeds 0 to 2. From S0: seeds 0 and 1. It ran with the archive on because no E1 to E4 result was in when it was queued. Success is `goal_reached`: the Boulder Badge flag in an evaluation episode with the archive off. The runs outlast the Nov 22 freeze.

[pending: results-v1] Table: for each seed from S1 and from S0, the furthest milestone, the step it was reached, whether it reached Brock, and the run id, including seeds that never reached Brock.

### E9: Super Mario Land (exploratory so far)

Question: does the framework transfer. Super Mario Land 1-1 on PyBoy with FireRed's PPO values, 15M steps, 8 seeds in each of two arms: `hold16` (the Super Mario Land default) and `hold8` (FireRed's hold). Score: the mean furthest x_tile of the training episodes that finished in a seed's last 10% of steps (`scripts/e9.py`).

Exploratory, one seed: `hold16` seed 0 trained 15M steps in 1.46 hours and never left 1-1. Its furthest x_tile with sampled actions was 274. Greedy evaluation stalled by x_tile 59.

[pending: results-v1] Table for both arms over 8 seeds.

## Hack catalogue

Final version in `docs/hack-catalogue.md`. [pending: results-v1]
