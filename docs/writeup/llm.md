# The LLM arm

Draft for DOC-06 (#50). Each `[pending: results-v1]` marks a number that waits for the results freeze. No attempt was run for this draft.

## Setup

A language model plays the same FireRed harness and start states as the RL policies, through an MCP server (`src/algoarcade/agent/server.py`) on stdio. One server process owns one emulator, and every attempt gets a fresh process.

### Tools and levels

| Tool | Level | Returns |
|---|---|---|
| `get_state` | L0 | At L0 only a 2x PNG of the screen. From L1 the state as JSON, and the PNG when asked |
| `press` | L0 | `buttons`: a list of A, B, SELECT, START, RIGHT, LEFT, UP, DOWN, R, L, one 24-frame decision each, then as `get_state` |
| `navigate_to` | L2 | A* over the current map's live collision grid to a tile `(x, y)`. Stops on arrival, a battle, a text box, a map change, no path or its press cap |
| `advance_dialogue` | L2 | Presses A until the text box closes or a menu waits. Returns the text |

L0 is `press` and a screenshot. L1 adds the state JSON. L2 adds `navigate_to` and `advance_dialogue`. One system prompt serves all three levels, so a level differs from the next only in its tools.

### Caps

- Actions: an action is one button press, whichever tool made it. `grid.py` caps an attempt at 300 (`max_actions`). The loop lowers `press`'s button list or a tool's `max_presses` to the presses left.
- Tool press caps: `navigate_to` 400 and `advance_dialogue` 60 by default, then cut to the presses left.
- Dollars: a hard cap per attempt. Before each request the loop adds an upper bound on that request's cost to the spend so far and stops if the sum would pass the cap. The cap is a required argument, not set in code: unknown, [pending: results-v1].
- Grid budget: `--budget` stops the grid before an attempt whose cap could pass it. Required, not set in code: unknown, [pending: results-v1].
- Reply length: `max_tokens` 4,096 per request.
- Wall-clock time: no cap in the code.

An attempt stops at the goal, at the action cap, before a request that could pass the dollar cap, or when the model stops calling tools.

### Models

Haiku 5.5 (`claude-haiku-5-5`) at L0, L1 and L2, and Opus 5.5 (`claude-opus-5-5`) at L2. Prices per million tokens are in `PRICES` in `src/algoarcade/agent/loop.py`, each with its source:

| Model | Input | Output | Cache write | Cache read |
|---|---|---|---|---|
| Haiku 5.5, prompts up to 100K tokens | $0.10 | $0.50 | $0.125 | $0.01 |
| Haiku 5.5, longer prompts | $0.50 | $2.50 | $0.625 | $0.05 |
| Opus 5.5 | $4.00 | $20.00 | $5.00 | $0.20 |

The cache-write prices are assumptions (1.25 times input); Anthropic's table lists none. [pending: results-v1] The model ids as run, from the runs table.

### Segments and grading

Success is graded from game memory by the manifest's goal, never from the path the agent took. The loop checks the state after every press, at every level, so an L0 attempt is graded though the model never sees the state.

| Segment | Predicate (`src/algoarcade/games/firered/manifest.py`) |
|---|---|
| seg_01_house | `left_house`: the map is Pallet Town |
| seg_02_pallet | `entered_route1`: the map is Route 1 |
| seg_03_rival | `won_rival_battle`: in Oak's Lab, first party member at level 6 or more, not in battle |
| seg_05_forest (E8) | `left_forest_north`: the map is Route 2's Viridian Forest north entrance |
| s0 (the long attempt) | `entered_viridian`: the map is Viridian City |

E7 runs seg_01 to seg_03. E6 grades the RL runs on the Boulder Badge flag instead. The long attempt stops at Viridian City, short of Brock.

## E7: the tool ladder

Ten attempts for each cell, each from a fresh server and the same start state; an attempt whose start state hash differs is refused. The cells: Haiku 5.5 at L0, L1 and L2, and Opus 5.5 at L2, on seg_01, seg_02 and seg_03: 12 cells, 120 attempts planned.

`uv run python -m algoarcade.agent.grid summary` prints one row per cell from the Parquet logs. Intervals are exact binomial (Clopper-Pearson), `scipy.stats.binomtest(k, n).proportion_ci(method="exact")`. A cell with no success shows dollars per success as "none", with the total dollars beside it. A cell that did not run is listed as not run.

[pending: results-v1] Table, one row per cell: model, level, segment, attempts, successes, rate with 95% interval, median presses to the goal, dollars per success, total dollars.

## E8: curriculum

The curriculum arm starts RL episodes on seg_05_forest from the states a successful LLM attempt saved, moving one state earlier at 80% goal rate over 100 episodes. The none arm starts from the fixed state. Both evaluate from the fixed state. 3 seeds per arm, exploratory. The runs were deferred on Nov 20 (`docs/decisions.md`).

[pending: results-v1] Three-seed result with run ids for each arm, or one sentence saying it was not run and why. The long attempt from S0: dollars, actions and furthest milestone.

## Cost

[pending: results-v1] Dollars and tokens per model, from the per-step token logs, against the technical plan's estimate of $200 to $500 for the whole arm. That estimate is arithmetic on list prices and assumed token counts and was never verified. Total dollars is the sum of `llm_cost_usd` over the runs' steps.

## Comparison with RL

The unit both arms share is button presses to the goal. RL's is the goal step of the successful evaluation episodes; the LLM's is `goal_step` of its successful attempts (`uv run python -m algoarcade.viz.cost_table`).

[pending: results-v1] Presses to goal for LLM and RL on seg_01 to seg_03.

What the comparison does not show:

- 10 attempts per cell. Ten successes in ten has an exact 95% interval of [0.69, 1.00], so a cell at 10 of 10 is not shown to beat one at 8 of 10. Cells whose intervals overlap are not ranked.
- The segments stop well before Brock. A result on seg_01 to seg_03 says nothing about the 71,680-decision S1 task that E6 scores on the Boulder Badge.
- Dollars and training steps are different units. An LLM attempt costs dollars and no training; an RL run costs box hours and then plays free. Neither converts into the other here.
- An RL rate averages sampled episodes of one trained policy. An LLM rate counts independent attempts of one prompt. They share a goal predicate, not a sampling unit.
- One system prompt, never tuned. A different prompt could move a cell.
