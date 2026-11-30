# Reverse engineering and the harness

The harness reads a game's state from emulator memory, so every number a reward or a log uses is only as good as an address. This section says where the FireRed addresses come from, how each field is checked, the one trap that breaks reads silently, and what the backend tests prove. The contract is `docs/harness-spec.md`.

## Where addresses come from

Every FireRed address is a symbol from the pret/pokefirered `symbols` branch, fetched by `scripts/fetch_symbols.py` at commit `3b401eaf14f193946899eb7c056d5ac02a470126`. The two files are `pokefirered.sym` (rev 0) and `pokefirered_rev1.sym`. They stay in `data/pokefirered/`, outside git.

The repository is unlicensed and the code is Game Freak's, so we commit no decompilation source and no symbol file. We commit a hand-curated table, `ADDRESSES` in `src/algoarcade/games/firered/addresses.py`. It is keyed by ROM SHA-1, because ROM function addresses differ between revisions, and each entry holds an address and the commit it came from. It has 25 entries per revision. Flag, variable and item ids are in `IDS` (11 entries), each with its source file.

Struct offsets inside the save blocks and the party come from the decompilation's headers at `e93eb12a336fb97df420b0961753d8a3713c9fcc`, the source commit the pinned symbol build was made from. Harness-spec, FireRed memory map, lists each field with its symbol and source file.

Rules:

- An address from a wiki, a forum or memory is not accepted. A new one needs a symbol name and a commit.
- File-local statics in the symbol files carry a numeric suffix that changes between builds (`sGengarScroll.182`, `sGengarScroll.185`). We match on the base name.
- A ROM whose SHA-1 is not in `src/algoarcade/rom.py` is an error, never a warning.

Super Mario Land follows the same rule with different sources: the kaspermeerts/supermarioland disassembly at `618d00ed6c330928e106719533c6e294ae5d5726`. Two addresses have no label there, and the reader takes them from PyBoy's game wrapper (decisions.md, 2026-10-27).

## How each field is validated

`FireRedState` has 24 fields and 6 derived properties (`location`, `party_count`, `badge_count`, `party_level_sum`, `party_hp_frac`, `milestone_count`). Each field is read from a captured save state whose true value we know from the game's screen, such as the trainer card for money and the party screen for level and HP. A second capture holds a different value, so a constant cannot pass. `tests/test_firered_fields.py` holds the captures, each pinned by SHA-256 and by the ROM revision it was made on, and each runs only on that revision.

Count, from one run on this machine (FireRed rev 1 ROM present):

```
$ uv run pytest tests/test_firered_fields.py tests/test_firered_milestones.py tests/test_firered_reader.py -q
422 passed, 50 skipped
```

The 50 skips are the rev 0 captures, which skip on a rev 1 ROM. A rev 0 ROM runs them and skips the rev 1 ones.

- 22 of the 24 fields have a passing test against a screen-read capture: `map_group`, `map_num`, `x`, `y`, `party`, `money`, `badge_flags`, `trainers_defeated`, `pokedex_owned`, `pokedex_seen`, `in_battle`, `text_active`, `text_box_open`, `text_progress`, `script_active`, `controls_locked`, `story_flags`, `world_map_flags`, `text_speed`, `battle_scene_off`, `battle_own` and `battle_enemy`.
- 2 have only a fake-memory test (`test_event_flags_and_parcel_follow_the_save_block` in `tests/test_firered_reader.py`): `event_flags` and `parcel_delivered`. `milestone_count` reads them and is checked on real states in `tests/test_firered_milestones.py`.
- All 6 properties are checked on captures.

When a symbol does not explain a byte, we diff two save states that differ by one change. `uv run python scripts/state_diff.py A.state B.state` loads both and prints each EWRAM byte that differs as `0xADDRESS: old -> new`. Run on `validate_bedroom_default.state` and `validate_bedroom.state`, which differ in the saved text speed and battle scene options, it printed 10,134 lines. Two of them were the option bytes:

```
0x020245d4: 00 -> 02
0x020245d5: 00 -> 04
```

The save block sits at a different address in each state (gSaveBlock2Ptr is `0x020245a0` in the first and `0x020245c0` in the second), so a diff mixes data that moved with data that changed. Subtract each state's pointer from the address: here both option bytes are at gSaveBlock2Ptr + `0x14` and + `0x15` in the second state. Prefer two states with the same pointer.

Not covered: `badge_flags` has one nonzero capture (`brock_goal.state`, one badge), so badges 2 to 8 are untested. The 50 rev 0 cases did not run here.

## The pointer relocation trap

Most FireRed fields live in SaveBlock1 or SaveBlock2, and the game reaches them through `gSaveBlock1Ptr` (`0x03005008`) and `gSaveBlock2Ptr` (`0x0300500C`). On every warp and every return from a battle or full-screen menu the game moves both blocks (`SetSaveBlocksPointers`, `src/load_save.c`). The offset above the base is one of 32 values, 0 to 0x7C in steps of 4. An address read once and kept is wrong after the next warp. The wrong read is still a believable number, so nothing crashes.

`FireRedReader.read` follows five rules:

- It reads the pointer on every call and never stores the address it points to.
- It checks that each pointer is 0 to 0x7C bytes above its block, in steps of 4. Anything else raises `StateNotReady`.
- Both pointers must sit at the same offset. Two different offsets raise `StateNotReady`.
- On the frame the blocks move, the pointers change before the data is copied. In per-frame replays on rev 1, `pokedex_owned` and `pokedex_seen` read 0 for one frame at 3 block moves in 31,816 reads. A consumer of a count needs two consecutive reads that agree.
- An empty block (position (0, 0, 0, 0) and no party, as on the title screen) raises `StateNotReady`.

Evidence, from a throwaway script that is not in the repo. It loads `validate_starter.state` (rev 1, SHA-1 `dd5945db9b930750cb39d00c84da8571feebf417`), replays the `rival_text`, `battle`, `after_battle` and `pallet` segments of `scripts/capture_validation_states.py` one input at a time, and prints each change of `gSaveBlock1Ptr`. gSaveBlock1 is `0x0202552C`.

```
start validate_starter.state 0x202558c 0x20245e8 (4, 3, 9, 5)
battle: gSaveBlock1Ptr 0x0202558c -> 0x02025560 (gSaveBlock1+0x60 -> +0x34); location (4, 3, 6, 8) -> (4, 3, 6, 8); gSaveBlock2Ptr 0x020245e8 -> 0x020245bc
after_battle: gSaveBlock1Ptr 0x02025560 -> 0x02025588 (gSaveBlock1+0x34 -> +0x5c); location (4, 3, 6, 8) -> (4, 3, 6, 8); gSaveBlock2Ptr 0x020245bc -> 0x020245e4
pallet: gSaveBlock1Ptr 0x02025588 -> 0x0202557c (gSaveBlock1+0x5c -> +0x50); location (4, 3, 6, 12) -> (3, 0, 16, 14); gSaveBlock2Ptr 0x020245e4 -> 0x020245d8
end 0x202557c (3, 0, 16, 14)
```

The warp is the last row: stepping out of Oak's Lab (map group 4, number 3) to Pallet Town (3, 0) moved `gSaveBlock1Ptr` from `0x02025588` to `0x0202557c`. The two battle rows show a battle moving it with no change of location. `gSaveBlock2Ptr` moved by the same amount each time.

## What the conformance suite proves, and what it does not

`tests/conformance/test_backend.py` runs four tests against every backend in its `BACKENDS` registry. A new backend adds one entry and must pass. The registry has `fake`, `mgba` (FireRed), `pyboy` (Super Mario Land) and `pyboy_probe`, a 15-byte Game Boy program of our own that CI runs without a ROM. The `mgba` and `pyboy` cases need a ROM and skip without one.

```
$ uv run pytest tests/conformance -q
16 passed, 1 warning
```

Run on Windows with both ROMs present. `uv run pytest tests/conformance --collect-only -q` lists the 16 ids, four tests by four backends:

| Test | What it proves |
|---|---|
| `test_same_state_and_inputs_give_the_same_ram_at_every_step` | From one saved state, eight inputs give the same RAM hash at every step on a replay, and the RAM changed at least once, so the check is not vacuous. |
| `test_save_then_load_restores_ram` | Save, step five frames, load: the RAM block is back exactly. |
| `test_screen_is_rgb_uint8_and_a_copy` | The frame is a height by width by 3 uint8 array, and changing it does not change the next frame. |
| `test_read_outside_memory_raises` | `read` on the first address past the backend's memory raises `ValueError`. |

Each is run as `[fake]`, `[mgba]`, `[pyboy]` and `[pyboy_probe]`.

What it does not prove:

- That a reader is right. The suite never reads a game field. Field validation is the previous part.
- That two backends agree. Each is compared with itself.
- That determinism holds past eight inputs from one state, or on another OS. The cross-OS check was a separate run: EWRAM plus IWRAM hashed the same after 1,000 frames on Windows, macOS and Linux (decisions.md, 2026-11-25).
- That a loaded state restores anything but RAM. The round trip compares one block (EWRAM on mGBA, `0xC000` to `0xDFFF` on PyBoy), not the CPU, the screen or the RNG.
- That the screen is the right picture. It checks shape, type and copy only.
- Anything about Super Mario Land from `pyboy_probe`. It checks `PyBoyBackend`, not the game.
- The ROM guard. It is in `tests/test_rom.py`.
- The `fake` case is a toy game we wrote, so it passes by construction.
