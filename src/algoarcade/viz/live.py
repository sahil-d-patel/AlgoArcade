"""Live demo: trained agents play in the browser, one emulator per cell, beside the training
curves of every run and the run the queue is training now.

    python -m algoarcade.viz.live --port 8050

Then open http://localhost:8050. The cells are the final checkpoint of every baseline seed, the
E9 Super Mario Land run and a "training now" cell that plays the newest checkpoint of the run the
queue is running and swaps in each new checkpoint as it is written. Each cell is its own process
on the CPU with one torch thread, so the queue's run keeps the GPU. Actions are sampled from the
policy, as FireRed's evaluation does. The speed control sets decisions per second for every cell.
"""

import base64
import contextlib
import csv
import io
import json
import multiprocessing as mp
import queue
import re
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch
import tyro
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from algoarcade.training.config import load_config
from algoarcade.training.games import env_factory

RUNS = Path(__file__).resolve().parents[3] / "data" / "runs"
IMAGES = RUNS.parent / "videos" / "demo"
PAGE = Path(__file__).with_name("live.html")
MAP_GROUPS = RUNS.parent / "pokefirered" / "data" / "maps" / "map_groups.json"
# Frames sent to the browser per cell per second; faster play skips frames, not decisions.
SEND_FPS = 20
CHECKPOINT_POLL_S = 30
POINTS = 300


@dataclass(frozen=True)
class Cell:
    title: str
    # A step_<n>.zip, or "" for the newest checkpoint of the run the queue is training.
    checkpoint: str
    seed: int


def run_dirs() -> list[Path]:
    return sorted(p for p in RUNS.glob("run_id=*") if (p / "config.json").is_file())


def queue_entries() -> list[dict[str, Any]]:
    path = RUNS / "queue" / "queue.json"
    return json.loads(path.read_text()) if path.is_file() else []


def run_dir_of(name: str) -> Path | None:
    dirs = sorted(RUNS.glob(f"run_id={name}-*"))
    return dirs[-1] if dirs else None


def checkpoints(run: Path) -> list[Path]:
    """Checkpoints with their normalisation file beside them, oldest first, skipping any written
    in the last few seconds."""
    now = time.time()
    found = [
        zip_
        for zip_ in (run / "checkpoints").glob("step_*.zip")
        if zip_.with_suffix(".pkl").is_file() and now - zip_.stat().st_mtime > 5
    ]
    return sorted(found, key=lambda p: int(p.stem.removeprefix("step_")))


def training_checkpoint() -> Path | None:
    """The newest checkpoint of the PPO run the queue is running, else of the run that finished
    last."""
    running = [e for e in queue_entries() if e.get("status") == "running"]
    candidates = [d for e in running if (d := run_dir_of(e["name"]))]
    candidates += sorted(run_dirs(), key=lambda d: d.stat().st_mtime, reverse=True)
    for run in candidates:
        if json.loads((run / "config.json").read_text()).get("pqn"):
            continue
        if found := checkpoints(run):
            return found[-1]
    return None


def default_cells() -> list[Cell]:
    cells = []
    for run in run_dirs():
        config = json.loads((run / "config.json").read_text())
        found = checkpoints(run)
        if not found or len(found) * config["checkpoint_every"] < config["total_timesteps"]:
            continue
        if config["experiment_id"] == "baseline":
            cells.append(Cell(f"FireRed · baseline seed {config['seed']}", str(found[-1]), 0))
        elif config["env_id"] == "super_mario_land":
            cells.append(Cell("Super Mario Land · E9", str(found[-1]), 0))
    cells.sort(key=lambda c: (c.title.startswith("Super"), c.title))
    return [*cells, Cell("FireRed · training now", "", 0)]


def map_names() -> dict[tuple[int, int], str]:
    if not MAP_GROUPS.is_file():
        return {}
    groups = json.loads(MAP_GROUPS.read_text())
    return {
        (g, n): re.sub(r"(?<=[a-z])(?=[A-Z0-9])", " ", name).replace("_", " ")
        for g, group in enumerate(groups["group_order"])
        for n, name in enumerate(groups[group])
    }


def load(path: Path, env: Any, *, norm_obs: bool) -> tuple[PPO, VecNormalize | None]:
    model = PPO.load(path, device="cpu")
    if not norm_obs:
        return model, None
    # Only normalize_obs is called on it, which never updates the statistics.
    return model, VecNormalize.load(str(path.with_suffix(".pkl")), DummyVecEnv([lambda: env]))


def play(index: int, cell: Cell, out: Any, speed: Any, stop: Any) -> None:  # noqa: C901, PLR0915
    """One cell's process: episodes back to back, each from the run's start state."""
    torch.set_num_threads(1)
    names = map_names()
    episode = 0
    while not stop.is_set():
        checkpoint = Path(cell.checkpoint) if cell.checkpoint else training_checkpoint()
        if checkpoint is None:
            time.sleep(CHECKPOINT_POLL_S)
            continue
        config = load_config(checkpoint.parents[1] / "config.json")
        weights = config.reward_weights
        make, _, _ = env_factory(
            config.env_id, config.start_state, weights, config.obs_mode, config.hold, render=True
        )
        env = make()
        budget = env.get_wrapper_attr("_step_budget")
        backend = env.get_wrapper_attr("backend")
        model, normalize = load(checkpoint, env, norm_obs=config.norm_obs)
        run = checkpoint.parents[1].name.removeprefix("run_id=")
        obs, _ = env.reset(seed=cell.seed + 1000 * episode)
        totals = dict.fromkeys(weights, 0.0)
        episode_return, step, truncated, best_x = 0.0, 0, False, 0
        sent, polled, started, pace = 0.0, time.monotonic(), time.monotonic(), time.monotonic()
        rate_steps, rate_time, rate = 0, time.monotonic(), 0.0
        while not truncated and not stop.is_set():
            if not cell.checkpoint and time.monotonic() - polled > CHECKPOINT_POLL_S:
                polled = time.monotonic()
                newest = training_checkpoint()
                if newest and newest.parents[1] != checkpoint.parents[1]:
                    break
                if newest and newest != checkpoint:
                    checkpoint = newest
                    model, normalize = load(checkpoint, env, norm_obs=config.norm_obs)
            policy_obs = normalize.normalize_obs(obs) if normalize else obs
            action = model.predict(policy_obs, deterministic=False)[0]
            obs, reward, _, truncated, info = env.step(action)
            step += 1
            episode_return += float(reward)
            for name, weight in weights.items():
                totals[name] += weight * info[f"reward/{name}"]
            location = tuple(int(v) for v in info["location"])
            if config.env_id == "super_mario_land":
                best_x = max(best_x, location[2])
                place = f"World {location[0]}-{location[1]}"
            else:
                place = names.get((location[0], location[1]), f"map {location[0]}.{location[1]}")
            rate_steps += 1
            now = time.monotonic()
            if now - rate_time >= 1:
                rate, rate_steps, rate_time = rate_steps / (now - rate_time), 0, now
            if now - sent >= 1 / SEND_FPS or truncated:
                sent = now
                buffer = io.BytesIO()
                Image.fromarray(np.asarray(backend.screen())).save(buffer, "PNG", compress_level=1)
                state = {
                    "i": index,
                    "title": cell.title,
                    "game": config.env_id,
                    "run": run,
                    "checkpoint": int(checkpoint.stem.removeprefix("step_")),
                    "episode": episode + 1,
                    "step": step,
                    "budget": budget,
                    "return": round(episode_return, 3),
                    "place": place,
                    "location": location,
                    "milestones": info.get("milestone_count"),
                    "badges": info.get("badge_count", 0),
                    "best_x": best_x,
                    "goal": bool(info.get("goal")),
                    "totals": {k: round(v, 3) for k, v in totals.items()},
                    "rate": round(rate, 1),
                    "seconds": round(now - started),
                }
                png = base64.b64encode(buffer.getvalue()).decode()
                with contextlib.suppress(queue.Full):
                    out.put_nowait((index, json.dumps({"png": png, **state})))
            target = speed.value
            if target > 0:
                pace = max(pace + 1 / target, time.monotonic() - 1)
                time.sleep(max(0.0, pace - time.monotonic()))
        env.close()
        episode += 1


def series(path: Path, x: str, y: str) -> list[list[float]]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        rows = [(r[x], r[y]) for r in csv.DictReader(f) if r.get(x) and r.get(y)]
    stride = max(1, len(rows) // POINTS)
    picked = rows[::stride] + ([rows[-1]] if rows and (len(rows) - 1) % stride else [])
    return [[float(a), float(b)] for a, b in picked]


def runs_summary() -> dict[str, Any]:
    entries = queue_entries()
    status = {e["name"]: e for e in entries}
    runs = []
    for run in run_dirs():
        config = json.loads((run / "config.json").read_text())
        name = re.sub(r"-\d{8}-\d{6}$", "", run.name.removeprefix("run_id="))
        progress = series(run / "progress.csv", "time/total_timesteps", "rollout/ep_rew_mean")
        fps = series(run / "progress.csv", "time/total_timesteps", "time/fps")
        elapsed = series(run / "progress.csv", "time/total_timesteps", "time/time_elapsed")
        runs.append(
            {
                "name": name,
                "experiment": config["experiment_id"],
                "arm": config["arm"],
                "seed": config["seed"],
                "game": config["env_id"],
                "total": config["total_timesteps"],
                "status": status.get(name, {}).get("status", "done"),
                "curve": progress,
                "eval": series(run / "eval.csv", "step", "mean_return"),
                "steps": progress[-1][0] if progress else 0,
                "fps": fps[-1][1] if fps else 0,
                "hours": elapsed[-1][1] / 3600 if elapsed else 0,
            }
        )
    counts: dict[str, dict[str, int]] = {}
    for e in entries:
        group = counts.setdefault(e["name"].split("-")[0], {})
        group[e["status"]] = group.get(e["status"], 0) + 1
    return {"runs": runs, "queue": counts, "images": sorted(p.name for p in IMAGES.glob("*.*"))}


class Hub:
    """The newest message of every cell, for any number of browser streams."""

    def __init__(self, inbox: Any) -> None:
        self.inbox = inbox
        self.latest: dict[int, tuple[int, str]] = {}
        self.version = 0
        self.changed = threading.Condition()
        threading.Thread(target=self.collect, daemon=True).start()

    def collect(self) -> None:
        while True:
            index, message = self.inbox.get()
            with self.changed:
                self.version += 1
                self.latest[index] = (self.version, message)
                self.changed.notify_all()


def handler(hub: Hub, cells: list[Cell], speed: Any) -> type[BaseHTTPRequestHandler]:  # noqa: C901
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def send(self, body: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/":
                self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/cells":
                body = {"cells": [asdict(c) for c in cells], "speed": speed.value}
                self.send(json.dumps(body).encode(), "application/json")
            elif url.path == "/api/runs":
                self.send(json.dumps(runs_summary()).encode(), "application/json")
            elif url.path == "/api/speed":
                speed.value = float(parse_qs(url.query)["v"][0])
                self.send(b"{}", "application/json")
            elif url.path.startswith("/img/"):
                path = IMAGES / Path(url.path).name
                kinds = {".png": "image/png", ".html": "text/html", ".mp4": "video/mp4"}
                if not path.is_file() or path.suffix not in kinds:
                    self.send_error(404)
                    return
                self.send(path.read_bytes(), kinds[path.suffix])
            elif url.path == "/events":
                self.stream()
            else:
                self.send_error(404)

        def stream(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seen = 0
            try:
                while True:
                    with hub.changed:
                        hub.changed.wait_for(lambda seen=seen: hub.version > seen, timeout=15)
                        fresh = [m for v, m in hub.latest.values() if v > seen]
                        seen = hub.version
                    chunk = "".join(f"data: {m}\n\n" for m in fresh) or ": ping\n\n"
                    self.wfile.write(chunk.encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

    return Handler


def main(port: int = 8050, host: str = "127.0.0.1", speed: float = 15.0) -> None:
    """Serve the dashboard on host:port. `speed` is decisions per second per cell; 0 is as
    fast as the CPU allows. Use host 0.0.0.0 to reach it from another machine."""
    context = mp.get_context("spawn")
    cells = default_cells()
    inbox = context.Queue(maxsize=256)
    shared_speed = context.Value("d", speed, lock=False)
    stop = context.Event()
    workers = [
        context.Process(target=play, args=(i, c, inbox, shared_speed, stop), daemon=True)
        for i, c in enumerate(cells)
    ]
    for worker in workers:
        worker.start()
    hub = Hub(inbox)
    server = ThreadingHTTPServer((host, port), handler(hub, cells, shared_speed))
    server.daemon_threads = True
    print(f"{len(cells)} cells; open http://localhost:{port}")  # noqa: T201
    try:
        server.serve_forever()
    finally:
        stop.set()
        for worker in workers:
            worker.join(timeout=5)
            if worker.is_alive():
                worker.terminate()


if __name__ == "__main__":
    tyro.cli(main)
