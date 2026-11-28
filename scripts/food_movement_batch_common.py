"""Shared configuration, preflight, verification, and provenance helpers for the food-movement batch."""

import copy
import csv
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CORALAI_PKG = ROOT / "external/coralai"
NEAT_PKG = CORALAI_PKG / "coralai/dependencies/PyTorch-NEAT"
CORAL_DEV_DIR = CORALAI_PKG / "experiments/coral_dev"
RUNNER = CORAL_DEV_DIR / "headless_coral.py"
DEFAULT_PROTOCOL = ROOT / "configs/food_movement_batch/batch_protocol.json"

for path in (str(ROOT), str(CORALAI_PKG), str(NEAT_PKG), str(CORAL_DEV_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from coralai.provenance import effective_configuration, simulator_fingerprint  # noqa: E402
from environments import make_env  # noqa: E402


SERIAL_ENV = {
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "TI_CPU_MAX_NUM_THREADS": "1",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def read_run_status(path):
    """Keep one unreadable status file from aborting batch progress or analysis."""
    path = Path(path)
    try:
        status = read_json(path) if path.is_file() else {}
        require(isinstance(status, dict), "Status must be a JSON object")
        return status
    except (ValueError, OSError) as exc:
        return {'status': 'running', 'error': f'Unreadable run_status.json: {exc}'}


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fieldnames=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        require(fieldnames is not None, f"Cannot write empty CSV without fieldnames: {path}")
        cols = list(fieldnames)
    else:
        cols = list(fieldnames) if fieldnames is not None else list(rows[0])
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_captures(steps, capture_interval):
    updates = list(range(0, steps + 1, capture_interval))
    if updates[-1] != steps:
        updates.append(steps)
    return updates


def expected_checkpoints(steps, checkpoint_interval):
    updates = [0]
    if checkpoint_interval > 0:
        updates.extend(range(checkpoint_interval, steps + 1, checkpoint_interval))
    if updates[-1] != steps:
        updates.append(steps)
    return sorted(set(updates))


def shift_for_update(env_options, update):
    interval = int(env_options.get("shift_interval", 0))
    cells = int(env_options.get("shift_cells", 0))
    rev = int(env_options.get("reverse_after_update", 0))
    if not interval or update <= 0 or update % interval != 0:
        return 0
    return -cells if (rev and update > rev) else cells


def expected_displacement(env_options, update):
    interval = int(env_options.get("shift_interval", 0))
    if not interval or update <= 0:
        return 0
    return sum(shift_for_update(env_options, u) for u in range(interval, update + 1, interval))


def load_protocol(protocol_path=DEFAULT_PROTOCOL):
    return read_json(protocol_path)


def validate_seeds(seeds):
    require(bool(seeds) and len(set(seeds)) == len(seeds), "Seeds must be nonempty and unique")
    require(all(type(s) is int and 0 <= s < 2**32 for s in seeds), "Seeds must be uint32 integers")
    return list(seeds)


def build_condition_configs(
    protocol,
    *,
    conditions=None,
    steps=None,
    shape=None,
    capture_interval=None,
    checkpoint_interval=None,
):
    """Load condition configs and enforce matched non-treatment settings."""
    steps = int(protocol["steps"] if steps is None else steps)
    shape = int(protocol["shape"] if shape is None else shape)
    capture_interval = int(protocol["capture_interval"] if capture_interval is None else capture_interval)
    checkpoint_interval = int(protocol["checkpoint_interval"] if checkpoint_interval is None else checkpoint_interval)
    require(steps >= 1 and shape >= 16 and capture_interval >= 1 and checkpoint_interval >= 0,
            "Invalid steps, shape, capture_interval, or checkpoint_interval")
    max_screenshots = len(expected_captures(steps, capture_interval))

    names = [entry['name'] for entry in protocol['conditions']]
    require(len(set(names)) == len(names), "Duplicate condition names in protocol")
    selected_names = set(conditions) if conditions is not None else None
    if selected_names is not None:
        require(len(selected_names) == len(conditions), "Duplicate condition selections")
        require(selected_names <= set(names), f"Unknown conditions: {sorted(selected_names - set(names))}")
    loaded = {}
    for entry in protocol["conditions"]:
        name = entry["name"]
        if selected_names is not None and name not in selected_names:
            continue
        cfg = read_json(ROOT / entry["config"])
        cfg["steps"] = steps
        cfg["shape"] = shape
        cfg["screenshot_interval"] = capture_interval
        cfg["max_screenshots"] = max_screenshots
        cfg["checkpoint_interval"] = checkpoint_interval
        cfg["save_initial_checkpoint"] = True
        cfg["save_frame_states"] = True
        cfg["frame_state_format"] = "npz"
        cfg["log_resource_metrics"] = True
        cfg["log_cell_events"] = True
        loaded[name] = cfg
    require(loaded, "No matching conditions selected")

    # Verify all non-treatment settings match the first loaded config (or fixed if present).
    ref_name = "fixed" if "fixed" in loaded else next(iter(loaded))
    ref = copy.deepcopy(loaded[ref_name])
    for name, cfg in loaded.items():
        comparable = copy.deepcopy(cfg)
        comparable["seed"] = ref["seed"]
        comparable["env_options"] = copy.deepcopy(ref["env_options"])
        require(comparable == ref, f"Condition {name!r} changed a setting outside env_options")
        for key in ("spawn", "trail_width", "max_capacity", "inject_rate", "shift_cells"):
            require(cfg["env_options"][key] == ref["env_options"][key],
                    f"Condition {name!r} changed non-treatment env option {key!r}")
    return loaded, {
        "steps": steps,
        "shape": shape,
        "capture_interval": capture_interval,
        "checkpoint_interval": checkpoint_interval,
        "max_screenshots": max_screenshots,
    }


def preflight_configs(configs, steps, shape):
    """Validate reserve bounds and non-wrapping schedules across all selected conditions."""
    ref_cfg = next(iter(configs.values()))
    env = make_env(ref_cfg["env"], ref_cfg["env_param"], ref_cfg["env_options"])
    trail, progress = env._build_trail(shape, shape, torch.device("cpu"))
    reserve = trail * env.max_capacity * (1.0 + env.goal_boost * progress)
    ys = torch.where(reserve > 0)[1]
    require(ys.numel() > 0, "Empty trail reserve mask")
    y_min, y_max = int(ys.min()), int(ys.max())

    schedules = {}
    for name, cfg in configs.items():
        opts = cfg["env_options"]
        offsets = [expected_displacement(opts, u) for u in range(steps + 1)]
        min_offset, max_offset = min(offsets), max(offsets)
        require(y_min + min_offset >= 0 and y_max + max_offset < shape,
                f"Condition {name!r} crosses grid boundary: y in [{y_min + min_offset}, {y_max + max_offset}] for shape={shape}")
        for offset in sorted(set(offsets)):
            shifted = torch.roll(reserve, offset, dims=1)
            require(float(shifted.double().sum()) == float(reserve.double().sum()),
                    f"Reserve translation changed total for {name!r} at offset={offset}")
        interval = int(opts.get("shift_interval", 0))
        schedules[name] = {
            "shift_interval": interval,
            "shift_cells": int(opts.get("shift_cells", 0)),
            "reverse_after_update": int(opts.get("reverse_after_update", 0)),
            "shift_updates": [u for u in range(1, steps + 1) if interval and u % interval == 0],
            "final_displacement_y_cells": offsets[-1],
            "min_displacement_y_cells": min_offset,
            "max_displacement_y_cells": max_offset,
            "y_bounds_inclusive_range": [y_min + min_offset, y_max + max_offset],
        }

    return {
        "grid": [shape, shape],
        "steps": steps,
        "initial_y_bounds_inclusive": [y_min, y_max],
        "initial_source_cells": int((reserve > 0).sum()),
        "initial_reserve_energy_units": float(reserve.double().sum()),
        "resource_wraps": 0,
        "schedules": schedules,
    }


def make_run_config(base_cfg, seed):
    cfg = copy.deepcopy(base_cfg)
    cfg["seed"] = int(seed)
    return cfg


def verify_run_directory(run_dir, expected_cfg, *, capture_interval, checkpoint_interval):
    """Strictly verify whether a headless run completed and saved aligned artifacts.

    Returns (status, details):
      - status == 'completed': all metadata, logs, captures, and checkpoints are present and consistent
      - status == 'missing': run_dir does not exist
      - status == 'incomplete': run_dir exists with partial or mismatched files
    """
    run_dir = Path(run_dir)
    if not run_dir.exists():
        return "missing", {"reason": "run directory absent"}

    steps = int(expected_cfg["steps"])
    shape = int(expected_cfg["shape"])
    expected_eff = effective_configuration(expected_cfg)

    meta_path = run_dir / "meta.json"
    cfg_path = run_dir / "config.json"
    if not meta_path.is_file() or not cfg_path.is_file():
        return "incomplete", {"reason": "missing meta.json or config.json"}

    try:
        meta = read_json(meta_path)
        actual_cfg = read_json(cfg_path)
        require(isinstance(meta, dict) and isinstance(actual_cfg, dict), "Metadata/config must be JSON objects")
        actual_eff = effective_configuration(actual_cfg)
    except Exception as exc:
        return "incomplete", {"reason": f"corrupt metadata JSON: {exc}"}

    if actual_eff != expected_eff:
        return "incomplete", {"reason": "effective config mismatch"}
    if meta.get("completed_steps") != steps or meta.get("start_step") != 0:
        return "incomplete", {"reason": f"completed_steps={meta.get('completed_steps')} expected {steps}"}
    if meta.get("shape") != [shape, shape] or meta.get("seed") != expected_cfg["seed"]:
        return "incomplete", {"reason": "shape or seed mismatch in meta.json"}
    if meta.get("resumed_from") is not None:
        return "incomplete", {"reason": "unexpected resumed_from value"}

    if not (run_dir / "initial_state.pt").is_file():
        return "incomplete", {"reason": "missing initial_state.pt"}

    for update in expected_checkpoints(steps, checkpoint_interval):
        ckpt = run_dir / f"checkpoint_{update:07d}"
        for fname in ("substrate.pt", "population.pkl", "meta.json"):
            if not (ckpt / fname).is_file():
                return "incomplete", {"reason": f"missing checkpoint artifact {ckpt.name}/{fname}"}

    for update in expected_captures(steps, capture_interval):
        for rel in (
            f"screenshots/step_{update:07d}.png",
            f"frame_states/update_{update:07d}.npz",
            f"frame_states/resource_{update:07d}.npz",
        ):
            if not (run_dir / rel).is_file():
                return "incomplete", {"reason": f"missing capture artifact {rel}"}

    try:
        with (run_dir / "resource_metrics.csv").open(newline="") as f:
            res_updates = [int(r["completed_update"]) for r in csv.DictReader(f)]
        if res_updates != list(range(steps + 1)):
            return "incomplete", {"reason": f"resource_metrics.csv has {len(res_updates)} rows, expected {steps + 1}"}

        with (run_dir / "cell_events.csv").open(newline="") as f:
            evt_updates = [int(r["completed_update"]) for r in csv.DictReader(f)]
        if evt_updates != list(range(1, steps + 1)):
            return "incomplete", {"reason": f"cell_events.csv has {len(evt_updates)} rows, expected {steps}"}

        log_interval = int(expected_cfg.get("log_interval", 10))
        with (run_dir / "step_log.csv").open(newline="") as f:
            log_steps = [int(r["step"]) for r in csv.DictReader(f)]
        if log_steps != list(range(0, steps, log_interval)):
            return "incomplete", {"reason": "step_log.csv step sequence mismatch"}
    except Exception as exc:
        return "incomplete", {"reason": f"failed reading CSV logs: {exc}"}

    return "completed", {
        "completed_steps": steps,
        "elapsed_seconds": meta.get("elapsed_seconds"),
        "captures": len(expected_captures(steps, capture_interval)),
        "checkpoints": len(expected_checkpoints(steps, checkpoint_interval)),
    }


def collect_provenance(batch_dir, extra_files=(), *, write_patch=True):
    """Collect git revision, dirty status, relevant uncommitted diff, and package versions."""
    def git_out(args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).rstrip('\n')
        except Exception:
            return "unknown"

    git_commit = git_out(["rev-parse", "HEAD"])
    git_branch = git_out(["branch", "--show-current"])
    porcelain_raw = git_out(["status", "--porcelain"])
    dirty_lines = [line for line in porcelain_raw.splitlines() if line.strip()] if porcelain_raw != "unknown" else []

    relevant_prefixes = ("external/coralai/", "configs/", "scripts/", "tests/")
    relevant_dirty = [
        line for line in dirty_lines
        if any(line[3:].startswith(prefix) for prefix in relevant_prefixes)
    ]

    patch_path = Path(batch_dir) / "relevant_working_tree.patch"
    patch_bytes = b""
    try:
        patch_bytes = subprocess.check_output(
            ["git", "diff", "--binary", "HEAD", "--", "external/coralai", "configs", "scripts", "tests"],
            cwd=ROOT,
        )
    except Exception:
        patch_bytes = b""
    patch_sha = None
    if patch_bytes and write_patch:
        patch_path.write_bytes(patch_bytes)
        patch_sha = hashlib.sha256(patch_bytes).hexdigest()

    files = set((CORALAI_PKG / "coralai").rglob("*.py"))
    files.update(CORAL_DEV_DIR.glob("*.py"))
    files.add(CORAL_DEV_DIR / "neat.config")
    files.update((ROOT / "configs/food_movement_batch").glob("*.json"))
    for p in extra_files:
        path = ROOT / p if not Path(p).is_absolute() else Path(p)
        if path.is_file():
            files.add(path)

    pkg_versions = {}
    for pkg in ("torch", "taichi", "numpy", "Pillow", "neat-python", "matplotlib"):
        try:
            pkg_versions[pkg] = version(pkg)
        except Exception:
            pkg_versions[pkg] = "unavailable"

    return {
        "git_commit": git_commit,
        "git_branch": git_branch,
        "git_dirty": bool(dirty_lines),
        "dirty_files": dirty_lines,
        "relevant_dirty_files": relevant_dirty,
        "relevant_working_tree_patch": patch_path.name if patch_sha else None,
        "relevant_working_tree_patch_sha256": patch_sha,
        "simulator_provenance": simulator_fingerprint(),
        "source_sha256": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in sorted(files) if p.exists()
        },
        "package_versions": pkg_versions,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
    }
