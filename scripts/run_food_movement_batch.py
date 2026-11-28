"""Unattended serial CPU batch runner for the verified Coralai NEAT food-movement experiment."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "MPLCONFIGDIR" not in os.environ:
    _mpl_cache = ROOT / ".cache/matplotlib"
    _mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_cache)

from scripts.food_movement_batch_common import (  # noqa: E402
    CORALAI_PKG,
    DEFAULT_PROTOCOL,
    NEAT_PKG,
    RUNNER,
    SERIAL_ENV,
    build_condition_configs,
    collect_provenance,
    load_protocol,
    make_run_config,
    preflight_configs,
    read_json,
    read_run_status,
    require,
    save_json,
    sha256,
    validate_seeds,
    verify_run_directory,
)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_env():
    cache_root = ROOT / ".cache"
    mpl_dir = cache_root / "matplotlib"
    ti_dir = cache_root / "taichi-food-batch"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    ti_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(SERIAL_ENV)
    env["MPLCONFIGDIR"] = str(mpl_dir)
    env["TI_OFFLINE_CACHE_FILE_PATH"] = str(ti_dir)
    existing_pp = env.get("PYTHONPATH", "")
    parts = [str(CORALAI_PKG), str(NEAT_PKG)]
    if existing_pp:
        parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def archive_failed_attempt(run_slot, attempt_tag):
    """Preserve any partial/failed run artifacts without overwriting."""
    failed_root = run_slot / "failed_attempts"
    failed_root.mkdir(parents=True, exist_ok=True)
    existing = sorted(p for p in failed_root.iterdir() if p.is_dir() and p.name.startswith("attempt_"))
    next_idx = max((int(p.name.split('_')[1]) for p in existing
                    if p.name.split('_')[1].isdigit()), default=0) + 1
    dest = failed_root / f"attempt_{next_idx:03d}_{attempt_tag}"
    dest.mkdir(parents=True, exist_ok=False)
    for name in ("run", "stdout.log", "run_status.json", "command.json", "input_config.json"):
        src = run_slot / name
        if src.exists():
            shutil.move(str(src), str(dest / name))
    return dest


def inspect_batch_progress(batch_dir, planned_runs, run_configs, *, capture_interval, checkpoint_interval):
    """Classify all planned runs and summarize progress without modifying files."""
    runs_root = batch_dir / "runs"
    records = []
    completed, failed, incomplete, remaining = [], [], [], []
    durations = []

    for entry in planned_runs:
        cond, seed = entry["condition"], int(entry["seed"])
        run_id = f"{cond}/seed_{seed}"
        slot = runs_root / cond / f"seed_{seed}"
        cfg = run_configs[run_id]
        status_path = slot / "run_status.json"
        prior_status = read_run_status(status_path)
        ver_status, ver_info = verify_run_directory(
            slot / "run", cfg,
            capture_interval=capture_interval,
            checkpoint_interval=checkpoint_interval,
        )

        if ver_status == "completed":
            status = "completed"
            completed.append(run_id)
            if ver_info.get("elapsed_seconds") is not None:
                durations.append(float(ver_info["elapsed_seconds"]))
        elif prior_status.get("status") == "failed":
            status = "failed"
            failed.append(run_id)
        elif (ver_status == "incomplete" or prior_status.get("status") == "running"
              or any((slot / name).exists() for name in
                     ('input_config.json', 'stdout.log', 'command.json', 'run_status.json'))):
            status = "incomplete"
            incomplete.append(run_id)
        else:
            status = "remaining"
            remaining.append(run_id)

        records.append({
            "run_id": run_id,
            "condition": cond,
            "seed": seed,
            "status": status,
            "verification": ver_info,
            "prior_error": prior_status.get("error"),
            "attempts": prior_status.get("attempts", 0),
        })

    mean_sec = sum(durations) / len(durations) if durations else None
    todo_count = len(incomplete) + len(remaining)
    eta_sec = mean_sec * todo_count if (mean_sec is not None and todo_count > 0) else (0.0 if todo_count == 0 else None)

    return {
        "updated_at_utc": utc_now(),
        "total_planned": len(planned_runs),
        "completed_count": len(completed),
        "failed_count": len(failed),
        "incomplete_count": len(incomplete),
        "remaining_count": len(remaining),
        "completed": completed,
        "failed": failed,
        "incomplete": incomplete,
        "remaining": remaining,
        "mean_completed_seconds": mean_sec,
        "estimated_remaining_seconds": eta_sec,
        "runs": records,
    }


def print_progress(summary):
    eta = summary["estimated_remaining_seconds"]
    eta_str = f"{eta / 60:.1f} min" if eta is not None else "unknown"
    print(
        f"[progress] completed={summary['completed_count']}/{summary['total_planned']} | "
        f"failed={summary['failed_count']} | incomplete={summary['incomplete_count']} | "
        f"remaining={summary['remaining_count']} | ETA={eta_str}",
        flush=True,
    )


def execute_single_run(slot, run_id, cfg, env, *, capture_interval, checkpoint_interval, timeout_seconds, provenance_meta):
    slot.mkdir(parents=True, exist_ok=True)
    run_dir = slot / "run"
    require(not any((slot / name).exists() for name in
                    ('run', 'input_config.json', 'stdout.log', 'command.json', 'run_status.json')),
            f"Refusing to overwrite existing run attempt: {slot}; archive it first")
    input_cfg_path = slot / "input_config.json"
    save_json(input_cfg_path, cfg)

    cmd = [sys.executable, "-B", str(RUNNER), "--config", str(input_cfg_path), "--output-dir", str(run_dir)]
    save_json(slot / "command.json", {"argv": cmd, "cwd": str(ROOT), "env_overrides": {k: env[k] for k in SERIAL_ENV}})

    status_path = slot / "run_status.json"
    prior_attempts = 0
    if (slot / "failed_attempts").is_dir():
        prior_attempts = len([p for p in (slot / "failed_attempts").iterdir() if p.is_dir()])
    attempt_num = prior_attempts + 1

    started_utc = utc_now()
    t0 = time.perf_counter()
    save_json(status_path, {
        "run_id": run_id,
        "condition": run_id.split("/")[0],
        "seed": cfg["seed"],
        "attempt": attempt_num,
        "attempts": attempt_num,
        "status": "running",
        "started_at_utc": started_utc,
        "source_revision": provenance_meta["git_commit"],
        "git_dirty": provenance_meta["git_dirty"],
        "config_sha256": sha256(input_cfg_path),
        "note": "Fresh simulation start from step 0 (trail checkpoint restore is unsupported because checkpoints omit reserves).",
    })

    log_path = slot / "stdout.log"
    returncode = None
    error_msg = None
    try:
        with log_path.open("w") as log_stream:
            log_stream.write(f"# Run {run_id} | attempt {attempt_num} | started {started_utc}\n")
            log_stream.write(f"# Command: {shlex.join(cmd)}\n\n")
            log_stream.flush()
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                env=env,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                timeout=timeout_seconds,
                check=False,
            )
            returncode = proc.returncode
            if returncode != 0:
                error_msg = f"Runner exited with code {returncode}"
    except subprocess.TimeoutExpired:
        error_msg = f"Runner timed out after {timeout_seconds}s"
    except Exception as exc:
        error_msg = f"Runner launch error: {type(exc).__name__}: {exc}"

    wall_seconds = time.perf_counter() - t0
    finished_utc = utc_now()

    ver_status, ver_info = verify_run_directory(
        run_dir, cfg,
        capture_interval=capture_interval,
        checkpoint_interval=checkpoint_interval,
    )
    if error_msg is None and ver_status != "completed":
        error_msg = f"Post-run verification failed ({ver_status}): {ver_info.get('reason')}"

    final_status = "completed" if (error_msg is None and ver_status == "completed") else "failed"
    record = {
        "run_id": run_id,
        "condition": run_id.split("/")[0],
        "seed": cfg["seed"],
        "attempt": attempt_num,
        "attempts": attempt_num,
        "status": final_status,
        "returncode": returncode,
        "error": error_msg,
        "started_at_utc": started_utc,
        "finished_at_utc": finished_utc,
        "wall_seconds": wall_seconds,
        "verification": ver_info,
        "source_revision": provenance_meta["git_commit"],
        "git_dirty": provenance_meta["git_dirty"],
        "relevant_dirty_files": provenance_meta["relevant_dirty_files"],
        "config_sha256": sha256(input_cfg_path),
    }
    save_json(status_path, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh batch output directory (or existing with --resume / --analyze-only)")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL, help="Batch protocol JSON path")
    parser.add_argument("--conditions", nargs="+", help="Subset of condition names (default: all 4)")
    parser.add_argument("--seeds", nargs="+", type=int, help="Override seed list (default: 1101 1102 1103 1104 1105)")
    parser.add_argument("--steps", type=int, help="Override simulation steps (default: 1000)")
    parser.add_argument("--shape", type=int, help="Override grid shape (default: 400)")
    parser.add_argument("--capture-interval", type=int, help="Override snapshot/screenshot interval (default: 50)")
    parser.add_argument("--checkpoint-interval", type=int, help="Override checkpoint interval (default: 50)")
    parser.add_argument("--resume", action="store_true", help="Resume an existing batch: skip verified completed runs and archive partial attempts")
    parser.add_argument("--retry-failed", action="store_true", help="With --resume, also archive and rerun previously failed runs")
    parser.add_argument("--analyze-only", action="store_true", help="Skip simulations and regenerate validation/report from existing outputs")
    parser.add_argument("--skip-report", action="store_true", help="Run simulations without generating the automatic report")
    parser.add_argument("--report-output-dir", type=Path, help="Fresh report destination outside the simulation batch")
    parser.add_argument("--run-timeout", type=int, default=1800, help="Per-run timeout in seconds (default: 1800)")
    parser.add_argument("--score-vision", action="store_true", help="Optionally run separate CLIP/SigLIP scoring after simulation/report")
    parser.add_argument("--vision-python", type=Path, help="Optional Python interpreter with JAX/Transformers for --score-vision")
    parser.add_argument("--vision-model", choices=("clip", "siglip"), default="clip")
    parser.add_argument("--vision-prompt", default="branching colonies")
    parser.add_argument("--vision-view", choices=("rgb", "occupancy"), default="rgb")
    args = parser.parse_args(argv)

    if args.retry_failed and not args.resume:
        parser.error("--retry-failed requires --resume")
    if args.resume and args.analyze_only:
        parser.error("Choose --resume or --analyze-only")
    if args.analyze_only and not (args.skip_report or args.report_output_dir):
        parser.error("--analyze-only requires --report-output-dir (fresh) or --skip-report")

    batch_dir = args.output_dir.resolve()
    manifest_path = batch_dir / "batch_manifest.json"
    existing_manifest = None
    if args.resume or args.analyze_only:
        require(manifest_path.is_file(), f"Existing batch_manifest.json required: {batch_dir}")
        existing_manifest = read_json(manifest_path)
        # A bare --resume must reuse the saved cohort rather than the protocol defaults.
        if args.conditions is None:
            args.conditions = existing_manifest['conditions']
        if args.seeds is None:
            args.seeds = existing_manifest['seeds']
        for arg in ('steps', 'shape', 'capture_interval', 'checkpoint_interval'):
            if getattr(args, arg) is None:
                setattr(args, arg, existing_manifest['resolved_parameters'][arg])
    protocol = load_protocol(args.protocol.resolve())
    seeds = validate_seeds(args.seeds if args.seeds is not None else protocol["seeds"])
    cond_configs, resolved = build_condition_configs(
        protocol,
        conditions=args.conditions,
        steps=args.steps,
        shape=args.shape,
        capture_interval=args.capture_interval,
        checkpoint_interval=args.checkpoint_interval,
    )
    preflight = preflight_configs(cond_configs, resolved["steps"], resolved["shape"])

    planned_runs = []
    run_configs = {}
    for cond_name, base_cfg in cond_configs.items():
        for seed in seeds:
            run_id = f"{cond_name}/seed_{seed}"
            planned_runs.append({"run_id": run_id, "condition": cond_name, "seed": seed})
            run_configs[run_id] = make_run_config(base_cfg, seed)

    if existing_manifest is not None:
        require(existing_manifest["resolved_parameters"] == resolved,
                "Cannot resume batch with different steps/shape/capture_interval/checkpoint_interval")
        require(existing_manifest["planned_runs"] == planned_runs,
                "Cannot resume batch with different conditions or seeds")
        require(existing_manifest["condition_configs"] == cond_configs,
                "Cannot resume batch with modified condition configurations")
    else:
        if batch_dir.exists():
            parser.error(f"Refusing to overwrite existing output directory: {batch_dir} (use --resume or a fresh --output-dir)")
        batch_dir.mkdir(parents=True, exist_ok=False)
        (batch_dir / "runs").mkdir()

    env = run_env()
    provenance_meta = existing_manifest['provenance'] if args.analyze_only else collect_provenance(
        batch_dir, write_patch=not args.resume,
        extra_files=(
            "scripts/food_movement_batch_common.py",
            "scripts/run_food_movement_batch.py",
            "scripts/analyze_food_movement_batch.py",
            "scripts/score_food_movement_batch_vision.py",
        ),
    )

    if args.resume:
        require(provenance_meta['simulator_provenance'] == existing_manifest['provenance']['simulator_provenance'],
                "Cannot resume with changed simulator sources, Python, or simulator packages; use a fresh batch")
        # Keep the original command, provenance, patch and dependency record intact.
        existing_manifest.setdefault('resumptions', []).append({
            'at_utc': utc_now(), 'command': shlex.join([sys.executable, *sys.argv]),
            'provenance': provenance_meta})
        save_json(manifest_path, existing_manifest)
    elif not args.analyze_only:
        manifest_payload = {
            "schema_version": 1,
            "experiment": protocol["experiment"],
            "entropy": protocol.get('entropy', {}),
            "created_at_utc": utc_now(),
            "command": shlex.join([sys.executable, *sys.argv]),
            "resumption_semantics": {
                "batch_resumption": "Skips verified completed runs; archives interrupted/failed run dirs before restarting incomplete runs cleanly from step 0.",
                "in_simulation_checkpoint_restore": "Unsupported for trail environment (headless_coral.py rejects --resume-from on trail because checkpoints omit food reserves).",
            },
            "resolved_parameters": resolved,
            "seeds": seeds,
            "conditions": list(cond_configs),
            "planned_runs": planned_runs,
            "condition_configs": cond_configs,
            "effective_configs": {name: make_run_config(cfg, seeds[0]) for name, cfg in cond_configs.items()},
            "preflight": preflight,
            "provenance": provenance_meta,
            "serial_environment": {k: env[k] for k in (*SERIAL_ENV, "MPLCONFIGDIR", "TI_OFFLINE_CACHE_FILE_PATH")},
        }
        save_json(manifest_path, manifest_payload)
        (batch_dir / "requirements-used.txt").write_text(
            subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
        )

    progress = inspect_batch_progress(
        batch_dir, planned_runs, run_configs,
        capture_interval=resolved["capture_interval"],
        checkpoint_interval=resolved["checkpoint_interval"],
    )
    if not args.analyze_only:
        save_json(batch_dir / "batch_status.json", progress)
    print_progress(progress)

    if not args.analyze_only:
        for entry in planned_runs:
            run_id = entry["run_id"]
            cond, seed = entry["condition"], int(entry["seed"])
            slot = batch_dir / "runs" / cond / f"seed_{seed}"
            cfg = run_configs[run_id]

            current = next(r for r in progress["runs"] if r["run_id"] == run_id)
            if current["status"] == "completed":
                print(f"[skip] {run_id}: verified completed", flush=True)
                continue
            if current["status"] == "failed" and not args.retry_failed:
                print(f"[preserve-failed] {run_id}: {current['prior_error']} (pass --retry-failed to rerun)", flush=True)
                continue

            if current["status"] in ("incomplete", "failed"):
                tag = "failed_retry" if current["status"] == "failed" else "incomplete_interrupted"
                archived = archive_failed_attempt(slot, tag)
                print(f"[archive] {run_id}: moved prior {current['status']} attempt to {archived.relative_to(batch_dir)}", flush=True)

            print(f"[run] {run_id}: shape={resolved['shape']}x{resolved['shape']} steps={resolved['steps']} seed={seed}", flush=True)
            rec = execute_single_run(
                slot, run_id, cfg, env,
                capture_interval=resolved["capture_interval"],
                checkpoint_interval=resolved["checkpoint_interval"],
                timeout_seconds=args.run_timeout,
                provenance_meta=provenance_meta,
            )
            print(
                f"[{rec['status']}] {run_id} in {rec['wall_seconds']:.1f}s"
                + (f" ({rec['error']})" if rec["error"] else ""),
                flush=True,
            )

            progress = inspect_batch_progress(
                batch_dir, planned_runs, run_configs,
                capture_interval=resolved["capture_interval"],
                checkpoint_interval=resolved["checkpoint_interval"],
            )
            save_json(batch_dir / "batch_status.json", progress)
            print_progress(progress)

    if args.score_vision:
        from scripts.score_food_movement_batch_vision import run_optional_vision_scoring
        run_optional_vision_scoring(
            batch_dir,
            python_bin=args.vision_python,
            model=args.vision_model,
            prompt=args.vision_prompt,
            view=args.vision_view,
        )
    if not args.skip_report:
        from scripts.analyze_food_movement_batch import analyze_batch
        analyze_batch(batch_dir, output_dir=args.report_output_dir)

    final_status = progress
    print_progress(final_status)
    return 0 if (final_status["failed_count"] == 0 and final_status["incomplete_count"] == 0 and final_status["remaining_count"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
