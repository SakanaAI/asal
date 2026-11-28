"""Score saved Coralai frames with pinned CLIP and SigLIP on separate scales for the follow-up study.

Preserves source simulation batches read-only by writing all outputs to a dedicated --output-dir.
Requires explicit model/prompt match against protocol.json so no result-dependent tuning occurs.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shlex
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
SIGLIP_MODEL = "google/siglip-base-patch16-224"
SIGLIP_REVISION = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
DEFAULT_CLIP_CACHE = ROOT.parent / "coralai-atlas-validation/.cache/atlas-hf"
DEFAULT_SIGLIP_CACHE = ROOT / ".cache/hf-siglip"
DEFAULT_PROTOCOL = ROOT / "results/week14/food_movement_followup/protocol.json"


def read_json(path):
    return json.loads(Path(path).read_text())


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fieldnames):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(fieldnames), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate_protocol(protocol):
    """This entry point reproduces one frozen study, not arbitrary model searches."""
    vision = protocol['vision']
    require(vision['prompt'] == 'branching colonies' and vision['view'] == 'rgb',
            "Pinned study requires 'branching colonies' and rotation RGB")
    for name, identity, revision in (('clip', CLIP_MODEL, CLIP_REVISION),
                                     ('siglip', SIGLIP_MODEL, SIGLIP_REVISION)):
        require(vision['models'][name]['identity'] == identity and vision['models'][name]['revision'] == revision,
                f"Protocol {name} identity/revision differs from pinned scorer")


def spearman_rho(xs, ys):
    """Pure-Python Spearman rank correlation (handles ties with average ranks; returns None if constant)."""
    import numpy as np

    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None

    def rank_avg(arr):
        order = np.argsort(arr, kind="mergesort")
        ranks = np.empty_like(arr, dtype=np.float64)
        i = 0
        n = len(arr)
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            avg = 0.5 * (i + j) + 1.0
            ranks[order[i:j + 1]] = avg
            i = j + 1
        return ranks

    rx = rank_avg(x)
    ry = rank_avg(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(math.sqrt(float((rx * rx).sum()) * float((ry * ry).sum())))
    return float((rx * ry).sum() / denom) if denom > 0 else None


def pearson_r(xs, ys):
    import numpy as np

    if len(xs) < 2 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None
    xc = x - x.mean()
    yc = y - y.mean()
    denom = float(math.sqrt(float((xc * xc).sum()) * float((yc * yc).sum())))
    return float((xc * yc).sum() / denom) if denom > 0 else None


def prepare_rendered_frames(batch_dir, protocol, render_dir, *, conditions=None, seeds=None):
    """Render 224x224 LANCZOS RGB frames without mask overlays into a caller-managed temporary directory."""
    from scripts.compare_trail_reference import load_state
    from scripts.coralai_rendering import render_rotation_rgb, scoring_image, renderer_metadata, ROTATION_RGB
    from scripts.food_movement_batch_common import make_run_config, verify_run_directory
    from scripts.analyze_food_movement_batch import compute_entropy_from_state

    batch_dir = Path(batch_dir).resolve()
    validate_protocol(protocol)
    manifest = read_json(batch_dir / "batch_manifest.json")
    resolved = manifest["resolved_parameters"]
    require(resolved == protocol["resolved_parameters"],
            f"Batch resolved_parameters {resolved} differ from frozen protocol {protocol['resolved_parameters']}")

    scored_updates = list(protocol["vision"]["completed_updates"])
    require(scored_updates == list(range(50, 1001, 50)), "Protocol updates must be 50..1000 step 50")

    allowed_conds = set(conditions) if conditions else None
    allowed_seeds = {int(s) for s in seeds} if seeds else None
    if conditions is not None:
        require(len(allowed_conds) == len(conditions) and allowed_conds <= set(manifest['conditions']),
                "Conditions must be unique names present in the batch")
    if seeds is not None:
        require(len(allowed_seeds) == len(seeds) and allowed_seeds <= set(manifest['seeds']),
                "Seeds must be unique values present in the batch")

    # Read precomputed snapshot measurements from batch report if present for exact metric alignment
    snap_lookup = {}
    snap_csv = batch_dir / "report/snapshot_measurements.csv"
    if snap_csv.is_file():
        with snap_csv.open(newline="") as stream:
            for row in csv.DictReader(stream):
                snap_lookup[(row["run_id"], int(float(row["completed_update"])))] = {
                    "occupied_cells": int(float(row["occupied_cells"])),
                    "occupied_inside_source": int(float(row["occupied_inside_source"])),
                    "occupied_fraction_of_source": float(row["occupied_fraction_of_source"]),
                    "genome_shannon_bits": float(row["genome_shannon_bits"]),
                }

    items = []
    run_order = []
    render_dir.mkdir(parents=True, exist_ok=True)
    for entry in manifest["planned_runs"]:
        cond = entry["condition"]
        seed = int(entry["seed"])
        if allowed_conds is not None and cond not in allowed_conds:
            continue
        if allowed_seeds is not None and seed not in allowed_seeds:
            continue
        run_id = entry["run_id"]
        run_dir = batch_dir / "runs" / cond / f"seed_{seed}" / "run"
        cfg = make_run_config(manifest["condition_configs"][cond], seed)
        ver_status, _ = verify_run_directory(
            run_dir,
            cfg,
            capture_interval=int(resolved["capture_interval"]),
            checkpoint_interval=int(resolved["checkpoint_interval"]),
        )
        require(ver_status == "completed", f"Run {run_id} in {batch_dir} is not completed ({ver_status})")
        run_order.append({"run_id": run_id, "condition": cond, "seed": seed})

        for u in scored_updates:
            npz_path = run_dir / f"frame_states/update_{u:07d}.npz"
            res_path = run_dir / f"frame_states/resource_{u:07d}.npz"
            state = load_state(run_dir, u)
            if (run_id, u) in snap_lookup:
                eco = snap_lookup[(run_id, u)]
            else:
                import numpy as np
                with np.load(res_path) as rnpz:
                    src = rnpz["capacity"] > 0
                occ = (state[0, 13] >= 0).numpy()
                ent = compute_entropy_from_state(state)
                src_n = int(src.sum())
                in_src = int((occ & src).sum())
                eco = {
                    "occupied_cells": int(occ.sum()),
                    "occupied_inside_source": in_src,
                    "occupied_fraction_of_source": (in_src / src_n) if src_n else float("nan"),
                    "genome_shannon_bits": ent["genome_shannon_bits"],
                }

            # Historical scoring uses rotation, independently of genome display IDs.
            resized = scoring_image(render_rotation_rgb(state))
            out_png = render_dir / f"{cond}__{seed}__{u:07d}.png"
            resized.save(out_png)
            items.append({
                "run_id": run_id,
                "condition": cond,
                "seed": seed,
                "completed_update": u,
                "source_state_relpath": str(npz_path.relative_to(batch_dir)),
                "source_state_sha256": sha256(npz_path),
                "image_path": str(out_png),
                "rendered_png_sha256": sha256(out_png),
                **eco,
            })

    return {
        "batch_dir": str(batch_dir),
        "prompt": protocol["vision"]["prompt"],
        "view": protocol["vision"]["view"],
        "renderer": renderer_metadata(ROTATION_RGB, (resolved['shape'], resolved['shape'])),
        "rendering_source_sha256": sha256(ROOT / 'scripts/coralai_rendering.py'),
        "completed_updates": scored_updates,
        "runs": run_order,
        "items": items,
    }


def require_fresh_scores(out_dir, model):
    for name in (f'{model}_per_frame.csv', f'{model}_per_run.csv', f'{model}_metadata.json'):
        require(not (out_dir / name).exists(), f"Refusing to overwrite {out_dir / name}")


def _worker_clip(render_manifest, out_dir, clip_snapshot):
    require_fresh_scores(out_dir, 'clip')
    import jax
    import numpy as np
    from scripts.clip_scoring import ClipScorer, load_clip_image

    prompt = render_manifest["prompt"]
    clip_snapshot = Path(clip_snapshot).resolve()
    expected_sha = "2a2994d89bebd77abba5a554789dd9152a7e25467b79d88f6bd237d2dec5051c"
    weights_path = clip_snapshot / "flax_model.msgpack"
    require(weights_path.is_file(), f"Missing CLIP flax_model.msgpack in {clip_snapshot}")
    actual_sha = sha256(weights_path)
    require(actual_sha == expected_sha, f"CLIP weights SHA-256 mismatch: {actual_sha} != {expected_sha}")

    scorer = ClipScorer(device="cpu", model_path=str(clip_snapshot))
    text_emb = scorer.text_embeddings([prompt])

    items = render_manifest["items"]
    by_run = {}
    for item in items:
        by_run.setdefault(item["run_id"], []).append(item)

    frame_rows = []
    run_rows = []
    timings = []
    first_repeat_diff = None

    for run_meta in render_manifest["runs"]:
        rid = run_meta["run_id"]
        ritems = by_run[rid]
        images = [load_clip_image(it["image_path"], resize=False) for it in ritems]
        t0 = time.perf_counter()
        losses_arr = np.asarray(jax.device_get(scorer.losses(images, text_emb)), dtype=np.float32)[:, 0]
        elapsed = time.perf_counter() - t0
        if first_repeat_diff is None:
            rep = np.asarray(jax.device_get(scorer.losses(images, text_emb)), dtype=np.float32)[:, 0]
            first_repeat_diff = float(np.max(np.abs(losses_arr - rep)))

        require(bool(np.isfinite(losses_arr).all()), f"Non-finite CLIP losses for {rid}")
        align_arr = -losses_arr
        for it, loss_v, align_v in zip(ritems, losses_arr.tolist(), align_arr.tolist()):
            frame_rows.append({
                "run_id": rid,
                "condition": it["condition"],
                "seed": it["seed"],
                "completed_update": it["completed_update"],
                "clip_loss": float(loss_v),
                "clip_alignment": float(align_v),
                "occupied_cells": it["occupied_cells"],
                "occupied_inside_source": it["occupied_inside_source"],
                "occupied_fraction_of_source": it["occupied_fraction_of_source"],
                "genome_shannon_bits": it["genome_shannon_bits"],
                "source_state_sha256": it["source_state_sha256"],
                "rendered_png_sha256": it["rendered_png_sha256"],
            })

        # Week 9 exact float32 mean convention
        mean_align = float(-np.mean(losses_arr))
        end_align = float(align_arr[-1])
        occ_seq = [it["occupied_cells"] for it in ritems]
        in_seq = [it["occupied_inside_source"] for it in ritems]
        ent_seq = [it["genome_shannon_bits"] for it in ritems]
        run_rows.append({
            "run_id": rid,
            "condition": run_meta["condition"],
            "seed": run_meta["seed"],
            "n_frames": len(ritems),
            "clip_mean20": mean_align,
            "clip_endpoint_1000": end_align,
            "clip_min20": float(np.min(align_arr)),
            "clip_max20": float(np.max(align_arr)),
            "within_run_r_clip_vs_occupied": pearson_r(align_arr, occ_seq),
            "within_run_rho_clip_vs_occupied": spearman_rho(align_arr, occ_seq),
            "within_run_r_clip_vs_inside_source": pearson_r(align_arr, in_seq),
            "within_run_rho_clip_vs_inside_source": spearman_rho(align_arr, in_seq),
            "within_run_r_clip_vs_genome_entropy": pearson_r(align_arr, ent_seq),
            "within_run_rho_clip_vs_genome_entropy": spearman_rho(align_arr, ent_seq),
            "inference_seconds": elapsed,
        })
        timings.append({"run_id": rid, "seconds": elapsed})
        print(f"[clip] {rid}: mean20={mean_align:.6f} end={end_align:.6f} ({elapsed:.2f}s)", flush=True)

    write_csv(
        out_dir / "clip_per_frame.csv",
        frame_rows,
        [
            "run_id", "condition", "seed", "completed_update", "clip_loss", "clip_alignment",
            "occupied_cells", "occupied_inside_source", "occupied_fraction_of_source",
            "genome_shannon_bits", "source_state_sha256", "rendered_png_sha256",
        ],
    )
    write_csv(
        out_dir / "clip_per_run.csv",
        run_rows,
        [
            "run_id", "condition", "seed", "n_frames", "clip_mean20", "clip_endpoint_1000",
            "clip_min20", "clip_max20", "within_run_r_clip_vs_occupied",
            "within_run_rho_clip_vs_occupied", "within_run_r_clip_vs_inside_source",
            "within_run_rho_clip_vs_inside_source", "within_run_r_clip_vs_genome_entropy",
            "within_run_rho_clip_vs_genome_entropy", "inference_seconds",
        ],
    )
    save_json(out_dir / "clip_metadata.json", {
        "model": CLIP_MODEL,
        "revision": CLIP_REVISION,
        "snapshot": str(clip_snapshot),
        "weights_sha256": actual_sha,
        "prompt": prompt,
        "view": render_manifest["view"],
        "renderer": render_manifest["renderer"],
        "rendering_source_sha256": render_manifest["rendering_source_sha256"],
        "preprocessing": "RGB, 224x224 LANCZOS, float32 /255; existing CLIP normalization",
        "device": str(scorer.device),
        "parameter_dtypes": scorer.parameter_dtypes,
        "model_load_seconds": scorer.model_load_seconds,
        "repeat_max_abs_diff": first_repeat_diff,
        "n_runs": len(run_rows),
        "n_frames": len(frame_rows),
        "within_run_correlation_caveat": "Descriptive within-run associations across 20 correlated frames per simulation only; NOT independent replicates.",
        "python": sys.executable,
        "platform": platform.platform(),
    })


def _worker_siglip(render_manifest, out_dir, siglip_snapshot, expected_file_hashes, *, batch_size=10):
    require_fresh_scores(out_dir, 'siglip')
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    prompt = render_manifest["prompt"]
    siglip_snapshot = Path(siglip_snapshot).resolve()
    for fname, expected_hex in expected_file_hashes.items():
        fpath = siglip_snapshot / fname
        require(fpath.is_file(), f"Missing SigLIP file {fname} in {siglip_snapshot}")
        actual_hex = sha256(fpath)
        require(actual_hex == expected_hex, f"SigLIP SHA-256 mismatch for {fname}: {actual_hex} != {expected_hex}")

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    t_load = time.perf_counter()
    processor = AutoProcessor.from_pretrained(siglip_snapshot, local_files_only=True, use_fast=False)
    model = AutoModel.from_pretrained(
        siglip_snapshot,
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        use_safetensors=True,
    ).to("cpu").eval()
    load_seconds = time.perf_counter() - t_load
    require(
        all(p.device.type == "cpu" and p.dtype == torch.float32 for p in model.parameters()),
        "Expected CPU float32 SigLIP model weights",
    )

    def eval_paths(paths):
        imgs = [Image.open(p).convert("RGB") for p in paths]
        try:
            inputs = processor(
                text=[prompt],
                images=imgs,
                padding="max_length",
                max_length=model.config.text_config.max_position_embeddings,
                truncation=True,
                return_tensors="pt",
            )
        finally:
            for im in imgs:
                im.close()
        require(inputs["input_ids"].shape == (1, 64), "Unexpected SigLIP token padding")
        with torch.inference_mode():
            logits = model(**inputs).logits_per_image[:, 0].cpu()
        require(torch.isfinite(logits).all().item(), "SigLIP returned non-finite logits")
        return logits.tolist()

    by_run = {}
    for item in render_manifest["items"]:
        by_run.setdefault(item["run_id"], []).append(item)

    frame_rows = []
    run_rows = []
    first_repeat_diff = None
    first_single_vs_batch_diff = None

    for run_meta in render_manifest["runs"]:
        rid = run_meta["run_id"]
        ritems = by_run[rid]
        paths = [it["image_path"] for it in ritems]
        t0 = time.perf_counter()
        vals = []
        for s in range(0, len(paths), batch_size):
            vals.extend(eval_paths(paths[s:s + batch_size]))
        elapsed = time.perf_counter() - t0

        if first_repeat_diff is None:
            rep = []
            for s in range(0, len(paths), batch_size):
                rep.extend(eval_paths(paths[s:s + batch_size]))
            first_repeat_diff = max(abs(a - b) for a, b in zip(vals, rep))
            single0 = eval_paths([paths[0]])[0]
            first_single_vs_batch_diff = abs(single0 - vals[0])

        for it, lv in zip(ritems, vals):
            frame_rows.append({
                "run_id": rid,
                "condition": it["condition"],
                "seed": it["seed"],
                "completed_update": it["completed_update"],
                "siglip_logit": float(lv),
                "occupied_cells": it["occupied_cells"],
                "occupied_inside_source": it["occupied_inside_source"],
                "occupied_fraction_of_source": it["occupied_fraction_of_source"],
                "genome_shannon_bits": it["genome_shannon_bits"],
                "source_state_sha256": it["source_state_sha256"],
                "rendered_png_sha256": it["rendered_png_sha256"],
            })

        mean_logit = float(statistics.mean(vals))
        end_logit = float(vals[-1])
        occ_seq = [it["occupied_cells"] for it in ritems]
        in_seq = [it["occupied_inside_source"] for it in ritems]
        ent_seq = [it["genome_shannon_bits"] for it in ritems]
        run_rows.append({
            "run_id": rid,
            "condition": run_meta["condition"],
            "seed": run_meta["seed"],
            "n_frames": len(ritems),
            "siglip_mean20": mean_logit,
            "siglip_endpoint_1000": end_logit,
            "siglip_min20": float(min(vals)),
            "siglip_max20": float(max(vals)),
            "within_run_r_siglip_vs_occupied": pearson_r(vals, occ_seq),
            "within_run_rho_siglip_vs_occupied": spearman_rho(vals, occ_seq),
            "within_run_r_siglip_vs_inside_source": pearson_r(vals, in_seq),
            "within_run_rho_siglip_vs_inside_source": spearman_rho(vals, in_seq),
            "within_run_r_siglip_vs_genome_entropy": pearson_r(vals, ent_seq),
            "within_run_rho_siglip_vs_genome_entropy": spearman_rho(vals, ent_seq),
            "inference_seconds": elapsed,
        })
        print(f"[siglip] {rid}: mean20={mean_logit:.6f} end={end_logit:.6f} ({elapsed:.2f}s)", flush=True)

    write_csv(
        out_dir / "siglip_per_frame.csv",
        frame_rows,
        [
            "run_id", "condition", "seed", "completed_update", "siglip_logit",
            "occupied_cells", "occupied_inside_source", "occupied_fraction_of_source",
            "genome_shannon_bits", "source_state_sha256", "rendered_png_sha256",
        ],
    )
    write_csv(
        out_dir / "siglip_per_run.csv",
        run_rows,
        [
            "run_id", "condition", "seed", "n_frames", "siglip_mean20", "siglip_endpoint_1000",
            "siglip_min20", "siglip_max20", "within_run_r_siglip_vs_occupied",
            "within_run_rho_siglip_vs_occupied", "within_run_r_siglip_vs_inside_source",
            "within_run_rho_siglip_vs_inside_source", "within_run_r_siglip_vs_genome_entropy",
            "within_run_rho_siglip_vs_genome_entropy", "inference_seconds",
        ],
    )
    save_json(out_dir / "siglip_metadata.json", {
        "model": SIGLIP_MODEL,
        "revision": SIGLIP_REVISION,
        "snapshot": str(siglip_snapshot),
        "file_sha256": expected_file_hashes,
        "prompt": prompt,
        "view": render_manifest["view"],
        "renderer": render_manifest["renderer"],
        "rendering_source_sha256": render_manifest["rendering_source_sha256"],
        "processor_class": type(processor).__name__,
        "text_padding": "max_length",
        "text_max_length": int(model.config.text_config.max_position_embeddings),
        "attention": "eager",
        "dtype": "float32",
        "sigmoid_applied": False,
        "batch_size": batch_size,
        "model_load_seconds": load_seconds,
        "repeat_max_abs_logit_diff": first_repeat_diff,
        "single_vs_batch_abs_logit_diff": first_single_vs_batch_diff,
        "n_runs": len(run_rows),
        "n_frames": len(frame_rows),
        "within_run_correlation_caveat": "Descriptive within-run associations across 20 correlated frames per simulation only; NOT independent replicates.",
        "python": sys.executable,
        "platform": platform.platform(),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, help="Completed Coralai batch directory (read-only)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Separate output directory for vision scoring")
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--conditions", nargs="+", help="Optional subset of conditions")
    parser.add_argument("--seeds", nargs="+", type=int, help="Optional subset of seeds")
    parser.add_argument("--clip-python", type=Path, default=ROOT.parent / "coralai-atlas-validation/.venv/bin/python")
    parser.add_argument("--siglip-python", type=Path, default=ROOT / ".cache/venv-siglip/bin/python")
    parser.add_argument("--clip-snapshot", type=Path, default=DEFAULT_CLIP_CACHE / f"hub/models--openai--clip-vit-base-patch32/snapshots/{CLIP_REVISION}")
    parser.add_argument("--siglip-snapshot", type=Path, default=DEFAULT_SIGLIP_CACHE / f"hub/models--google--siglip-base-patch16-224/snapshots/{SIGLIP_REVISION}")
    parser.add_argument("--skip-clip", action="store_true")
    parser.add_argument("--skip-siglip", action="store_true")
    parser.add_argument("--force", action="store_true", help="Deprecated compatibility flag; existing outputs are always protected")
    parser.add_argument("--worker-mode", choices=("clip", "siglip"), help=argparse.SUPPRESS)
    parser.add_argument("--render-manifest", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    protocol = read_json(args.protocol.resolve())
    validate_protocol(protocol)
    out_dir = Path(os.path.abspath(args.output_dir))

    if args.worker_mode == "clip":
        _worker_clip(read_json(args.render_manifest), out_dir, args.clip_snapshot)
        return 0
    if args.worker_mode == "siglip":
        _worker_siglip(
            read_json(args.render_manifest),
            out_dir,
            args.siglip_snapshot,
            protocol["vision"]["models"]["siglip"]["file_sha256"],
        )
        return 0

    require(args.batch_dir is not None, "--batch-dir is required in orchestrator mode")
    require(not (args.skip_clip and args.skip_siglip), "Select at least one model")
    require(not out_dir.resolve().is_relative_to(args.batch_dir.resolve()),
            "Scoring outputs must be outside the source simulation batch")
    for model in ('clip', 'siglip'):
        require_fresh_scores(out_dir, model)
    require(not (out_dir / 'scoring_manifest.json').exists(), f"Existing scoring manifest in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        render_manifest = prepare_rendered_frames(
            args.batch_dir,
            protocol,
            tmp_dir / "frames",
            conditions=args.conditions,
            seeds=args.seeds,
        )
        manifest_path = tmp_dir / "render_manifest.json"
        save_json(manifest_path, render_manifest)

        clip_py = Path(os.path.abspath(args.clip_python))
        siglip_py = Path(os.path.abspath(args.siglip_python))

        base_env = os.environ.copy()
        base_env["HF_HUB_OFFLINE"] = "1"
        base_env["OMP_NUM_THREADS"] = "1"
        base_env["MKL_NUM_THREADS"] = "1"

        if not args.skip_clip:
            require(clip_py.is_file(), f"Missing --clip-python: {clip_py}")
            cmd = [
                str(clip_py), "-B", str(Path(__file__).resolve()),
                "--worker-mode", "clip",
                "--output-dir", str(out_dir),
                "--protocol", str(args.protocol.resolve()),
                "--render-manifest", str(manifest_path),
                "--clip-snapshot", str(args.clip_snapshot.resolve()),
            ]
            subprocess.run(cmd, cwd=ROOT, env=base_env, check=True)

        if not args.skip_siglip:
            require(siglip_py.is_file(), f"Missing --siglip-python: {siglip_py}")
            cmd = [
                str(siglip_py), "-B", str(Path(__file__).resolve()),
                "--worker-mode", "siglip",
                "--output-dir", str(out_dir),
                "--protocol", str(args.protocol.resolve()),
                "--render-manifest", str(manifest_path),
                "--siglip-snapshot", str(args.siglip_snapshot.resolve()),
            ]
            subprocess.run(cmd, cwd=ROOT, env=base_env, check=True)

        # Save lightweight scoring provenance record (without retaining redundant 400 temp PNGs)
        save_json(out_dir / "scoring_manifest.json", {
            "command": shlex.join([sys.executable, *sys.argv]),
            "batch_dir": render_manifest["batch_dir"],
            "protocol_sha256": sha256(args.protocol),
            "prompt": render_manifest["prompt"],
            "view": render_manifest["view"],
            "renderer": render_manifest["renderer"],
            "rendering_source_sha256": render_manifest["rendering_source_sha256"],
            "completed_updates": render_manifest["completed_updates"],
            "n_runs": len(render_manifest["runs"]),
            "n_frames_per_run": len(render_manifest["completed_updates"]),
            "runs": render_manifest["runs"],
            "clip_scored": not args.skip_clip,
            "siglip_scored": not args.skip_siglip,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
