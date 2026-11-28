"""Optional standalone CLIP / SigLIP visual alignment scoring for the food-movement batch.

Strictly separate from ecosystem survival/overlap/entropy analysis; missing JAX,
Transformers, or local model caches record a non-blocking skipped status.
"""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _read_json(path):
    return json.loads(Path(path).read_text())


def _save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _write_csv(path, rows, fieldnames):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(fieldnames), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_skip(out_json, model, reason):
    payload = {
        "status": "skipped_unavailable",
        "model": model,
        "reason": reason,
        "note": "Simulation and ecosystem reporting remain unaffected and independent of CLIP/SigLIP scoring.",
    }
    _save_json(out_json, payload)
    return payload


def _render_batch_frames(batch_dir, tmp_dir, *, view="rgb"):
    """Render 224x224 LANCZOS PNG frames for completed runs using compare_trail_reference."""
    from scripts.compare_trail_reference import load_state, occupancy_image
    from scripts.coralai_rendering import render_rotation_rgb, scoring_image
    from scripts.food_movement_batch_common import (
        expected_captures,
        make_run_config,
        read_json,
        verify_run_directory,
    )

    manifest = read_json(batch_dir / "batch_manifest.json")
    resolved = manifest["resolved_parameters"]
    steps = int(resolved["steps"])
    capture_interval = int(resolved["capture_interval"])
    checkpoint_interval = int(resolved["checkpoint_interval"])
    scored_updates = [u for u in expected_captures(steps, capture_interval) if u > 0]

    items = []
    for entry in manifest["planned_runs"]:
        cond, seed = entry["condition"], int(entry["seed"])
        run_id = entry["run_id"]
        run_dir = batch_dir / "runs" / cond / f"seed_{seed}" / "run"
        cfg = make_run_config(manifest["condition_configs"][cond], seed)
        ver_status, _ = verify_run_directory(
            run_dir, cfg, capture_interval=capture_interval, checkpoint_interval=checkpoint_interval
        )
        if ver_status != "completed":
            continue
        for u in scored_updates:
            state = load_state(run_dir, u)
            pil_img = render_rotation_rgb(state) if view == "rgb" else occupancy_image(state)
            resized = scoring_image(pil_img)
            frame_path = tmp_dir / f"{cond}__{seed}__{u:07d}.png"
            resized.save(frame_path)
            items.append({
                "run_id": run_id,
                "condition": cond,
                "seed": seed,
                "completed_update": u,
                "image_path": str(frame_path),
            })
    return items, scored_updates


def _score_rendered_items(
    batch_dir,
    items,
    scored_updates,
    *,
    model="clip",
    prompt="branching colonies",
    view="rgb",
    device="cpu",
    model_path=None,
    local_files_only=True,
    output_dir=None,
):
    batch_dir = Path(batch_dir).resolve()
    report_dir = Path(output_dir) if output_dir is not None else batch_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_json = report_dir / "vision_scores.json"
    out_csv = report_dir / "vision_scores.csv"
    if out_json.exists() or out_csv.exists():
        raise FileExistsError(f"Refusing to overwrite vision scores in {report_dir}")

    if model == "clip":
        if not (importlib.util.find_spec("jax") and importlib.util.find_spec("transformers")):
            return _write_skip(out_json, model, "CLIP scoring requires JAX + foundation_models/transformers in active Python.")
        import jax
        from scripts.clip_scoring import ClipScorer, load_clip_image

        try:
            scorer = ClipScorer(device=device, model_path=model_path)
            text_emb = scorer.text_embeddings([prompt])
        except Exception as exc:
            return _write_skip(out_json, model, f"Could not load CLIP weights locally/on {device}: {type(exc).__name__}: {exc}")
        model_name = "openai/clip-vit-base-patch32"
        score_unit = "clip_alignment (-asal_target_loss)"
        score_loss = jax.jit(lambda image: scorer.losses([image], text_emb)[0, 0])
        score_fn = lambda path: (lambda loss: (-loss, loss))(float(jax.device_get(score_loss(load_clip_image(path)))))
    elif model == "siglip":
        if not (importlib.util.find_spec("transformers") and importlib.util.find_spec("torch")):
            return _write_skip(out_json, model, "SigLIP scoring requires torch + transformers in active Python.")
        import torch
        from PIL import Image
        from transformers import AutoModel, AutoProcessor

        model_ref = str(model_path) if model_path is not None else "google/siglip-base-patch16-224"
        try:
            processor = AutoProcessor.from_pretrained(model_ref, local_files_only=local_files_only, use_fast=False)
            siglip = AutoModel.from_pretrained(model_ref, local_files_only=local_files_only, attn_implementation="eager").to("cpu").eval()
        except Exception as exc:
            return _write_skip(out_json, model, f"Could not load SigLIP weights locally: {type(exc).__name__}: {exc}")
        model_name = model_ref
        score_unit = "siglip_logit (logits_per_image[:, 0])"

        def score_fn(path):
            with Image.open(path) as img:
                inputs = processor(
                    text=[prompt],
                    images=[img.convert("RGB")],
                    padding="max_length",
                    max_length=siglip.config.text_config.max_position_embeddings,
                    truncation=True,
                    return_tensors="pt",
                )
            with torch.inference_mode():
                val = float(siglip(**inputs).logits_per_image[0, 0].item())
            return val, None
    else:
        raise ValueError(f"Unsupported vision model: {model}")

    rows = []
    run_scores = {}
    for index, item in enumerate(items):
        val, loss = score_fn(item["image_path"])
        rows.append({
            "run_id": item["run_id"],
            "condition": item["condition"],
            "seed": item["seed"],
            "completed_update": item["completed_update"],
            "view": view,
            "model": model_name,
            "score": val,
            "asal_target_loss": loss if loss is not None else "",
        })
        run_scores.setdefault((item["condition"], item["seed"]), []).append(val)
        if (index + 1) % len(scored_updates) == 0:
            print(f"[vision] {model}: {index+1}/{len(items)} frames", flush=True)

    cond_means = {}
    for (cond, _seed), vals in run_scores.items():
        cond_means.setdefault(cond, []).append(statistics.mean(vals))

    _write_csv(
        out_csv,
        rows,
        fieldnames=["run_id", "condition", "seed", "completed_update", "view", "model", "score", "asal_target_loss"],
    )
    from scripts.coralai_rendering import renderer_metadata, ROTATION_RGB
    shape = _read_json(batch_dir / 'batch_manifest.json')['resolved_parameters']['shape']
    payload = {
        "status": "completed",
        "model": model,
        "model_name": model_name,
        "score_unit": score_unit,
        "prompt": prompt,
        "view": view,
        "renderer": renderer_metadata(ROTATION_RGB, (shape, shape)) if view == 'rgb' else {
            "name": "occupancy_binary_v1", "occupied": "state[0,13] >= 0",
            "colors_rgb": {"empty": [20, 29, 40], "occupied": [69, 211, 230]},
            "orientation": "state[x,y] -> image[row=y,column=x]",
            "source_dimensions_wh": [shape, shape], "model_input_dimensions_wh": [224, 224],
            "resize": "RGB LANCZOS"},
        "comparability": "Legacy optional scorer; use score_food_movement_followup_vision.py for pinned-model evidence",
        "scored_updates": scored_updates,
        "condition_mean_scores": {cond: float(statistics.mean(vals)) for cond, vals in cond_means.items() if vals},
        "caveat": "Prompt alignment scores reflect visual aesthetics/prompt fit only and do NOT demonstrate biological adaptation, food tracking, or survival.",
    }
    _save_json(out_json, payload)
    print(f"[vision] Saved optional {model} alignment scores to {out_json}", flush=True)
    return payload


def run_optional_vision_scoring(
    batch_dir,
    *,
    python_bin=None,
    model="clip",
    prompt="branching colonies",
    view="rgb",
    device="cpu",
    model_path=None,
    hf_cache=None,
    local_files_only=True,
    output_dir=None,
):
    """Run vision scoring in current Python or via a separate --vision-python interpreter."""
    batch_dir = Path(batch_dir).resolve()
    report_dir = Path(output_dir).resolve() if output_dir is not None else batch_dir / "report"
    out_json = report_dir / "vision_scores.json"
    if out_json.exists() or (report_dir / 'vision_scores.csv').exists():
        raise FileExistsError(f"Refusing to overwrite vision scores in {report_dir}")
    report_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        items, scored_updates = _render_batch_frames(batch_dir, tmp_dir, view=view)
        if not items:
            return _write_skip(out_json, model, "No verified completed runs available to score.")

        if python_bin is not None:
            # Preserve symlink paths so virtualenv site-packages discovery remains intact.
            vision_py = Path(os.path.abspath(python_bin))
            if not vision_py.is_file():
                return _write_skip(out_json, model, f"Requested --vision-python does not exist: {vision_py}")
            manifest_file = tmp_dir / "render_manifest.json"
            _save_json(manifest_file, {"items": items, "scored_updates": scored_updates})
            cmd = [
                str(vision_py),
                "-B",
                str(Path(__file__).resolve()),
                "--batch-dir",
                str(batch_dir),
                "--rendered-manifest",
                str(manifest_file),
                "--model",
                model,
                "--prompt",
                prompt,
                "--view",
                view,
                "--device",
                device,
            ]
            if model_path is not None:
                cmd.extend(["--model-path", str(model_path)])
            cmd.extend(["--output-dir", str(report_dir)])
            if local_files_only:
                cmd.append("--local-files-only")
            env = os.environ.copy()
            if hf_cache is not None:
                env["HF_HOME"] = str(Path(hf_cache).resolve())
                env["HF_HUB_CACHE"] = str(Path(hf_cache).resolve() / "hub")
            if local_files_only:
                env["HF_HUB_OFFLINE"] = "1"
            proc = subprocess.run(cmd, cwd=ROOT, env=env, check=False)
            if proc.returncode != 0 or not out_json.is_file():
                return _write_skip(out_json, model, f"Optional vision scoring subprocess exited with code {proc.returncode}")
            return _read_json(out_json)

        return _score_rendered_items(
            batch_dir,
            items,
            scored_updates,
            model=model,
            prompt=prompt,
            view=view,
            device=device,
            model_path=model_path,
            local_files_only=local_files_only,
            output_dir=report_dir,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Separate scoring destination; defaults to batch-dir/report")
    parser.add_argument("--python", type=Path, help="Optional separate Python interpreter containing JAX/Transformers")
    parser.add_argument("--rendered-manifest", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--model", choices=("clip", "siglip"), default="clip")
    parser.add_argument("--prompt", default="branching colonies")
    parser.add_argument("--view", choices=("rgb", "occupancy"), default="rgb")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--hf-cache", type=Path)
    parser.add_argument("--local-files-only", action="store_true", default=True)
    args = parser.parse_args(argv)
    if args.rendered_manifest is not None:
        meta = _read_json(args.rendered_manifest)
        _score_rendered_items(
            args.batch_dir,
            meta["items"],
            meta["scored_updates"],
            model=args.model,
            prompt=args.prompt,
            view=args.view,
            device=args.device,
            model_path=args.model_path,
            local_files_only=args.local_files_only,
            output_dir=args.output_dir,
        )
        return 0

    run_optional_vision_scoring(
        args.batch_dir,
        python_bin=args.python,
        model=args.model,
        prompt=args.prompt,
        view=args.view,
        device=args.device,
        model_path=args.model_path,
        hf_cache=args.hf_cache,
        local_files_only=args.local_files_only,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
