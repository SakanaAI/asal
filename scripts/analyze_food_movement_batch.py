"""Validate completed/partial runs and generate measurements, plots, and comparison reports."""

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if "MPLCONFIGDIR" not in os.environ:
    _mpl_cache = ROOT / ".cache/matplotlib"
    _mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(_mpl_cache)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
import torch  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.analyze_food_movement import same_mask_counts  # noqa: E402
from scripts.compare_trail_reference import (  # noqa: E402
    load_resource,
    load_state,
    occupancy_image,
)
from scripts.coralai_rendering import render_rotation_rgb, render_genome_rgb  # noqa: E402
from scripts.food_movement_batch_common import (  # noqa: E402
    expected_captures,
    expected_checkpoints,
    expected_displacement,
    make_run_config,
    read_json,
    read_run_status,
    require,
    save_json,
    verify_run_directory,
    write_csv,
)
from scripts.score_entropy import binned_entropy, score_checkpoint, shannon_bits  # noqa: E402


CONDITION_COLORS = {
    "fixed": "#1f2937",
    "slower": "#0284c7",
    "faster": "#ea580c",
    "slower_reverses": "#7c3aed",
}
CONDITION_LINESTYLES = {
    "fixed": "-",
    "slower": "-",
    "faster": "-",
    "slower_reverses": "--",
}
PAGE = (250, 248, 242)
INK = (24, 30, 38)
MUTED = (100, 110, 122)
FAIL_BG = (248, 232, 232)
FAIL_BORDER = (185, 28, 28)
ORANGE = (255, 140, 40)
CYAN = (65, 205, 235)

CELL_EVENT_PHASES = (
    "colonization",
    "resource_death",
    "chunk_death",
    "radiation",
    "cleanup",
    "cull",
)


def load_font(size):
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def read_numeric_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def independent_reserve_array(initial_capacity, opts, update, *, inject_rate):
    """Independently compute the expected float32 reserve capacity at a completed update."""
    arr = torch.from_numpy(initial_capacity.astype(np.float32, copy=True))
    rate = float(inject_rate)
    for _ in range(1, update + 1):
        arr.sub_(arr.clamp(max=rate)).clamp_(min=0.0)
    offset = expected_displacement(opts, update)
    if offset:
        arr = torch.roll(arr, offset, dims=1)
    return arr.numpy()


def compute_entropy_from_state(state):
    """Compute living-cell genome entropy and full-grid energy/infra binned entropy (bin_width=1.0)."""
    genome = state[0, 13]
    living = genome >= 0
    alive_cells = int(living.sum().item())
    if alive_cells:
        ids, counts = torch.unique(genome[living].to(torch.int64), return_counts=True)
        genome_ids = int(ids.numel())
        genome_bits = shannon_bits(counts.cpu().numpy())
    else:
        genome_ids = 0
        genome_bits = 0.0
    energy_bits = binned_entropy(state[0, 0].cpu().numpy(), 1.0)
    infra_bits = binned_entropy(state[0, 1].cpu().numpy(), 1.0)
    return {
        "alive_cells": alive_cells,
        "occupied_genome_ids": genome_ids,
        "genome_shannon_bits": float(genome_bits),
        "energy_binned_entropy_bits": float(energy_bits),
        "infrastructure_binned_entropy_bits": float(infra_bits),
    }


def verify_step_log_alignment(run_dir, res_rows, steps, log_interval):
    """Verify historical step_log.csv has completed_update == logged_step + 1 vs resource_metrics.csv."""
    step_log_path = run_dir / "step_log.csv"
    rows = read_numeric_csv(step_log_path)
    expected_steps = list(range(0, steps, log_interval))
    logged_steps = [int(float(r["step"])) for r in rows]
    require(logged_steps == expected_steps, f"Unexpected step_log.csv steps in {run_dir}")

    pop_col = next((c for c in ("n_alive", "population", "alive_cells", "occupied_cells") if c in rows[0]), None)
    require(pop_col is not None, f"Could not find population column in {step_log_path}")

    res_by_u = {int(float(r["completed_update"])): int(float(r["occupied_cells"])) for r in res_rows}
    res_energy_by_u = {
        int(float(r["completed_update"])): float(r["total_energy"])
        for r in res_rows if "total_energy" in r
    }
    aligned_mismatches = 0
    aligned_energy_max_diff = 0.0
    unaligned_diffs = 0
    max_unaligned_abs_diff = 0
    for row in rows:
        logged_step = int(float(row["step"]))
        logged_pop = int(round(float(row[pop_col])))
        if logged_pop != res_by_u[logged_step + 1]:
            aligned_mismatches += 1
        if "total_energy" in row and (logged_step + 1) in res_energy_by_u:
            aligned_energy_max_diff = max(
                aligned_energy_max_diff,
                abs(float(row["total_energy"]) - res_energy_by_u[logged_step + 1]),
            )
        diff = abs(logged_pop - res_by_u[logged_step])
        if diff:
            unaligned_diffs += 1
            max_unaligned_abs_diff = max(max_unaligned_abs_diff, diff)

    require(
        aligned_mismatches == 0,
        f"step_log.csv ({pop_col}) failed completed_update = logged_step + 1 alignment in {run_dir}: {aligned_mismatches} mismatches",
    )
    return {
        "population_column": pop_col,
        "rows_checked": len(rows),
        "aligned_at_step_plus_1": True,
        "aligned_mismatches": aligned_mismatches,
        "aligned_total_energy_max_abs_diff": aligned_energy_max_diff,
        "rows_differing_if_unaligned_at_logged_step": unaligned_diffs,
        "max_abs_diff_if_unaligned": max_unaligned_abs_diff,
    }


def validate_completed_run(run_dir, cfg, *, capture_interval, checkpoint_interval):
    """Verify internal physics, capture, checkpoint, event, entropy, and log consistency for one completed run."""
    steps = int(cfg["steps"])
    opts = cfg["env_options"]
    inject_rate = float(opts["inject_rate"])
    log_interval = int(cfg.get("log_interval", 10))
    captures = expected_captures(steps, capture_interval)
    checkpoints = expected_checkpoints(steps, checkpoint_interval)

    res_rows = read_numeric_csv(run_dir / "resource_metrics.csv")
    evt_rows = read_numeric_csv(run_dir / "cell_events.csv")

    per_update_rows = []
    for u, r in enumerate(res_rows):
        cu = int(float(r["completed_update"]))
        require(cu == u, f"Unexpected resource_metrics update order in {run_dir}")
        occ = int(float(r["occupied_cells"]))
        in_src = int(float(r["occupied_inside_source"]))
        out_src = int(float(r["occupied_outside_source"]))
        require(occ == in_src + out_src, f"Occupancy partition mismatch at update {u} in {run_dir}")
        src_key = "source_cells" if "source_cells" in r else ("current_source_cells" if "current_source_cells" in r else None)
        src_cells = int(float(r[src_key])) if src_key else None
        rem_cap = float(r["remaining_capacity"])
        cum_req = float(r["cumulative_requested"])
        cum_del = float(r["cumulative_delivered"])
        cum_clip = float(r["cumulative_clipped"])
        require(abs(cum_req - cum_del - cum_clip) < 0.05, f"Resource clipping accounting mismatch at update {u}")
        per_update_rows.append({
            "completed_update": u,
            "occupied_cells": occ,
            "occupied_inside_source": in_src,
            "occupied_outside_source": out_src,
            "current_source_cells": src_cells,
            "occupied_fraction_of_source": (in_src / src_cells) if src_cells else float("nan"),
            "remaining_capacity": rem_cap,
            "cumulative_requested": cum_req,
            "cumulative_delivered": cum_del,
            "cumulative_clipped": cum_clip,
            "reserve_offset_y": expected_displacement(opts, u),
        })

    # Verify cell_events.csv ties exactly to resource_metrics occupancy.
    event_totals = {f"{phase}_gains": 0 for phase in CELL_EVENT_PHASES}
    event_totals.update({f"{phase}_losses": 0 for phase in CELL_EVENT_PHASES})
    event_totals.update({"net_gains": 0, "net_losses": 0})
    for idx, e in enumerate(evt_rows, start=1):
        cu = int(float(e["completed_update"]))
        require(cu == idx, f"Unexpected cell_events update order in {run_dir}")
        before = int(float(e["occupied_before"]))
        after = int(float(e["occupied_after"]))
        ng = int(float(e["net_gains"]))
        nl = int(float(e["net_losses"]))
        require(before == per_update_rows[idx - 1]["occupied_cells"], f"cell_events occupied_before mismatch at update {idx}")
        require(after == per_update_rows[idx]["occupied_cells"], f"cell_events occupied_after mismatch at update {idx}")
        require(after - before == ng - nl, f"cell_events net gain/loss mismatch at update {idx}")
        for key in list(event_totals):
            if key in e:
                event_totals[key] += int(float(e[key]))

    step_log_info = verify_step_log_alignment(run_dir, res_rows, steps, log_interval)

    init_state_pt = torch.load(run_dir / "initial_state.pt", weights_only=True)
    init_res = load_resource(run_dir, 0)
    init_cap = init_res["capacity"]
    initial_source_mask = init_cap > 0

    snapshot_map = {}
    max_cap_diff = 0.0
    max_rem_cap_diff = 0.0
    ckpt_entropy_verified = 0
    ckpt_state_verified = 0
    screenshot_verified = 0

    for u in captures:
        state = load_state(run_dir, u)
        res = load_resource(run_dir, u)
        cap = res["capacity"]
        if u == 0:
            require(torch.equal(state, init_state_pt), f"update_0000000 differs from initial_state.pt in {run_dir}")

        expected_cap = independent_reserve_array(init_cap, opts, u, inject_rate=inject_rate)
        cap_diff = float(np.max(np.abs(cap - expected_cap)))
        max_cap_diff = max(max_cap_diff, cap_diff)
        require(cap_diff < 1e-4, f"Reserve array mismatch at update {u} in {run_dir}: max_abs_diff={cap_diff}")

        rem_diff = abs(float(cap.astype(np.float64).sum()) - per_update_rows[u]["remaining_capacity"])
        max_rem_cap_diff = max(max_rem_cap_diff, rem_diff)
        require(rem_diff < 1e-2, f"remaining_capacity mismatch vs resource npz at update {u} in {run_dir}: diff={rem_diff}")

        # Screenshots use genome IDs; scoring uses the separate rotation renderer.
        shot_path = run_dir / f"screenshots/step_{u:07d}.png"
        expected_shot = render_genome_rgb(state)
        with Image.open(shot_path) as actual_shot:
            require(actual_shot.convert("RGB").tobytes() == expected_shot.tobytes(), f"Screenshot mismatch at update {u} in {run_dir}")
        screenshot_verified += 1

        # Verify checkpoint substrate alignment when checkpoint exists at update u.
        ckpt_path = run_dir / f"checkpoint_{u:07d}/substrate.pt"
        if u in checkpoints:
            ckpt_state = torch.load(ckpt_path, weights_only=True)
            require(torch.equal(state, ckpt_state), f"frame_states != checkpoint substrate at update {u} in {run_dir}")
            ckpt_state_verified += 1

        occupied_mask = (state[0, 13] >= 0).cpu().numpy()
        source_mask = cap > 0
        occ_cells = int(occupied_mask.sum())
        src_cells = int(source_mask.sum())
        in_src = int((occupied_mask & source_mask).sum())
        out_src = int((occupied_mask & (~source_mask)).sum())
        require(occ_cells == per_update_rows[u]["occupied_cells"], f"Snapshot occupied_cells mismatch at {u}")
        require(in_src == per_update_rows[u]["occupied_inside_source"], f"Snapshot inside_source mismatch at {u}")
        require(out_src == per_update_rows[u]["occupied_outside_source"], f"Snapshot outside_source mismatch at {u}")
        if per_update_rows[u]["current_source_cells"] is None:
            per_update_rows[u]["current_source_cells"] = src_cells
            per_update_rows[u]["occupied_fraction_of_source"] = in_src / src_cells if src_cells else float("nan")
        else:
            require(src_cells == per_update_rows[u]["current_source_cells"], f"Snapshot source cell count mismatch at {u}")

        ent = compute_entropy_from_state(state)
        require(ent["alive_cells"] == occ_cells, f"Entropy alive_cells mismatch at {u}")
        if u in checkpoints:
            ckpt_ent = score_checkpoint(ckpt_path, bin_width=1.0)
            for key in (
                "alive_cells",
                "occupied_genome_ids",
                "genome_shannon_bits",
                "energy_binned_entropy_bits",
                "infrastructure_binned_entropy_bits",
            ):
                if isinstance(ent[key], int):
                    require(ent[key] == ckpt_ent[key], f"Entropy {key} mismatch vs checkpoint at {u}")
                else:
                    require(abs(ent[key] - ckpt_ent[key]) < 1e-9, f"Entropy {key} float mismatch vs checkpoint at {u}")
            ckpt_entropy_verified += 1

        snapshot_map[u] = {
            "completed_update": u,
            "occupied_cells": occ_cells,
            "occupied_inside_source": in_src,
            "occupied_outside_source": out_src,
            "current_source_cells": src_cells,
            "occupied_fraction_of_source": (in_src / src_cells) if src_cells else float("nan"),
            "occupied_in_initial_source": int((occupied_mask & initial_source_mask).sum()),
            "remaining_capacity": float(cap.astype(np.float64).sum()),
            "reserve_offset_y": expected_displacement(opts, u),
            **ent,
        }

    return {
        "per_update_rows": per_update_rows,
        "snapshots": snapshot_map,
        "initial_source_mask": initial_source_mask,
        "event_totals": event_totals,
        "step_log_alignment": step_log_info,
        "checks": {
            "screenshots_pixel_verified": screenshot_verified,
            "checkpoint_states_verified": ckpt_state_verified,
            "checkpoint_entropy_verified": ckpt_entropy_verified,
            "max_reserve_capacity_array_abs_diff": max_cap_diff,
            "max_remaining_capacity_abs_diff": max_rem_cap_diff,
            "events_reconciled_with_resource_metrics": True,
        },
    }


def mask_outline_rgb(canvas, mask, color, width=2):
    """Draw a clean crisp border around a boolean source mask on an HxWx3 uint8 array."""
    edge = np.zeros_like(mask, dtype=bool)
    for _ in range(width):
        padded = np.pad(mask, 1, constant_values=False)
        interior = padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:]
        edge |= mask & (~interior)
        # Expand inward slightly by shrinking core
        mask = interior
    # Both displays map state[x,y] to image[row=y,column=x].
    canvas[edge.T] = color
    return canvas


def render_world_tile(run_dir, update, initial_mask, *, size=220, mode="rgb"):
    """Render rotation RGB or occupancy, x/y -> column/row, with food outlines."""
    state = load_state(run_dir, update)
    res = load_resource(run_dir, update)
    current_mask = res["capacity"] > 0
    if mode == "rgb":
        base_img = render_rotation_rgb(state)
    elif mode == "occupancy":
        base_img = occupancy_image(state)
    else:
        raise ValueError(f"Unsupported view mode: {mode}")

    arr = np.asarray(base_img, dtype=np.uint8).copy()
    # mask_outline_rgb transposes each state-coordinate mask into that image frame.
    arr = mask_outline_rgb(arr, initial_mask, CYAN, width=max(1, arr.shape[0] // 200))
    arr = mask_outline_rgb(arr, current_mask, ORANGE, width=max(1, arr.shape[0] // 200))
    img = Image.fromarray(arr, mode="RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.NEAREST)
    return img


def placeholder_tile(size, title, subtitle):
    img = Image.new("RGB", (size, size), FAIL_BG)
    draw = ImageDraw.Draw(img)
    draw.rectangle((1, 1, size - 2, size - 2), outline=FAIL_BORDER, width=3)
    draw.line((8, 8, size - 9, size - 9), fill=FAIL_BORDER, width=2)
    draw.line((8, size - 9, size - 9, 8), fill=FAIL_BORDER, width=2)
    f_big = load_font(15)
    f_sm = load_font(11)
    draw.text((12, size // 2 - 22), title, fill=FAIL_BORDER, font=f_big)
    draw.text((12, size // 2 + 2), subtitle[:32], fill=INK, font=f_sm)
    return img


def choose_matched_updates(captures):
    """Select 5 representative updates across the rollout (including 0, mid, and end)."""
    if len(captures) <= 5:
        return captures
    target_indices = sorted({round(i * (len(captures) - 1) / 4) for i in range(5)})
    return [captures[idx] for idx in target_indices]


def render_matched_updates_grid(report_dir, manifest, run_records, valid_data, captures, mode, filename):
    conditions = manifest["conditions"]
    seeds = [int(s) for s in manifest["seeds"]]
    chosen_seed = None
    best_count = -1
    for seed in seeds:
        count = sum(1 for c in conditions if (c, seed) in valid_data)
        if count > best_count:
            best_count = count
            chosen_seed = seed
    updates = choose_matched_updates(captures)
    cond_labels = {c["name"]: c["label"] for c in manifest["condition_metadata"] if "name" in c} if "condition_metadata" in manifest else {}

    tile = 200
    pad_x, pad_y = 14, 34
    left_label = 175
    header_h = 84
    w = max(960, left_label + len(updates) * (tile + pad_x) + 20)
    h = header_h + len(conditions) * (tile + pad_y) + 32
    canvas = Image.new("RGB", (w, h), PAGE)
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(19)
    f_sub = load_font(12)
    f_hdr = load_font(13)
    f_cap = load_font(11)

    view_name = "Energy/infra/rotation RGB + food outlines" if mode == "rgb" else "Living occupancy (genome >= 0) + food outlines"
    draw.text((20, 14), f"Matched Updates Comparison — Seed {chosen_seed} ({view_name})", fill=INK, font=f_title)
    draw.text(
        (20, 42),
        f"Cyan outline = initial reserve (u=0) | Orange outline = current reserve | Representative seed {chosen_seed} ({best_count}/{len(conditions)} conditions completed)",
        fill=MUTED,
        font=f_sub,
    )

    for col, u in enumerate(updates):
        x0 = left_label + col * (tile + pad_x)
        draw.text((x0 + 4, header_h - 22), f"Update {u}", fill=INK, font=f_hdr)

    for row, cond in enumerate(conditions):
        y0 = header_h + row * (tile + pad_y)
        label = cond_labels.get(cond, cond)
        draw.text((16, y0 + tile // 2 - 18), label, fill=INK, font=f_hdr)
        draw.text((16, y0 + tile // 2 + 2), f"({cond})", fill=MUTED, font=f_cap)
        rec = run_records[(cond, chosen_seed)]
        for col, u in enumerate(updates):
            x0 = left_label + col * (tile + pad_x)
            if (cond, chosen_seed) in valid_data:
                data = valid_data[(cond, chosen_seed)]
                snap = data["snapshots"][u]
                img = render_world_tile(rec["run_dir"], u, data["initial_source_mask"], size=tile, mode=mode)
                canvas.paste(img, (x0, y0))
                draw.text(
                    (x0 + 2, y0 + tile + 4),
                    f"alive={snap['alive_cells']} | in={snap['occupied_inside_source']}/{snap['current_source_cells']} ({100*snap['occupied_fraction_of_source']:.1f}%)",
                    fill=INK,
                    font=f_cap,
                )
            else:
                p_img = placeholder_tile(tile, rec["status"].upper(), rec.get("error") or "unavailable")
                canvas.paste(p_img, (x0, y0))
                draw.text((x0 + 2, y0 + tile + 4), f"{rec['status']}: no output", fill=FAIL_BORDER, font=f_cap)

    out_path = report_dir / filename
    canvas.save(out_path)
    return {"path": str(out_path), "representative_seed": chosen_seed, "updates": updates}


def render_endpoint_gallery(report_dir, manifest, run_records, valid_data, steps):
    conditions = manifest["conditions"]
    seeds = [int(s) for s in manifest["seeds"]]
    completed_n = sum(1 for r in run_records.values() if r["status"] == "completed")
    total_n = len(run_records)

    tile = 180
    pad_x, pad_y = 14, 38
    left_label = 160
    header_h = 84
    w = max(960, left_label + len(seeds) * (tile + pad_x) + 20)
    h = header_h + len(conditions) * (tile + pad_y) + 28
    canvas = Image.new("RGB", (w, h), PAGE)
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(19)
    f_sub = load_font(12)
    f_hdr = load_font(13)
    f_cap = load_font(11)

    draw.text((20, 14), f"Full Batch Endpoint Gallery — Update {steps} ({completed_n}/{total_n} runs completed)", fill=INK, font=f_title)
    draw.text(
        (20, 42),
        "Every planned condition x seed shown explicitly. Cyan = initial food mask; Orange = current food mask; red border = missing/failed run.",
        fill=MUTED,
        font=f_sub,
    )

    for col, seed in enumerate(seeds):
        x0 = left_label + col * (tile + pad_x)
        draw.text((x0 + 4, header_h - 22), f"Seed {seed}", fill=INK, font=f_hdr)

    for row, cond in enumerate(conditions):
        y0 = header_h + row * (tile + pad_y)
        draw.text((16, y0 + tile // 2 - 8), cond, fill=INK, font=f_hdr)
        for col, seed in enumerate(seeds):
            x0 = left_label + col * (tile + pad_x)
            rec = run_records[(cond, seed)]
            if (cond, seed) in valid_data:
                data = valid_data[(cond, seed)]
                snap = data["snapshots"][steps]
                img = render_world_tile(rec["run_dir"], steps, data["initial_source_mask"], size=tile, mode="rgb")
                canvas.paste(img, (x0, y0))
                draw.text(
                    (x0 + 2, y0 + tile + 3),
                    f"alive={snap['alive_cells']} | in={snap['occupied_inside_source']} ({100*snap['occupied_fraction_of_source']:.1f}%)",
                    fill=INK,
                    font=f_cap,
                )
                draw.text(
                    (x0 + 2, y0 + tile + 17),
                    f"H_genome={snap['genome_shannon_bits']:.2f} bits",
                    fill=MUTED,
                    font=f_cap,
                )
            else:
                p_img = placeholder_tile(tile, rec["status"].upper(), rec.get("error") or "not run")
                canvas.paste(p_img, (x0, y0))
                draw.text((x0 + 2, y0 + tile + 4), f"{rec['status']}: missing/failed", fill=FAIL_BORDER, font=f_cap)

    out_path = report_dir / "endpoint_gallery.png"
    canvas.save(out_path)
    return out_path


def plot_trajectories(report_dir, manifest, run_records, valid_data, steps):
    conditions = manifest["conditions"]
    seeds = [int(s) for s in manifest["seeds"]]
    completed_n = sum(1 for r in run_records.values() if r["status"] == "completed")
    total_n = len(run_records)

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 11.5), sharex=True, constrained_layout=True)
    panels = [
        ("occupied_cells", "Total Living Cells (genome >= 0)"),
        ("occupied_inside_source", "Living Cells Inside Current Food Reserve"),
        ("occupied_fraction_of_source", "Occupied Fraction of Current Food Reserve"),
    ]

    for ax, (metric, ylabel) in zip(axes, panels):
        for cond in conditions:
            color = CONDITION_COLORS.get(cond, "#334155")
            series_list = []
            updates = None
            for seed in seeds:
                if (cond, seed) not in valid_data:
                    continue
                rows = valid_data[(cond, seed)]["per_update_rows"]
                updates = [r["completed_update"] for r in rows]
                vals = [r[metric] for r in rows]
                series_list.append(vals)
                ax.plot(updates, vals, color=color, alpha=0.28, linewidth=1.0)
            if series_list and updates is not None:
                mean_vals = np.mean(np.array(series_list, dtype=np.float64), axis=0)
                ax.plot(
                    updates,
                    mean_vals,
                    color=color,
                    linestyle=CONDITION_LINESTYLES.get(cond, "-"),
                    linewidth=2.4,
                    label=f"{cond} (n={len(series_list)}/{len(seeds)})",
                )
        if steps >= 500:
            ax.axvline(500, color="#64748b", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, alpha=0.25)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", frameon=True, fontsize=9)

    axes[-1].set_xlabel("Completed Update", fontsize=11)
    fig.suptitle(
        f"Ecosystem Population & Current-Food-Overlap Trajectories ({completed_n}/{total_n} runs completed)\n"
        "Thin lines: individual seeds | Bold lines: condition means",
        fontsize=12,
        fontweight="bold",
    )
    out_path = report_dir / "trajectories.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_paired_and_entropy(report_dir, manifest, run_records, valid_data, paired_rows, captures, steps):
    conditions = manifest["conditions"]
    seeds = [int(s) for s in manifest["seeds"]]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), constrained_layout=True)

    # Top-left: Same-mask paired difference vs fixed over captured snapshots
    ax = axes[0, 0]
    ax.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    for cond in [c for c in conditions if c != "fixed"]:
        color = CONDITION_COLORS.get(cond, "#334155")
        per_seed_curves = []
        for seed in seeds:
            if (cond, seed) not in valid_data or ("fixed", seed) not in valid_data:
                continue
            mov = valid_data[(cond, seed)]
            fix = valid_data[("fixed", seed)]
            diffs = []
            for u in captures:
                m_dir = run_records[(cond, seed)]["run_dir"]
                f_dir = run_records[("fixed", seed)]["run_dir"]
                m_occ = (load_state(m_dir, u)[0, 13] >= 0).cpu().numpy()
                f_occ = (load_state(f_dir, u)[0, 13] >= 0).cpu().numpy()
                m_src = load_resource(m_dir, u)["capacity"] > 0
                counts = same_mask_counts(f_occ, m_occ, m_src, mov["initial_source_mask"])
                diffs.append(counts["moving_minus_fixed_in_same_source"])
            per_seed_curves.append(diffs)
            ax.plot(captures, diffs, color=color, alpha=0.3, linewidth=1.0)
        if per_seed_curves:
            mean_curve = np.mean(np.array(per_seed_curves, dtype=np.float64), axis=0)
            ax.plot(
                captures,
                mean_curve,
                color=color,
                linestyle=CONDITION_LINESTYLES.get(cond, "-"),
                linewidth=2.3,
                label=f"{cond} - fixed (n={len(per_seed_curves)})",
            )
    ax.set_title("Same-Mask Difference vs Fixed (on moving condition's current reserve)", fontsize=10)
    ax.set_xlabel("Completed Update")
    ax.set_ylabel("Cells (moving minus fixed in same mask)")
    ax.grid(True, alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8)

    # Top-right: Endpoint paired summary scatter + mean bars
    ax = axes[0, 1]
    ax.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    pairs_to_plot = [
        ("slower", "fixed", "slower - fixed"),
        ("faster", "fixed", "faster - fixed"),
        ("slower_reverses", "fixed", "rev - fixed"),
        ("slower_reverses", "slower", "rev - slower"),
    ]
    xs, labels = [], []
    for idx, (treat, ref, lbl) in enumerate(pairs_to_plot):
        sub = [r for r in paired_rows if r["treatment"] == treat and r["reference"] == ref]
        if not sub:
            continue
        vals = [r["same_mask_inside_diff_endpoint"] for r in sub]
        color = CONDITION_COLORS.get(treat, "#334155")
        ax.bar([idx], [float(np.mean(vals))], color=color, alpha=0.35, width=0.55)
        ax.scatter([idx] * len(vals), vals, color=color, zorder=3, s=36)
        xs.append(idx)
        labels.append(f"{lbl}\n(n={len(vals)})")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_title(f"Endpoint Paired Same-Mask Difference (Update {steps})", fontsize=10)
    ax.set_ylabel("Living cells in treatment current mask (delta)")
    ax.grid(True, axis="y", alpha=0.25)

    # Bottom-left: Genome Shannon entropy
    ax = axes[1, 0]
    for cond in conditions:
        color = CONDITION_COLORS.get(cond, "#334155")
        curves = []
        for seed in seeds:
            if (cond, seed) not in valid_data:
                continue
            vals = [valid_data[(cond, seed)]["snapshots"][u]["genome_shannon_bits"] for u in captures]
            curves.append(vals)
            ax.plot(captures, vals, color=color, alpha=0.28, linewidth=1.0)
        if curves:
            ax.plot(
                captures,
                np.mean(np.array(curves, dtype=np.float64), axis=0),
                color=color,
                linestyle=CONDITION_LINESTYLES.get(cond, "-"),
                linewidth=2.3,
                label=cond,
            )
    ax.set_title("Genome Diversity (Shannon bits, living cells ch 13 >= 0)", fontsize=10)
    ax.set_xlabel("Completed Update")
    ax.set_ylabel("Shannon entropy (bits)")
    ax.grid(True, alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=8)

    # Bottom-right: Energy and Infra binned entropy
    ax = axes[1, 1]
    for cond in conditions:
        color = CONDITION_COLORS.get(cond, "#334155")
        e_curves = []
        i_curves = []
        for seed in seeds:
            if (cond, seed) not in valid_data:
                continue
            e_curves.append([valid_data[(cond, seed)]["snapshots"][u]["energy_binned_entropy_bits"] for u in captures])
            i_curves.append([valid_data[(cond, seed)]["snapshots"][u]["infrastructure_binned_entropy_bits"] for u in captures])
        if e_curves:
            ax.plot(captures, np.mean(np.array(e_curves, dtype=np.float64), axis=0), color=color, linewidth=2.0, label=f"{cond} energy")
            ax.plot(captures, np.mean(np.array(i_curves, dtype=np.float64), axis=0), color=color, linewidth=1.6, linestyle="--", label=f"{cond} infra")
    ax.set_title("Energy (solid) & Infra (dashed) Binned Entropy (all cells, bin=1.0)", fontsize=10)
    ax.set_xlabel("Completed Update")
    ax.set_ylabel("Binned entropy (bits)")
    ax.grid(True, alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best", fontsize=7, ncol=2)

    out_path = report_dir / "paired_and_entropy.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def summarize_values(vals):
    if not vals:
        return {"n": 0, "mean": None, "sd": None, "median": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": float(statistics.mean(vals)),
        "sd": float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0,
        "median": float(statistics.median(vals)),
        "min": float(min(vals)),
        "max": float(max(vals)),
    }


def analyze_batch(batch_dir, *, output_dir=None):
    batch_dir = Path(batch_dir).resolve()
    manifest = read_json(batch_dir / "batch_manifest.json")
    resolved = manifest["resolved_parameters"]
    steps = int(resolved["steps"])
    shape = int(resolved["shape"])
    capture_interval = int(resolved["capture_interval"])
    checkpoint_interval = int(resolved["checkpoint_interval"])
    captures = expected_captures(steps, capture_interval)

    report_dir = Path(output_dir).resolve() if output_dir is not None else batch_dir / "report"
    if output_dir is not None:
        require(not report_dir.is_relative_to(batch_dir), "Report output must be outside the source batch")
    report_dir.mkdir(parents=True, exist_ok=output_dir is None)

    run_records = {}
    valid_data = {}
    per_update_csv_rows = []
    snapshot_csv_rows = []
    run_summary_rows = []
    alignment_per_run = {}

    for entry in manifest["planned_runs"]:
        cond = entry["condition"]
        seed = int(entry["seed"])
        run_id = entry["run_id"]
        slot = batch_dir / "runs" / cond / f"seed_{seed}"
        run_dir = slot / "run"
        status_path = slot / "run_status.json"
        prior_status = read_run_status(status_path)
        expected_cfg = make_run_config(manifest["condition_configs"][cond], seed)

        ver_status, ver_info = verify_run_directory(
            run_dir,
            expected_cfg,
            capture_interval=capture_interval,
            checkpoint_interval=checkpoint_interval,
        )

        if ver_status == "completed":
            status = "completed"
            error_msg = None
            data = validate_completed_run(
                run_dir,
                expected_cfg,
                capture_interval=capture_interval,
                checkpoint_interval=checkpoint_interval,
            )
            valid_data[(cond, seed)] = data
            alignment_per_run[run_id] = {
                **data["checks"],
                "step_log_alignment": data["step_log_alignment"],
            }
            for r in data["per_update_rows"]:
                per_update_csv_rows.append({"run_id": run_id, "condition": cond, "seed": seed, **r})
            for u in captures:
                snapshot_csv_rows.append({"run_id": run_id, "condition": cond, "seed": seed, **data["snapshots"][u]})

            end_snap = data["snapshots"][steps]
            start_snap = data["snapshots"][0]
            all_inside = [r["occupied_inside_source"] for r in data["per_update_rows"]]
            all_occ = [r["occupied_cells"] for r in data["per_update_rows"]]
            all_frac = [r["occupied_fraction_of_source"] for r in data["per_update_rows"]]
            run_summary_rows.append({
                "run_id": run_id,
                "condition": cond,
                "seed": seed,
                "status": "completed",
                "error": "",
                "wall_seconds": prior_status.get("wall_seconds", ver_info.get("elapsed_seconds", "")),
                "initial_occupied": start_snap["occupied_cells"],
                "endpoint_occupied": end_snap["occupied_cells"],
                "mean_occupied": float(statistics.mean(all_occ)),
                "endpoint_inside_source": end_snap["occupied_inside_source"],
                "mean_inside_source": float(statistics.mean(all_inside)),
                "endpoint_outside_source": end_snap["occupied_outside_source"],
                "endpoint_fraction_of_source": end_snap["occupied_fraction_of_source"],
                "mean_fraction_of_source": float(statistics.mean(all_frac)),
                "endpoint_in_initial_source": end_snap["occupied_in_initial_source"],
                "endpoint_genome_ids": end_snap["occupied_genome_ids"],
                "endpoint_genome_shannon_bits": end_snap["genome_shannon_bits"],
                "endpoint_energy_entropy_bits": end_snap["energy_binned_entropy_bits"],
                "endpoint_infra_entropy_bits": end_snap["infrastructure_binned_entropy_bits"],
                "colonization_gains": data["event_totals"]["colonization_gains"],
                "radiation_gains": data["event_totals"]["radiation_gains"],
                "net_gains": data["event_totals"]["net_gains"],
                "net_losses": data["event_totals"]["net_losses"],
                "source_revision": prior_status.get("source_revision", manifest["provenance"]["git_commit"]),
            })
        else:
            status = "failed" if prior_status.get("status") == "failed" else ver_status
            error_msg = prior_status.get("error") or ver_info.get("reason")
            alignment_per_run[run_id] = {"status": status, "reason": error_msg}
            run_summary_rows.append({
                "run_id": run_id,
                "condition": cond,
                "seed": seed,
                "status": status,
                "error": error_msg or "",
                "wall_seconds": prior_status.get("wall_seconds", ""),
                "initial_occupied": "",
                "endpoint_occupied": "",
                "mean_occupied": "",
                "endpoint_inside_source": "",
                "mean_inside_source": "",
                "endpoint_outside_source": "",
                "endpoint_fraction_of_source": "",
                "mean_fraction_of_source": "",
                "endpoint_in_initial_source": "",
                "endpoint_genome_ids": "",
                "endpoint_genome_shannon_bits": "",
                "endpoint_energy_entropy_bits": "",
                "endpoint_infra_entropy_bits": "",
                "colonization_gains": "",
                "radiation_gains": "",
                "net_gains": "",
                "net_losses": "",
                "source_revision": prior_status.get("source_revision", manifest["provenance"]["git_commit"]),
            })

        run_records[(cond, seed)] = {
            "run_id": run_id,
            "condition": cond,
            "seed": seed,
            "status": status,
            "error": error_msg,
            "slot": slot,
            "run_dir": run_dir,
        }

    # Per-seed cross-condition checks: initial bitwise equality & pre-shift equality check
    seed_alignment = {}
    for seed in [int(s) for s in manifest["seeds"]]:
        completed_conds = [c for c in manifest["conditions"] if (c, seed) in valid_data]
        if len(completed_conds) < 2:
            seed_alignment[str(seed)] = {"completed_conditions": completed_conds, "initial_equal": None, "pre_shift_checks": {}}
            continue
        ref_c = "fixed" if "fixed" in completed_conds else completed_conds[0]
        ref_dir = run_records[(ref_c, seed)]["run_dir"]
        ref_s0 = load_state(ref_dir, 0)
        ref_r0 = load_resource(ref_dir, 0)["capacity"]
        init_state_equal = all(
            torch.equal(ref_s0, load_state(run_records[(c, seed)]["run_dir"], 0))
            for c in completed_conds
        )
        init_res_equal = all(
            np.array_equal(ref_r0, load_resource(run_records[(c, seed)]["run_dir"], 0)["capacity"])
            for c in completed_conds
        )
        # Check whether conditions match bitwise before their first divergence update.
        pre_shift_checks = {}
        for cond in completed_conds:
            if cond == ref_c:
                continue
            interval = int(manifest["condition_configs"][cond]["env_options"].get("shift_interval", 0))
            pre_updates = [u for u in captures if u > 0 and (interval == 0 or u < interval)]
            if pre_updates:
                c_dir = run_records[(cond, seed)]["run_dir"]
                last_pre = max(pre_updates)
                state_equal = torch.equal(load_state(ref_dir, last_pre), load_state(c_dir, last_pre))
                res_equal = np.array_equal(load_resource(ref_dir, last_pre)["capacity"], load_resource(c_dir, last_pre)["capacity"])
                pre_shift_checks[f"{cond}_vs_{ref_c}_at_{last_pre}"] = {
                    "update": last_pre,
                    "state_bitwise_equal": state_equal,
                    "resource_bitwise_equal": res_equal,
                }
        if ("slower", seed) in valid_data and ("slower_reverses", seed) in valid_data:
            rev_u = int(manifest["condition_configs"]["slower_reverses"]["env_options"].get("reverse_after_update", 0))
            pre_rev = [u for u in captures if 0 < u <= rev_u]
            if pre_rev:
                last_pre = max(pre_rev)
                s_dir = run_records[("slower", seed)]["run_dir"]
                r_dir = run_records[("slower_reverses", seed)]["run_dir"]
                pre_shift_checks[f"slower_reverses_vs_slower_at_{last_pre}"] = {
                    "update": last_pre,
                    "state_bitwise_equal": torch.equal(load_state(s_dir, last_pre), load_state(r_dir, last_pre)),
                    "resource_bitwise_equal": np.array_equal(load_resource(s_dir, last_pre)["capacity"], load_resource(r_dir, last_pre)["capacity"]),
                }
        seed_alignment[str(seed)] = {
            "completed_conditions": completed_conds,
            "initial_state_bitwise_equal": init_state_equal,
            "initial_resource_bitwise_equal": init_res_equal,
            "pre_shift_checks": pre_shift_checks,
        }

    # Paired comparisons per seed (vs fixed, plus slower_reverses vs slower)
    paired_csv_rows = []
    pair_specs = [(c, "fixed") for c in manifest["conditions"] if c != "fixed" and "fixed" in manifest["conditions"]]
    if "slower" in manifest["conditions"] and "slower_reverses" in manifest["conditions"]:
        pair_specs.append(("slower_reverses", "slower"))

    for treat, ref in pair_specs:
        for seed in [int(s) for s in manifest["seeds"]]:
            if (treat, seed) not in valid_data or (ref, seed) not in valid_data:
                continue
            t_dir = run_records[(treat, seed)]["run_dir"]
            r_dir = run_records[(ref, seed)]["run_dir"]
            t_data = valid_data[(treat, seed)]
            r_data = valid_data[(ref, seed)]

            t_end_occ = (load_state(t_dir, steps)[0, 13] >= 0).cpu().numpy()
            r_end_occ = (load_state(r_dir, steps)[0, 13] >= 0).cpu().numpy()
            t_end_src = load_resource(t_dir, steps)["capacity"] > 0
            end_mask = same_mask_counts(r_end_occ, t_end_occ, t_end_src, t_data["initial_source_mask"])

            snap_same_mask_diffs = []
            for u in captures:
                t_u_occ = (load_state(t_dir, u)[0, 13] >= 0).cpu().numpy()
                r_u_occ = (load_state(r_dir, u)[0, 13] >= 0).cpu().numpy()
                t_u_src = load_resource(t_dir, u)["capacity"] > 0
                c = same_mask_counts(r_u_occ, t_u_occ, t_u_src, t_data["initial_source_mask"])
                snap_same_mask_diffs.append(c["moving_minus_fixed_in_same_source"])

            src_cells = end_mask["current_source_cells"]
            t_end_snap = t_data["snapshots"][steps]
            r_end_snap = r_data["snapshots"][steps]
            paired_csv_rows.append({
                "treatment": treat,
                "reference": ref,
                "seed": seed,
                "endpoint_update": steps,
                "treatment_occupied_endpoint": t_end_snap["occupied_cells"],
                "reference_occupied_endpoint": r_end_snap["occupied_cells"],
                "occupied_diff_endpoint": t_end_snap["occupied_cells"] - r_end_snap["occupied_cells"],
                "treatment_in_own_source_endpoint": end_mask["moving_occupied_in_current_source"],
                "reference_in_treatment_source_endpoint": end_mask["fixed_occupied_in_same_moving_source"],
                "same_mask_inside_diff_endpoint": end_mask["moving_minus_fixed_in_same_source"],
                "same_mask_fraction_diff_endpoint": (end_mask["moving_minus_fixed_in_same_source"] / src_cells) if src_cells else float("nan"),
                "treatment_in_initial_source_endpoint": end_mask["moving_occupied_in_initial_source"],
                "reference_in_initial_source_endpoint": r_end_snap["occupied_in_initial_source"],
                "mean_same_mask_inside_diff_snapshots": float(statistics.mean(snap_same_mask_diffs)),
                "genome_entropy_diff_endpoint": t_end_snap["genome_shannon_bits"] - r_end_snap["genome_shannon_bits"],
            })

    # Write CSV artifacts
    write_csv(
        report_dir / "per_update_measurements.csv",
        per_update_csv_rows,
        fieldnames=[
            "run_id", "condition", "seed", "completed_update", "occupied_cells",
            "occupied_inside_source", "occupied_outside_source", "current_source_cells",
            "occupied_fraction_of_source", "remaining_capacity", "cumulative_requested",
            "cumulative_delivered", "cumulative_clipped", "reserve_offset_y",
        ],
    )
    write_csv(
        report_dir / "snapshot_measurements.csv",
        snapshot_csv_rows,
        fieldnames=[
            "run_id", "condition", "seed", "completed_update", "occupied_cells",
            "occupied_inside_source", "occupied_outside_source", "current_source_cells",
            "occupied_fraction_of_source", "occupied_in_initial_source", "remaining_capacity",
            "reserve_offset_y", "alive_cells", "occupied_genome_ids",
            "genome_shannon_bits", "energy_binned_entropy_bits", "infrastructure_binned_entropy_bits",
        ],
    )
    write_csv(report_dir / "run_summary.csv", run_summary_rows)
    write_csv(
        report_dir / "paired_summary.csv",
        paired_csv_rows,
        fieldnames=[
            "treatment", "reference", "seed", "endpoint_update",
            "treatment_occupied_endpoint", "reference_occupied_endpoint", "occupied_diff_endpoint",
            "treatment_in_own_source_endpoint", "reference_in_treatment_source_endpoint",
            "same_mask_inside_diff_endpoint", "same_mask_fraction_diff_endpoint",
            "treatment_in_initial_source_endpoint", "reference_in_initial_source_endpoint",
            "mean_same_mask_inside_diff_snapshots", "genome_entropy_diff_endpoint",
        ],
    )

    alignment_doc = {
        "completed_runs": sum(1 for r in run_records.values() if r["status"] == "completed"),
        "planned_runs": len(run_records),
        "per_run": alignment_per_run,
        "per_seed": seed_alignment,
    }
    save_json(report_dir / "alignment_checks.json", alignment_doc)

    # Validation JSON summarizing batch-level scientific/engineering sanity checks
    initial_all_equal = all(
        v.get("initial_state_bitwise_equal") and v.get("initial_resource_bitwise_equal")
        for v in seed_alignment.values()
        if v.get("initial_state_bitwise_equal") is not None
    )
    validation_doc = {
        "schema_version": 1,
        "grid_shape": [shape, shape],
        "steps": steps,
        "capture_interval": capture_interval,
        "checkpoint_interval": checkpoint_interval,
        "resource_wraps": manifest["preflight"]["resource_wraps"],
        "completed_runs": alignment_doc["completed_runs"],
        "planned_runs": alignment_doc["planned_runs"],
        "missing_or_failed_runs": [
            {"run_id": r["run_id"], "status": r["status"], "error": r["error"]}
            for r in run_records.values() if r["status"] != "completed"
        ],
        "initial_equality_across_completed_conditions_per_seed": initial_all_equal,
        "entropy_protocol": manifest.get("entropy", {}),
    }
    save_json(report_dir / "validation.json", validation_doc)

    # Generate plots & galleries
    plot_trajectories(report_dir, manifest, run_records, valid_data, steps)
    plot_paired_and_entropy(report_dir, manifest, run_records, valid_data, paired_csv_rows, captures, steps)
    matched_rgb_meta = render_matched_updates_grid(
        report_dir, manifest, run_records, valid_data, captures, "rgb", "matched_updates_comparison.png"
    )
    render_matched_updates_grid(
        report_dir, manifest, run_records, valid_data, captures, "occupancy", "matched_updates_occupancy.png"
    )
    render_endpoint_gallery(report_dir, manifest, run_records, valid_data, steps)

    # Condition and paired summaries
    condition_stats = {}
    for cond in manifest["conditions"]:
        comp = [r for r in run_summary_rows if r["condition"] == cond and r["status"] == "completed"]
        condition_stats[cond] = {
            "completed": len(comp),
            "planned": sum(1 for r in run_summary_rows if r["condition"] == cond),
            "endpoint_occupied": summarize_values([r["endpoint_occupied"] for r in comp]),
            "endpoint_inside_source": summarize_values([r["endpoint_inside_source"] for r in comp]),
            "endpoint_fraction_of_source": summarize_values([r["endpoint_fraction_of_source"] for r in comp]),
            "endpoint_genome_shannon_bits": summarize_values([r["endpoint_genome_shannon_bits"] for r in comp]),
        }

    paired_stats = {}
    for treat, ref in pair_specs:
        sub = [r for r in paired_csv_rows if r["treatment"] == treat and r["reference"] == ref]
        key = f"{treat}_minus_{ref}"
        paired_stats[key] = {
            "n_pairs": len(sub),
            "occupied_diff_endpoint": summarize_values([r["occupied_diff_endpoint"] for r in sub]),
            "same_mask_inside_diff_endpoint": summarize_values([r["same_mask_inside_diff_endpoint"] for r in sub]),
            "same_mask_fraction_diff_endpoint": summarize_values([r["same_mask_fraction_diff_endpoint"] for r in sub]),
            "positive_negative_zero_same_mask": {
                "positive": sum(1 for r in sub if r["same_mask_inside_diff_endpoint"] > 0),
                "negative": sum(1 for r in sub if r["same_mask_inside_diff_endpoint"] < 0),
                "zero": sum(1 for r in sub if r["same_mask_inside_diff_endpoint"] == 0),
            },
            "positive_negative_zero_occupied": {
                "positive": sum(1 for r in sub if r["occupied_diff_endpoint"] > 0),
                "negative": sum(1 for r in sub if r["occupied_diff_endpoint"] < 0),
                "zero": sum(1 for r in sub if r["occupied_diff_endpoint"] == 0),
            },
        }

    # Check optional vision scores without ever letting them dominate or replace ecosystem conclusions.
    # Optional legacy scores belong to the source batch, even for an external report.
    vision_path = batch_dir / "report/vision_scores.json"
    vision_data = read_json(vision_path) if vision_path.is_file() else None

    summary_json = {
        "schema_version": 1,
        "completed_runs": alignment_doc["completed_runs"],
        "planned_runs": alignment_doc["planned_runs"],
        "missing_or_failed_runs": validation_doc["missing_or_failed_runs"],
        "matched_updates_representative": matched_rgb_meta,
        "condition_statistics": condition_stats,
        "paired_statistics": paired_stats,
        "vision_scoring_present": bool(vision_data and vision_data.get("status") == "completed"),
        "vision_status": vision_data.get("status") if vision_data else "not_run",
    }
    save_json(report_dir / "report_summary.json", summary_json)

    print(f"[analysis] Generated measurements and figures at {report_dir}", flush=True)
    return summary_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True, help="Existing batch output directory containing batch_manifest.json")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh report directory; source batch remains read-only")
    args = parser.parse_args(argv)
    analyze_batch(args.batch_dir, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
