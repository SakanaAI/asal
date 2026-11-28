"""Analyze original and fresh confirmation batches together with decoupled CLIP/SigLIP alignment scores."""

import argparse
import csv
import hashlib
import json
import math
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

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.score_food_movement_followup_vision import pearson_r, spearman_rho  # noqa: E402


DEFAULT_PROTOCOL = ROOT / "results/week14/food_movement_followup/protocol.json"


def read_json(path):
    return json.loads(Path(path).read_text())


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fieldnames=None):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cols = list(fieldnames) if fieldnames is not None else list(rows[0])
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def tree_digest(root_dir):
    root_dir = Path(root_dir)
    h = hashlib.sha256()
    files = sorted(p for p in root_dir.rglob("*") if p.is_file())
    total_bytes = 0
    for p in files:
        rel = p.relative_to(root_dir).as_posix()
        data = p.read_bytes()
        total_bytes += len(data)
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(data).hexdigest().encode("ascii"))
        h.update(b"\n")
    return {"sha256": h.hexdigest(), "files": len(files), "bytes": total_bytes}


def load_cohort_time_averaged_diff(batch_dir):
    """Compute time-averaged occupied cells across completed updates 1..1000 per run."""
    rows = read_csv(Path(batch_dir) / "report/per_update_measurements.csv")
    by_run = {}
    updates = {}
    for row in rows:
        u = int(float(row["completed_update"]))
        if u >= 1:
            by_run.setdefault(row["run_id"], []).append(float(row["occupied_cells"]))
            updates.setdefault(row['run_id'], []).append(u)
    for rid, observed in updates.items():
        require(sorted(observed) == list(range(1, 1001)), f"{rid}: expected each completed update 1..1000 once")
    return {rid: float(statistics.mean(vals)) for rid, vals in by_run.items()}


def summarize(vals):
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


def sign_counts(vals):
    return {
        "positive": sum(1 for v in vals if v > 0),
        "negative": sum(1 for v in vals if v < 0),
        "zero": sum(1 for v in vals if v == 0),
    }


def load_cohort_bundle(cohort_name, batch_dir, vision_dir=None):
    batch_dir = Path(batch_dir).resolve()
    run_rows = read_csv(batch_dir / "report/run_summary.csv")
    paired_rows = read_csv(batch_dir / "report/paired_summary.csv")
    align_doc = read_json(batch_dir / "report/alignment_checks.json")
    val_doc = read_json(batch_dir / "report/validation.json")
    mean_1_1000 = load_cohort_time_averaged_diff(batch_dir)
    require(len({r['run_id'] for r in run_rows}) == len(run_rows), "Duplicate ecosystem run IDs")
    require(set(mean_1_1000) == {r['run_id'] for r in run_rows}, "Per-update and run summary IDs differ")

    clip_by_run = {}
    siglip_by_run = {}
    clip_meta = None
    siglip_meta = None
    if vision_dir is not None and Path(vision_dir).is_dir():
        vdir = Path(vision_dir)
        if (vdir / "clip_per_run.csv").is_file():
            scored = read_csv(vdir / 'clip_per_run.csv')
            clip_by_run = {r["run_id"]: r for r in scored}
            require(len(scored) == len(clip_by_run), "Duplicate CLIP run IDs")
            clip_meta = read_json(vdir / "clip_metadata.json")
        if (vdir / "siglip_per_run.csv").is_file():
            scored = read_csv(vdir / 'siglip_per_run.csv')
            siglip_by_run = {r["run_id"]: r for r in scored}
            require(len(scored) == len(siglip_by_run), "Duplicate SigLIP run IDs")
            siglip_meta = read_json(vdir / "siglip_metadata.json")

    for model, lookup in (('CLIP', clip_by_run), ('SigLIP', siglip_by_run)):
        if not lookup:
            continue  # A wholly absent optional model is represented as missing, not scored zero.
        require(set(lookup) == {r['run_id'] for r in run_rows}, f"{model}: scoring/ecosystem run IDs differ")
        for r in run_rows:
            score = lookup[r['run_id']]
            require(score['condition'] == r['condition'] and int(score['seed']) == int(r['seed'])
                    and int(score['n_frames']) == 20, f"{model}: run identity or snapshot count mismatch")
    runs = []
    run_by_key = {}
    for r in run_rows:
        rid = r["run_id"]
        require(r["status"] == "completed", f"{cohort_name}: incomplete run {rid}")
        c_row = clip_by_run.get(rid, {})
        s_row = siglip_by_run.get(rid, {})
        rec = {
            "cohort": cohort_name,
            "run_id": rid,
            "condition": r["condition"],
            "seed": int(r["seed"]),
            "endpoint_occupied": int(float(r["endpoint_occupied"])),
            "mean_occupied_0_1000": float(r["mean_occupied"]),
            "mean_occupied_1_1000": mean_1_1000[rid],
            "endpoint_inside_source": int(float(r["endpoint_inside_source"])),
            "mean_inside_source": float(r["mean_inside_source"]),
            "endpoint_fraction_of_source": float(r["endpoint_fraction_of_source"]),
            "endpoint_genome_ids": int(float(r["endpoint_genome_ids"])),
            "endpoint_genome_shannon_bits": float(r["endpoint_genome_shannon_bits"]),
            "wall_seconds": float(r["wall_seconds"]),
            "clip_mean20": float(c_row["clip_mean20"]) if c_row else None,
            "clip_endpoint_1000": float(c_row["clip_endpoint_1000"]) if c_row else None,
            "within_run_rho_clip_occupied": float(c_row["within_run_rho_clip_vs_occupied"]) if c_row else None,
            "within_run_rho_clip_inside_source": float(c_row["within_run_rho_clip_vs_inside_source"]) if c_row else None,
            "within_run_rho_clip_genome_entropy": float(c_row["within_run_rho_clip_vs_genome_entropy"]) if c_row else None,
            "siglip_mean20": float(s_row["siglip_mean20"]) if s_row else None,
            "siglip_endpoint_1000": float(s_row["siglip_endpoint_1000"]) if s_row else None,
            "within_run_rho_siglip_occupied": float(s_row["within_run_rho_siglip_vs_occupied"]) if s_row else None,
            "within_run_rho_siglip_inside_source": float(s_row["within_run_rho_siglip_vs_inside_source"]) if s_row else None,
            "within_run_rho_siglip_genome_entropy": float(s_row["within_run_rho_siglip_vs_genome_entropy"]) if s_row else None,
        }
        runs.append(rec)
        run_by_key[(rec["condition"], rec["seed"])] = rec

    paired = []
    for p in paired_rows:
        treat, ref, seed = p["treatment"], p["reference"], int(p["seed"])
        t_rec = run_by_key[(treat, seed)]
        r_rec = run_by_key[(ref, seed)]
        clip_m_diff = (t_rec["clip_mean20"] - r_rec["clip_mean20"]) if (t_rec["clip_mean20"] is not None and r_rec["clip_mean20"] is not None) else None
        clip_e_diff = (t_rec["clip_endpoint_1000"] - r_rec["clip_endpoint_1000"]) if (t_rec["clip_endpoint_1000"] is not None and r_rec["clip_endpoint_1000"] is not None) else None
        sig_m_diff = (t_rec["siglip_mean20"] - r_rec["siglip_mean20"]) if (t_rec["siglip_mean20"] is not None and r_rec["siglip_mean20"] is not None) else None
        sig_e_diff = (t_rec["siglip_endpoint_1000"] - r_rec["siglip_endpoint_1000"]) if (t_rec["siglip_endpoint_1000"] is not None and r_rec["siglip_endpoint_1000"] is not None) else None

        paired.append({
            "cohort": cohort_name,
            "treatment": treat,
            "reference": ref,
            "seed": seed,
            "treatment_endpoint_occupied": t_rec["endpoint_occupied"],
            "reference_endpoint_occupied": r_rec["endpoint_occupied"],
            "occupied_diff_endpoint": int(float(p["occupied_diff_endpoint"])),
            "time_avg_occupied_1_1000_diff": t_rec["mean_occupied_1_1000"] - r_rec["mean_occupied_1_1000"],
            "treatment_in_own_source_endpoint": int(float(p["treatment_in_own_source_endpoint"])),
            "reference_in_treatment_source_endpoint": int(float(p["reference_in_treatment_source_endpoint"])),
            "same_mask_inside_diff_endpoint": int(float(p["same_mask_inside_diff_endpoint"])),
            "same_mask_fraction_diff_endpoint": float(p["same_mask_fraction_diff_endpoint"]),
            "mean_same_mask_inside_diff_snapshots": float(p["mean_same_mask_inside_diff_snapshots"]),
            "treatment_genome_shannon_bits": t_rec["endpoint_genome_shannon_bits"],
            "reference_genome_shannon_bits": r_rec["endpoint_genome_shannon_bits"],
            "genome_entropy_diff_endpoint": float(p["genome_entropy_diff_endpoint"]),
            "clip_mean20_treatment": t_rec["clip_mean20"],
            "clip_mean20_reference": r_rec["clip_mean20"],
            "clip_mean20_diff": clip_m_diff,
            "clip_endpoint_diff": clip_e_diff,
            "siglip_mean20_treatment": t_rec["siglip_mean20"],
            "siglip_mean20_reference": r_rec["siglip_mean20"],
            "siglip_mean20_diff": sig_m_diff,
            "siglip_endpoint_diff": sig_e_diff,
        })

    return {
        "cohort": cohort_name,
        "batch_dir": str(batch_dir),
        "runs": runs,
        "paired": paired,
        "alignment": align_doc,
        "validation": val_doc,
        "clip_metadata": clip_meta,
        "siglip_metadata": siglip_meta,
    }


def plot_exploratory_vs_confirmation(report_dir, orig_pairs, conf_pairs):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), constrained_layout=True)

    panels = [
        ("occupied_diff_endpoint", "Primary: Final Occupied-Cell Delta (u=1000)\nfaster minus fixed (cells)"),
        ("same_mask_inside_diff_endpoint", "Secondary: Same-Mask Overlap Delta (u=1000)\nmoving minus fixed in faster reserve (cells)"),
        ("genome_entropy_diff_endpoint", "Secondary: Genome Shannon Entropy Delta (u=1000)\nfaster minus fixed (bits, genome >= 0)"),
    ]

    for ax, (col, title) in zip(axes, panels):
        ax.axhline(0.0, color="#334155", linestyle="--", linewidth=1.0)
        o_vals = [r[col] for r in orig_pairs]
        c_vals = [r[col] for r in conf_pairs]
        o_seeds = [str(r["seed"]) for r in orig_pairs]
        c_seeds = [str(r["seed"]) for r in conf_pairs]

        x_o = np.arange(len(o_vals))
        x_c = np.arange(len(c_vals)) + len(o_vals) + 1.0

        ax.bar(x_o, o_vals, color="#0284c7", alpha=0.8, label="Exploratory (1101..1105)")
        ax.bar(x_c, c_vals, color="#ea580c", alpha=0.8, label="Confirmation (1106..1110)")
        ax.axhline(float(np.mean(o_vals)), color="#0369a1", linestyle=":", linewidth=1.3, xmin=0.04, xmax=0.45)
        ax.axhline(float(np.mean(c_vals)), color="#c2410c", linestyle=":", linewidth=1.3, xmin=0.55, xmax=0.96)

        ax.set_xticks(list(x_o) + list(x_c))
        ax.set_xticklabels(o_seeds + c_seeds, fontsize=8, rotation=30)
        ax.set_title(title, fontsize=10)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Exploratory Batch (Seeds 1101–1105) vs Fresh Confirmation Batch (Seeds 1106–1110)", fontsize=12, fontweight="bold")
    out = report_dir / "exploratory_vs_confirmation.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_vision_vs_ecosystem(report_dir, orig_bundle, conf_bundle=None):
    all_runs = list(orig_bundle["runs"])
    if conf_bundle is not None:
        all_runs.extend(conf_bundle["runs"])

    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.5), constrained_layout=True)
    cond_colors = {"fixed": "#1f2937", "slower": "#0284c7", "faster": "#ea580c", "slower_reverses": "#7c3aed"}

    for row_idx, (model_key, score_col, diff_col, unit_label, title_prefix) in enumerate([
        ("clip", "clip_mean20", "clip_mean20_diff", "CLIP alignment (-loss, cosine)", "CLIP"),
        ("siglip", "siglip_mean20", "siglip_mean20_diff", "SigLIP logit (raw image-text logit)", "SigLIP"),
    ]):
        # Col 0: Run-level score vs Endpoint occupied cells
        ax = axes[row_idx, 0]
        for r in all_runs:
            if r[score_col] is None:
                continue
            marker = "o" if r["cohort"] == "exploratory" else "^"
            ax.scatter(
                r["endpoint_occupied"],
                r[score_col],
                color=cond_colors[r["condition"]],
                marker=marker,
                s=52,
                alpha=0.88,
                label=f"{r['condition']} ({r['cohort']})" if r["seed"] in (1101, 1106) else None,
            )
        valid = [r for r in all_runs if r[score_col] is not None]
        rho = spearman_rho([r["endpoint_occupied"] for r in valid], [r[score_col] for r in valid])
        ax.set_title(f"{title_prefix} mean20 vs Endpoint Occupied\n(Spearman rho = {rho:+.3f}, n={len(valid)} runs)" if rho is not None else title_prefix, fontsize=9.5)
        ax.set_xlabel("Endpoint occupied cells (u=1000)")
        ax.set_ylabel(unit_label)
        ax.grid(True, alpha=0.25)
        if row_idx == 0:
            handles, labels = ax.get_legend_handles_labels()
            by_lbl = dict(zip(labels, handles))
            ax.legend(by_lbl.values(), by_lbl.keys(), fontsize=7, loc="best")

        # Col 1: Run-level score vs Endpoint genome entropy
        ax = axes[row_idx, 1]
        for r in valid:
            marker = "o" if r["cohort"] == "exploratory" else "^"
            ax.scatter(r["endpoint_genome_shannon_bits"], r[score_col], color=cond_colors[r["condition"]], marker=marker, s=52, alpha=0.88)
        rho_ent = spearman_rho([r["endpoint_genome_shannon_bits"] for r in valid], [r[score_col] for r in valid])
        ax.set_title(f"{title_prefix} mean20 vs Genome Entropy\n(Spearman rho = {rho_ent:+.3f}, n={len(valid)} runs)" if rho_ent is not None else title_prefix, fontsize=9.5)
        ax.set_xlabel("Endpoint genome Shannon entropy (bits)")
        ax.set_ylabel(unit_label)
        ax.grid(True, alpha=0.25)

        # Col 2: Paired faster - fixed diff vs occupied_diff_endpoint
        ax = axes[row_idx, 2]
        ax.axhline(0.0, color="#64748b", linestyle="--", linewidth=0.9)
        ax.axvline(0.0, color="#64748b", linestyle="--", linewidth=0.9)
        pairs = [p for p in orig_bundle["paired"] if p["treatment"] == "faster" and p["reference"] == "fixed" and p[diff_col] is not None]
        if conf_bundle is not None:
            pairs.extend([p for p in conf_bundle["paired"] if p["treatment"] == "faster" and p["reference"] == "fixed" and p[diff_col] is not None])
        for p in pairs:
            c = "#0284c7" if p["cohort"] == "exploratory" else "#ea580c"
            m = "o" if p["cohort"] == "exploratory" else "^"
            ax.scatter(p["occupied_diff_endpoint"], p[diff_col], color=c, marker=m, s=64)
            ax.annotate(str(p["seed"]), (p["occupied_diff_endpoint"], p[diff_col]), fontsize=8, xytext=(4, 4), textcoords="offset points")
        rho_pair = spearman_rho([p["occupied_diff_endpoint"] for p in pairs], [p[diff_col] for p in pairs])
        ax.set_title(f"Matched Seeds faster-fixed: Δ{title_prefix} vs ΔOccupied\n(Spearman rho = {rho_pair:+.3f}, n={len(pairs)} pairs)" if rho_pair is not None else title_prefix, fontsize=9.5)
        ax.set_xlabel("faster minus fixed occupied cells (u=1000)")
        ax.set_ylabel(f"faster minus fixed ({unit_label})")
        ax.grid(True, alpha=0.25)

    fig.suptitle('Image-Text Alignment ("branching colonies", Separate Model Scales) vs Ecosystem Measurements\nCircles = Exploratory runs (1101–1105) | Triangles = Confirmation runs (1106–1110)', fontsize=11.5, fontweight="bold")
    out = report_dir / "vision_vs_ecosystem.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def compute_rank_agreements(orig_bundle, conf_bundle=None):
    """Compute separate run-level and paired-seed rank/sign correlations for CLIP and SigLIP."""
    results = []

    def add_corr(scope, model, score_metric, eco_metric, rows, x_key, y_key, *, note):
        valid = [r for r in rows if r[x_key] is not None and r[y_key] is not None]
        if not valid:
            return
        xs = [float(r[x_key]) for r in valid]
        ys = [float(r[y_key]) for r in valid]
        row = {
            "scope": scope,
            "model": model,
            "vision_metric": score_metric,
            "ecosystem_metric": eco_metric,
            "n": len(valid),
            "spearman_rho": spearman_rho(xs, ys),
            "pearson_r": pearson_r(xs, ys),
            "same_sign_count": sum(1 for x, y in zip(xs, ys) if (x > 0 and y > 0) or (x < 0 and y < 0) or (x == 0 and y == 0)),
            "opposite_sign_count": sum(1 for x, y in zip(xs, ys) if (x > 0 and y < 0) or (x < 0 and y > 0)),
            "note": note,
        }
        results.append(row)

    for cohort_label, bundle in [("exploratory_n20", orig_bundle), ("confirmation_n10", conf_bundle), ("combined_n30", None)]:
        if cohort_label == "confirmation_n10" and bundle is None:
            continue
        if cohort_label == "combined_n30":
            if conf_bundle is None:
                continue
            runs = orig_bundle["runs"] + conf_bundle["runs"]
        else:
            runs = bundle["runs"]
        for m, scol in (("CLIP", "clip_mean20"), ("CLIP", "clip_endpoint_1000"), ("SigLIP", "siglip_mean20"), ("SigLIP", "siglip_endpoint_1000")):
            for ecol in ("endpoint_occupied", "mean_occupied_1_1000", "endpoint_inside_source", "endpoint_genome_shannon_bits"):
                add_corr(f"run_level_{cohort_label}", m, scol, ecol, runs, scol, ecol, note="One summary per run; conditions share matched seeds; descriptive association")

    # Matched-seed faster - fixed deltas
    orig_ff = [p for p in orig_bundle["paired"] if p["treatment"] == "faster" and p["reference"] == "fixed"]
    conf_ff = [p for p in conf_bundle["paired"] if p["treatment"] == "faster" and p["reference"] == "fixed"] if conf_bundle else []
    for pscope, prows in [("paired_ff_exploratory_n5", orig_ff), ("paired_ff_confirmation_n5", conf_ff), ("paired_ff_combined_n10", orig_ff + conf_ff)]:
        if not prows:
            continue
        for m, dcol in (("CLIP", "clip_mean20_diff"), ("CLIP", "clip_endpoint_diff"), ("SigLIP", "siglip_mean20_diff"), ("SigLIP", "siglip_endpoint_diff")):
            for ecol in ("occupied_diff_endpoint", "time_avg_occupied_1_1000_diff", "same_mask_inside_diff_endpoint", "genome_entropy_diff_endpoint"):
                add_corr(pscope, m, dcol, ecol, prows, dcol, ecol, note="Matched-seed faster minus fixed deltas")

    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--original-dir", type=Path, default=ROOT / "results/week14/food_movement_batch")
    parser.add_argument("--original-vision-dir", type=Path, default=ROOT / "results/week14/food_movement_followup/original_vision_scoring")
    parser.add_argument("--confirmation-dir", type=Path, default=ROOT / "results/week14/food_movement_followup/confirmation")
    parser.add_argument("--confirmation-vision-dir", type=Path, default=ROOT / "results/week14/food_movement_followup/confirmation_vision_scoring")
    parser.add_argument("--output-dir", type=Path, required=True, help="Fresh report directory; historical reports are preserved")
    args = parser.parse_args(argv)

    protocol = read_json(args.protocol.resolve())
    preflight = read_json(ROOT / "results/week14/food_movement_followup/preflight.json")
    out_dir = Path(os.path.abspath(args.output_dir))
    for source in (args.original_dir, args.confirmation_dir, args.original_vision_dir, args.confirmation_vision_dir):
        require(not out_dir.resolve().is_relative_to(source.resolve()), "Report output must be outside source evidence")
    out_dir.mkdir(parents=True, exist_ok=False)

    # Verify preflight count/size and the archived content digest, independent of mtimes.
    orig_tree_now = tree_digest(args.original_dir)
    require(
        orig_tree_now["files"] == preflight["original_tree_before"]["files"]
        and orig_tree_now["bytes"] == preflight["original_tree_before"]["bytes"],
        f"Original batch tree size/count changed! {orig_tree_now} != {preflight['original_tree_before']}",
    )
    # Archived content fingerprint remains valid after copies/checkouts change mtimes.
    archived = read_json(ROOT / "results/week14/food_movement_followup/report/followup_summary.json")
    require(orig_tree_now == archived['original_tree_verified_untouched'], "Original batch content fingerprint changed")

    orig_bundle = load_cohort_bundle("exploratory", args.original_dir, args.original_vision_dir)
    conf_bundle = load_cohort_bundle("confirmation", args.confirmation_dir, args.confirmation_vision_dir)

    orig_ff = [p for p in orig_bundle["paired"] if p["treatment"] == "faster" and p["reference"] == "fixed"]
    conf_ff = [p for p in conf_bundle["paired"] if p["treatment"] == "faster" and p["reference"] == "fixed"]

    write_csv(out_dir / "followup_per_seed_pairs.csv", orig_ff + conf_ff)
    write_csv(out_dir / "followup_all_runs_combined.csv", orig_bundle["runs"] + conf_bundle["runs"])
    write_csv(out_dir / "original_all_contrasts_clarified.csv", orig_bundle["paired"])

    corr_rows = compute_rank_agreements(orig_bundle, conf_bundle)
    write_csv(out_dir / "followup_correlations.csv", corr_rows)

    plot_exploratory_vs_confirmation(out_dir, orig_ff, conf_ff)
    plot_vision_vs_ecosystem(out_dir, orig_bundle, conf_bundle)

    # Cohort summaries (explicitly keeping exploratory and confirmation separate)
    def cohort_summary(pairs):
        return {
            "n_pairs": len(pairs),
            "occupied_diff_endpoint": {
                **summarize([p["occupied_diff_endpoint"] for p in pairs]),
                "signs": sign_counts([p["occupied_diff_endpoint"] for p in pairs]),
            },
            "time_avg_occupied_1_1000_diff": {
                **summarize([p["time_avg_occupied_1_1000_diff"] for p in pairs]),
                "signs": sign_counts([p["time_avg_occupied_1_1000_diff"] for p in pairs]),
            },
            "same_mask_inside_diff_endpoint": {
                **summarize([p["same_mask_inside_diff_endpoint"] for p in pairs]),
                "signs": sign_counts([p["same_mask_inside_diff_endpoint"] for p in pairs]),
            },
            "genome_entropy_diff_endpoint": {
                **summarize([p["genome_entropy_diff_endpoint"] for p in pairs]),
                "signs": sign_counts([p["genome_entropy_diff_endpoint"] for p in pairs]),
            },
            "clip_mean20_diff": {
                **summarize([p["clip_mean20_diff"] for p in pairs if p["clip_mean20_diff"] is not None]),
                "signs": sign_counts([p["clip_mean20_diff"] for p in pairs if p["clip_mean20_diff"] is not None]),
            },
            "siglip_mean20_diff": {
                **summarize([p["siglip_mean20_diff"] for p in pairs if p["siglip_mean20_diff"] is not None]),
                "signs": sign_counts([p["siglip_mean20_diff"] for p in pairs if p["siglip_mean20_diff"] is not None]),
            },
        }

    orig_sum = cohort_summary(orig_ff)
    conf_sum = cohort_summary(conf_ff)

    # Clarify all 4 contrasts from original batch (without altering historical report)
    orig_contrast_clarification = {}
    for contrast in (("slower", "fixed"), ("faster", "fixed"), ("slower_reverses", "fixed"), ("slower_reverses", "slower")):
        sub = [p for p in orig_bundle["paired"] if (p["treatment"], p["reference"]) == contrast]
        orig_contrast_clarification[f"{contrast[0]}_minus_{contrast[1]}"] = {
            "n_pairs": len(sub),
            "mean_occupied_diff": float(statistics.mean([p["occupied_diff_endpoint"] for p in sub])),
            "occupied_signs": sign_counts([p["occupied_diff_endpoint"] for p in sub]),
            "mean_same_mask_inside_diff": float(statistics.mean([p["same_mask_inside_diff_endpoint"] for p in sub])),
            "same_mask_food_signs_historically_labeled_Signs": sign_counts([p["same_mask_inside_diff_endpoint"] for p in sub]),
        }

    # Summarize within-run correlations descriptively across original runs
    def within_run_stats(runs, key):
        vals = [r[key] for r in runs if r[key] is not None]
        return {
            **summarize(vals),
            "positive_runs": sum(1 for v in vals if v > 0),
            "negative_runs": sum(1 for v in vals if v < 0),
        }

    within_run_descriptive = {
        "exploratory_n20": {
            "clip_vs_occupied_rho": within_run_stats(orig_bundle["runs"], "within_run_rho_clip_occupied"),
            "clip_vs_inside_source_rho": within_run_stats(orig_bundle["runs"], "within_run_rho_clip_inside_source"),
            "clip_vs_genome_entropy_rho": within_run_stats(orig_bundle["runs"], "within_run_rho_clip_genome_entropy"),
            "siglip_vs_occupied_rho": within_run_stats(orig_bundle["runs"], "within_run_rho_siglip_occupied"),
            "siglip_vs_inside_source_rho": within_run_stats(orig_bundle["runs"], "within_run_rho_siglip_inside_source"),
            "siglip_vs_genome_entropy_rho": within_run_stats(orig_bundle["runs"], "within_run_rho_siglip_genome_entropy"),
        },
        "confirmation_n10": {
            "clip_vs_occupied_rho": within_run_stats(conf_bundle["runs"], "within_run_rho_clip_occupied"),
            "clip_vs_inside_source_rho": within_run_stats(conf_bundle["runs"], "within_run_rho_clip_inside_source"),
            "clip_vs_genome_entropy_rho": within_run_stats(conf_bundle["runs"], "within_run_rho_clip_genome_entropy"),
            "siglip_vs_occupied_rho": within_run_stats(conf_bundle["runs"], "within_run_rho_siglip_occupied"),
            "siglip_vs_inside_source_rho": within_run_stats(conf_bundle["runs"], "within_run_rho_siglip_inside_source"),
            "siglip_vs_genome_entropy_rho": within_run_stats(conf_bundle["runs"], "within_run_rho_siglip_genome_entropy"),
        },
    }

    summary_json = {
        "original_tree_verified_untouched": orig_tree_now,
        "protocol": protocol,
        "exploratory_faster_minus_fixed": orig_sum,
        "confirmation_faster_minus_fixed": conf_sum,
        "original_all_contrasts_sign_clarification": orig_contrast_clarification,
        "within_run_descriptive_correlations": within_run_descriptive,
        "rank_and_sign_agreements": corr_rows,
    }
    save_json(out_dir / "followup_summary.json", summary_json)

    print(f"[followup-analysis] Wrote measurements and figures to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
