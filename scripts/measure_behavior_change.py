"""Issue #47, step 2: direct, image-free measurements of how much a Coralai world keeps changing.

Reads a food-movement batch (the layout scripts/run_food_movement_batch.py writes) and, for every run,
measures ongoing change straight from the simulation's own records; no CLIP, SigLIP or rendering:

  churn rate     every update, cells that became occupied + cells that became vacant, divided by the
                 occupied cells before the update (from the run's cell_events.csv). This catches
                 flicker that snapshot comparisons miss. Reported for the early and late half of the run.
  replacement    cells taken over by a different genome per occupied cell (late half).
  snapshot       fraction of cells whose occupied/empty status differs between consecutive saved
                 snapshots (every 50 updates) and between first and last: persistent change only.

Then it compares each condition with the fixed-food condition on matched seeds.

Pre-declared before looking at any batch data (also saved as protocol.json):
  primary outcome   late churn rate = mean over updates in the second half of the run
  comparison        each condition minus fixed, same seed, two-sided exact sign-flip test on the paired differences
  cohorts           run separately (exploratory vs confirmation); never pooled
  noise floor       the SD of the fixed condition's late churn across seeds; a difference means little
                    unless it clearly exceeds it
A measure that cannot separate worlds is a legitimate result; nothing here is tuned to find an effect.

Usage (fresh output directory required):
  python scripts/measure_behavior_change.py --batch-dir results/week14/food_movement_batch --output-dir <fresh dir>
"""

import argparse
import csv
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `python scripts/measure_behavior_change.py` finds the scripts package
from scripts.temporal_robustness import change_summary  # noqa: E402

PROTOCOL = {
    "primary_outcome": "late_churn_rate: mean over completed updates in the second half of the run of "
                       "(cells newly occupied + cells newly vacant) / occupied cells before the update",
    "comparison": "condition minus fixed on the same seed; two-sided exact sign-flip test of the paired differences",
    "cohorts": "analyzed separately, never pooled",
    "noise_floor": "SD across seeds of the fixed condition's late churn rate",
    "secondary_outcomes": ["early_churn_rate", "late_over_early", "late_replacement_rate",
                           "snapshot_late_change", "snapshot_changed_from_start"],
    "image_models_used": False,
}


def read_cell_events(path):
    """Read a run's cell_events.csv and check its bookkeeping before trusting it."""
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"No events in {path}")
    updates = [int(r["completed_update"]) for r in rows]
    if updates != list(range(1, len(rows) + 1)):
        raise ValueError(f"cell_events updates must run 1..N without gaps: {path}")
    replacement_columns = [c for c in rows[0] if c.endswith("_replacements")]
    events = {"update": np.array(updates),
              "before": np.array([int(r["occupied_before"]) for r in rows]),
              "after": np.array([int(r["occupied_after"]) for r in rows]),
              "gains": np.array([int(r["net_gains"]) for r in rows]),
              "losses": np.array([int(r["net_losses"]) for r in rows]),
              "replacements": np.array([sum(int(r[c]) for c in replacement_columns) for r in rows])}
    if not np.array_equal(events["after"] - events["before"], events["gains"] - events["losses"]):
        raise ValueError(f"occupied_after - occupied_before != net_gains - net_losses in {path}")
    if not np.array_equal(events["after"][:-1], events["before"][1:]):
        raise ValueError(f"occupied_after does not chain into the next occupied_before in {path}")
    return events


def churn_metrics(events):
    """Early/late churn and replacement rates, per occupied cell per update."""
    count = len(events["update"])
    if count < 4:
        raise ValueError("Need at least four updates")
    occupied = np.maximum(events["before"], 1)
    churn = (events["gains"] + events["losses"]) / occupied
    replacement = events["replacements"] / occupied
    half = count // 2
    early, late = float(churn[:half].mean()), float(churn[half:].mean())
    return {"early_churn_rate": early, "late_churn_rate": late,
            "late_over_early": late / early if early > 0 else None,
            "late_replacement_rate": float(replacement[half:].mean()),
            "mean_occupied_late": float(events["before"][half:].mean())}


def exact_sign_flip_p(differences):
    """Two-sided exact p for 'the paired differences are symmetric about zero' (n <= 20)."""
    d = np.asarray(differences, dtype=float)
    if not 2 <= len(d) <= 20 or not np.isfinite(d).all():
        raise ValueError("Need 2-20 finite paired differences")
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    observed = abs(d.mean())
    return float(np.mean(np.abs((signs * d).mean(axis=1)) >= observed - 1e-12))


def paired_comparison(values, condition, reference="fixed"):
    """values: {(condition, seed): number}. Pairs the same seed across the two conditions."""
    seeds = sorted(s for (c, s) in values if c == condition and (reference, s) in values)
    if len(seeds) < 2:
        return None
    diffs = np.array([values[(condition, s)] - values[(reference, s)] for s in seeds])
    reference_values = np.array([values[(reference, s)] for s in seeds])
    floor = float(reference_values.std(ddof=1))
    return {"condition": condition, "reference": reference, "n_pairs": len(seeds), "seeds": seeds,
            "paired_differences": diffs.tolist(), "mean_difference": float(diffs.mean()),
            "positive": int((diffs > 0).sum()), "negative": int((diffs < 0).sum()), "zero": int((diffs == 0).sum()),
            "exact_sign_flip_p": exact_sign_flip_p(diffs), "reference_mean": float(reference_values.mean()),
            "noise_floor_sd": floor, "difference_over_noise_floor": float(abs(diffs.mean()) / floor) if floor > 0 else None}


def load_frame(run_dir, update):
    path = Path(run_dir) / "frame_states" / f"update_{update:07d}"
    if path.with_suffix(".npz").exists():
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
            return np.asarray(archive["state"])
    import torch
    return torch.load(path.with_suffix(".pt"), weights_only=True, map_location="cpu").numpy()


def snapshot_metrics(run_dir):
    """Occupancy (genome channel >= 0) change between consecutive saved snapshots."""
    names = sorted(p.name for p in (Path(run_dir) / "frame_states").glob("update_*") if p.suffix in (".npz", ".pt"))
    updates = sorted({int(re.search(r"update_(\d+)", n).group(1)) for n in names})
    if len(updates) < 3:
        raise ValueError(f"Need at least three snapshots in {run_dir}")
    summary = change_summary([load_frame(run_dir, u)[0, 13] >= 0 for u in updates])
    return {"snapshot_late_change": summary["late_change"], "snapshot_changed_from_start": summary["changed_from_start"],
            "snapshot_ongoing_change": summary["ongoing_change"], "snapshots": len(updates)}


def analyze_batch(batch_dir, include_snapshots=True, reference="fixed"):
    batch_dir = Path(batch_dir)
    manifest = json.loads((batch_dir / "batch_manifest.json").read_text())
    rows, events_by_run, missing = [], {}, []
    for entry in manifest["planned_runs"]:
        condition, seed = entry["condition"], int(entry["seed"])
        run_dir = batch_dir / "runs" / condition / f"seed_{seed}" / "run"
        events_path = run_dir / "cell_events.csv"
        if not events_path.is_file():
            missing.append({"run_id": entry["run_id"], "reason": "cell_events.csv not found"})
            continue
        events = read_cell_events(events_path)
        row = {"run_id": entry["run_id"], "condition": condition, "seed": seed, **churn_metrics(events)}
        if include_snapshots:
            try:
                row.update(snapshot_metrics(run_dir))
            except (FileNotFoundError, ValueError) as error:
                missing.append({"run_id": entry["run_id"], "reason": f"snapshots: {error}"})
        rows.append(row)
        events_by_run[(condition, seed)] = events
    if not rows:
        raise ValueError(f"No runs with cell_events.csv under {batch_dir}")
    lengths = {len(e["update"]) for e in events_by_run.values()}
    if len(lengths) != 1:
        raise ValueError(f"Runs have different lengths: {sorted(lengths)}")
    conditions = sorted({r["condition"] for r in rows} - {reference})
    outcomes = ["late_churn_rate", "early_churn_rate", "late_replacement_rate", "snapshot_late_change", "snapshot_changed_from_start"]
    paired = []
    for outcome in outcomes:
        values = {(r["condition"], r["seed"]): r[outcome] for r in rows if outcome in r}
        for condition in conditions:
            result = paired_comparison(values, condition, reference)
            if result:
                paired.append({"outcome": outcome, "primary": outcome == "late_churn_rate", **result})
    return {"batch_dir": str(batch_dir), "n_runs": len(rows), "missing_or_skipped": missing, "per_run": rows, "paired": paired,
            "protocol": PROTOCOL}, events_by_run


def plot_churn(events_by_run, path, window=25):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    colors, labelled = {}, set()
    for (condition, seed), events in sorted(events_by_run.items()):
        rate = (events["gains"] + events["losses"]) / np.maximum(events["before"], 1)
        width = min(window, len(rate))
        smooth = np.convolve(rate, np.ones(width) / width, mode="valid")
        color = colors.setdefault(condition, f"C{len(colors)}")
        axis.plot(events["update"][width - 1:], smooth, color=color, alpha=0.4, linewidth=1,
                  label=None if condition in labelled else condition)
        labelled.add(condition)
    axis.set(xlabel="Completed update", ylabel=f"Churn rate ({window}-update average)\nnewly occupied + newly vacant, per occupied cell",
             title="How much the world keeps changing, one line per run")
    axis.legend()
    axis.grid(alpha=0.25)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--skip-snapshots", action="store_true", help="use cell_events.csv only (no state files needed)")
    parser.add_argument("--reference", default="fixed")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "protocol.json").write_text(json.dumps(PROTOCOL, indent=2) + "\n")  # written before any analysis
    result, events = analyze_batch(args.batch_dir, include_snapshots=not args.skip_snapshots, reference=args.reference)
    (args.output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    columns = ["run_id", "condition", "seed", "early_churn_rate", "late_churn_rate", "late_over_early", "late_replacement_rate",
               "mean_occupied_late", "snapshot_late_change", "snapshot_changed_from_start", "snapshot_ongoing_change", "snapshots"]
    with (args.output_dir / "per_run_measures.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["per_run"])
    with (args.output_dir / "paired_summary.csv").open("w", newline="") as stream:
        fields = ["outcome", "primary", "condition", "reference", "n_pairs", "mean_difference", "positive", "negative", "zero",
                  "exact_sign_flip_p", "reference_mean", "noise_floor_sd", "difference_over_noise_floor"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(result["paired"])
    try:
        plot_churn(events, args.output_dir / "churn_over_time.png")
    except ImportError:
        print("matplotlib not available; figure skipped")
    for row in result["paired"]:
        if not row["primary"]:
            continue
        ratio = row["difference_over_noise_floor"]
        ratio_text = "zero noise floor" if ratio is None else f"{ratio:.2f}x the noise floor"
        print(f"{row['condition']} - {row['reference']}: late churn difference {row['mean_difference']:+.5f} "
              f"(signs +{row['positive']}/-{row['negative']}/0:{row['zero']}), exact p={row['exact_sign_flip_p']:.4f}, {ratio_text}")
    if result["missing_or_skipped"]:
        print("Skipped:", json.dumps(result["missing_or_skipped"]))


if __name__ == "__main__":
    main()
