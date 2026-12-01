"""Issue #47, step 1: how much of the temporal-novelty score is the world, and how much is noise?

Reads the saved CLIP embeddings from an issue-37 multi-seed search directory
(no simulation, jax, torch or model inference; numpy only) and asks:

  * Does a numpy copy of ASAL's open-endedness loss reproduce every stored score?
  * After removing the shift every seed gives all worlds, how much do worlds really differ,
    compared with run-to-run noise? ("reliability" = share of the spread in 3-seed world
    means that is real world difference rather than noise)
  * How does that change if fewer or later frames are sampled?
  * Do other scores computed from the same embeddings separate worlds more repeatably?

Reliability measures repeatability, NOT validity: a repeatable score can still measure the
wrong thing. Validity needs a direct measure of change (issue #47 step 2).

Usage (fresh output directory required):
  python scripts/analyze_novelty_sampling.py \
      --results-dir results/week12/issue37_novelty_multiseed --output-dir results/week14/issue47_sampling
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

LOSS_TOLERANCE = 1e-5   # float32 embeddings vs the stored float32 jax loss


def oe_loss(z):
    """ASAL open-endedness loss: mean over frames of the largest similarity to an EARLIER frame.

    Lower = more novel. The first frame has no earlier frame (contributes 0), so the score is
    bounded above by (T-1)/T and almost all of its value is that constant.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2 or len(z) < 2:
        raise ValueError("Need a (frames, dims) array with at least two frames")
    return float(np.tril(z @ z.T, -1).max(axis=1).mean())


def mean_similarity_to_all_earlier(z):
    kernel = np.asarray(z, dtype=np.float64) @ np.asarray(z, dtype=np.float64).T
    return float(np.mean([kernel[i, :i].mean() for i in range(1, len(kernel))]))


def mean_consecutive_similarity(z):
    z = np.asarray(z, dtype=np.float64)
    return float(np.mean([z[i] @ z[i + 1] for i in range(len(z) - 1)]))


def first_last_similarity(z):
    z = np.asarray(z, dtype=np.float64)
    return float(z[0] @ z[-1])


def spearman(a, b):
    ranks = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def reliability(losses):
    """Split a (worlds x seeds) score table into real world differences vs noise.

    Every world is run on the same seeds, so a seed shifts all worlds together; that shared shift
    is removed first (the search compares worlds on the same seeds, so it cancels there too).
    """
    table = np.asarray(losses, dtype=np.float64)
    if table.ndim != 2 or table.shape[0] < 3 or table.shape[1] < 2 or not np.isfinite(table).all():
        raise ValueError("Need a finite (worlds >= 3, seeds >= 2) table")
    worlds, seeds = table.shape
    seed_means = table.mean(axis=0)
    centered = table - seed_means
    world_means = centered.mean(axis=1)
    noise_var = ((centered - world_means[:, None]) ** 2).sum() / ((worlds - 1) * (seeds - 1))
    total_var = world_means.var(ddof=1)
    true_var = max(total_var - noise_var / seeds, 0.0)
    return {"reliability": float(true_var / total_var) if total_var > 0 else 0.0,
            "world_sd": float(np.sqrt(true_var)), "run_noise_sd": float(np.sqrt(noise_var)),
            "seed_effect_sd": float(seed_means.std(ddof=1)),
            "seed_pair_rank_r": float(np.mean([spearman(table[:, a], table[:, b]) for a, b in combinations(range(seeds), 2)])),
            "world_means_after_seed_removed": world_means.tolist()}


def world_effect_p_value(losses, draws=5000, seed=0):
    """Permutation test: is the spread of world means bigger than shuffled-noise would give?"""
    table = np.asarray(losses, dtype=np.float64)
    centered = table - table.mean(axis=0)
    observed = centered.mean(axis=1).var(ddof=1)
    rng = np.random.default_rng(seed)
    hits = sum(np.stack([rng.permutation(centered[:, s]) for s in range(table.shape[1])], axis=1).mean(axis=1).var(ddof=1) >= observed
               for _ in range(draws))
    return float((hits + 1) / (draws + 1))


def best_of_n_by_noise(run_noise_sd, n_worlds, n_seeds, draws=5000, seed=0):
    """If worlds did NOT differ at all, how far would the best of n worlds beat a reference world by luck?"""
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(draws):
        means = rng.normal(0.0, run_noise_sd, size=(n_worlds, n_seeds)).mean(axis=1)
        gaps.append(means[0] - means.min())
    return {"mean_gap": float(np.mean(gaps)), "p95_gap": float(np.percentile(gaps, 95))}


FRAME_SAMPLES = {
    "all frames": lambda z: oe_loss(z),
    "every other frame": lambda z: oe_loss(z[1::2]),
    "first half of frames": lambda z: oe_loss(z[: len(z) // 2]),
    "last half of frames": lambda z: oe_loss(z[len(z) // 2:]),
    "drop first frame": lambda z: oe_loss(z[1:]),
    "last 3 frames": lambda z: oe_loss(z[-3:]),
}
OTHER_SCORES = {
    "ASAL (max similarity to an earlier frame)": oe_loss,
    "mean similarity to ALL earlier frames": mean_similarity_to_all_earlier,
    "mean consecutive-frame similarity": mean_consecutive_similarity,
    "first-vs-last frame similarity": first_last_similarity,
}


def load_runs(results_dir):
    """Return (world keys, embeddings array [worlds, seeds, frames, dims], seeds), de-duplicating identical worlds,
    and check the numpy loss against every stored loss_oe."""
    results_dir = Path(results_dir)
    settings = json.loads((results_dir / "search_settings.json").read_text())
    seeds = settings["search_seeds"]
    with (results_dir / "candidates.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    keys, runs = [], []
    for row in rows:
        key = (int(row["shift_interval"]), int(row["shift_cells"]))
        if key in keys:
            continue
        base = results_dir / "candidates" / row["id"]
        runs.append(np.stack([np.load(base / "embeddings.npy")] + [np.load(base / f"seed_{s}" / "embeddings.npy") for s in seeds[1:]]).astype(np.float64))
        keys.append(key)
    checked, worst = 0, 0.0
    for scores_path in results_dir.rglob("scores.json"):
        stored = json.loads(scores_path.read_text())
        embeddings_path = scores_path.parent / "embeddings.npy"
        if "loss_oe" in stored and embeddings_path.is_file():
            worst = max(worst, abs(oe_loss(np.load(embeddings_path)) - stored["loss_oe"]))
            checked += 1
    if checked == 0 or worst > LOSS_TOLERANCE:
        raise ValueError(f"numpy loss does not reproduce the stored scores (checked {checked}, worst error {worst:.3g})")
    return keys, np.stack(runs), seeds, {"runs_checked": checked, "max_abs_error": worst, "tolerance": LOSS_TOLERANCE}


def score_table(embeddings, function):
    return np.array([[function(embeddings[w, s]) for s in range(embeddings.shape[1])] for w in range(embeddings.shape[0])])


def compare_scores(embeddings, definitions, reference_means=None):
    summary, reference = {}, reference_means
    for name, function in definitions.items():
        table = score_table(embeddings, function)
        result = reliability(table)
        means = table.mean(axis=1)
        reference = means if reference is None else reference
        result.pop("world_means_after_seed_removed")
        result["rank_r_vs_asal_all_frames"] = spearman(means, reference)
        summary[name] = result
    return summary, reference


def analyze(results_dir):
    keys, embeddings, seeds, validation = load_runs(results_dir)
    base = score_table(embeddings, oe_loss)
    base_result = reliability(base)
    sampling, reference = compare_scores(embeddings, FRAME_SAMPLES, base.mean(axis=1))
    others, _ = compare_scores(embeddings, OTHER_SCORES, reference)
    adjacent = np.array([embeddings[w, s, i] @ embeddings[w, s, i + 1] for w in range(len(keys)) for s in range(len(seeds))
                         for i in range(embeddings.shape[2] - 1)])
    selection = json.loads((Path(results_dir) / "selection.json").read_text())
    return {
        "validation_of_numpy_score": validation, "n_unique_worlds": len(keys), "seeds": seeds,
        "frames_per_run": int(embeddings.shape[2]),
        "asal_all_frames": {k: v for k, v in base_result.items() if k != "world_means_after_seed_removed"},
        "world_effect_permutation_p": world_effect_p_value(base),
        "luck_only_best_of_n": best_of_n_by_noise(base_result["run_noise_sd"], len(keys), len(seeds)),
        "observed_search_selection_gain": selection["selection_loss_improvement_vs_hand"],
        "adjacent_frame_cosine": {"min": float(adjacent.min()), "median": float(np.median(adjacent)), "max": float(adjacent.max())},
        "frame_sampling": sampling, "alternative_scores": others,
        "caveat": "Reliability measures repeatability, not whether the score measures 'keeps changing'.",
    }, base, keys


def save_figure(base_table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    centered = base_table - base_table.mean(axis=0)
    figure, axis = plt.subplots(figsize=(5, 5), constrained_layout=True)
    axis.scatter(centered[:, 0], centered[:, 1], s=18)
    limit = float(np.abs(centered[:, :2]).max()) * 1.1
    axis.plot([-limit, limit], [-limit, limit], color="gray", linestyle="--", linewidth=1)
    axis.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="Novelty score, seed A (shared seed shift removed)",
             ylabel="Novelty score, seed B (shared seed shift removed)",
             title=f"Same {len(base_table)} worlds on two seeds\nrank agreement r = {spearman(base_table[:, 0], base_table[:, 1]):.2f}")
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    summary, base, _ = analyze(args.results_dir)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output_dir / "scores_compared.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "score", "reliability", "world_sd", "run_noise_sd", "seed_pair_rank_r", "rank_r_vs_asal_all_frames"])
        for group in ("frame_sampling", "alternative_scores"):
            for name, row in summary[group].items():
                writer.writerow([group, name, *[round(row[k], 6) for k in ("reliability", "world_sd", "run_noise_sd", "seed_pair_rank_r", "rank_r_vs_asal_all_frames")]])
    try:
        save_figure(base, args.output_dir / "seed_agreement.png")
    except ImportError:
        print("matplotlib not available; figure skipped")
    print(json.dumps({k: summary[k] for k in ("n_unique_worlds", "asal_all_frames", "world_effect_permutation_p", "luck_only_best_of_n")}, indent=2))


if __name__ == "__main__":
    main()
