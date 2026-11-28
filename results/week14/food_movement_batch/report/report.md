# Food-Movement Batch Comparison Report

- **Batch Directory**: `/home/sparky/Documents/School/CS 4880/coralai-food-movement-batch/results/week14/food_movement_batch`
- **Source Revision**: `a70cfe6ccf6b46754b8bcd4978653d656da10550` (dirty=True)
- **Resolution / Horizon**: `400x400` grid, `1000` completed updates, captures & checkpoints every `50` updates
- **Completion**: `20 / 20` runs completed cleanly

## Missing or Failed Runs

None — all planned runs verified completed.

## Alignment, Food-Mask & Historical Offset Checks

- `resource_wraps`: `0` (non-wrapping reserve bounds `[18, 382]`)
- Initial state & reserve equality across completed conditions per seed: `True`
- `step_log.csv` timing offset verified: every row's `population` matches `resource_metrics.csv` at `completed_update = logged_step + 1` (0 mismatches across all completed runs).
- Note on seed reproducibility: matching seeds fix initialization/environment/configuration; pre-shift bitwise equality is explicitly recorded per seed in `alignment_checks.json` rather than assumed.

### Per-Condition Ecosystem Summary (Endpoint)

| Condition | Completed | Mean Alive | SD Alive | Mean Inside Food | Mean Occupied Fraction | Mean Genome Entropy (bits) |
| --- | --- | --- | --- | --- | --- | --- |
| `fixed` | `5/5` | 17829.4 | 12658.1 | 2766.0 | 37.55% | 3.136 |
| `slower` | `5/5` | 18232.6 | 12986.5 | 2701.8 | 36.67% | 3.095 |
| `faster` | `5/5` | 19809.0 | 12080.3 | 2452.0 | 33.28% | 2.817 |
| `slower_reverses` | `5/5` | 17727.4 | 12937.5 | 2619.8 | 35.56% | 3.151 |

### Paired Comparisons (Matched Seeds, Same Reference Food Mask at Endpoint)

| Comparison | Pairs | Mean Alive Delta | Mean Same-Mask Inside Delta | Mean Same-Mask Frac Delta | Signs (+ / - / 0) |
| --- | --- | --- | --- | --- | --- |
| `slower_minus_fixed` | `5` | +403.2 | +1065.0 | +14.46% | 4 / 1 / 0 |
| `faster_minus_fixed` | `5` | +1979.6 | +1179.0 | +16.00% | 5 / 0 / 0 |
| `slower_reverses_minus_fixed` | `5` | -102.0 | -146.2 | -1.98% | 1 / 4 / 0 |
| `slower_reverses_minus_slower` | `5` | -505.2 | +160.4 | +2.18% | 4 / 1 / 0 |

## Entropy Methodology

- Reuses `scripts/score_entropy.py` (`bin_width = 1.0`).
- `genome_shannon_bits`: Shannon entropy across living cells only (`channel 13 >= 0`).
- `energy_binned_entropy_bits` (`channel 0`) and `infrastructure_binned_entropy_bits` (`channel 1`): fixed-width floor binning (`floor(value / 1.0)`) over all `H x W` grid cells.

## Figures & Machine-Readable Artifacts

- `trajectories.png`: Living cells, cells inside current reserve, and occupied fraction of current reserve (all seeds + condition means).
- `paired_and_entropy.png`: Paired same-mask deltas vs `fixed`, endpoint pair differences, and genome/energy/infra entropy trajectories.
- `matched_updates_comparison.png` & `matched_updates_occupancy.png`: Side-by-side RGB and occupancy views for seed `1101` across updates `[0, 250, 500, 750, 1000]`.
- `endpoint_gallery.png`: Full grid covering every planned `(condition, seed)` run at the final update (with labeled placeholders for any failed/missing runs).
- CSVs: `per_update_measurements.csv`, `snapshot_measurements.csv`, `run_summary.csv`, `paired_summary.csv`.

## Optional Image Alignment (CLIP / SigLIP — Separate From Ecosystem Measurements)

> Higher CLIP/SigLIP alignment scores or visually appealing patterns reflect prompt/image similarity only; they do **not** demonstrate biological adaptation, food tracking, or survival.

- Not run during this simulation batch (`--score-vision` omitted; missing vision model caches never block simulations).
