# Food-Movement Batch Comparison Report

- **Batch Directory**: `/home/sparky/Documents/School/CS 4880/coralai-food-movement-batch/results/week14/food_movement_followup/confirmation`
- **Source Revision**: `a70cfe6ccf6b46754b8bcd4978653d656da10550` (dirty=True)
- **Resolution / Horizon**: `400x400` grid, `1000` completed updates, captures & checkpoints every `50` updates
- **Completion**: `10 / 10` runs completed cleanly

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
| `fixed` | `5/5` | 23868.0 | 14340.0 | 3139.2 | 42.61% | 3.292 |
| `faster` | `5/5` | 24458.8 | 14145.1 | 3020.8 | 41.00% | 3.194 |

### Paired Comparisons (Matched Seeds, Same Reference Food Mask at Endpoint)

| Comparison | Pairs | Mean Occupied-Cell Delta | Mean Same-Mask Inside Delta | Mean Same-Mask Frac Delta | Occupied-Cell Signs (+ / - / 0) | Same-Mask Food-Overlap Signs (+ / - / 0) |
| --- | --- | --- | --- | --- | --- | --- |
| `faster_minus_fixed` | `5` | +590.8 | +1304.0 | +17.70% | 4 / 1 / 0 | 5 / 0 / 0 |

## Entropy Methodology

- Reuses `scripts/score_entropy.py` (`bin_width = 1.0`).
- `genome_shannon_bits`: Shannon entropy across living cells only (`channel 13 >= 0`).
- `energy_binned_entropy_bits` (`channel 0`) and `infrastructure_binned_entropy_bits` (`channel 1`): fixed-width floor binning (`floor(value / 1.0)`) over all `H x W` grid cells.

## Figures & Machine-Readable Artifacts

- `trajectories.png`: Living cells, cells inside current reserve, and occupied fraction of current reserve (all seeds + condition means).
- `paired_and_entropy.png`: Paired same-mask deltas vs `fixed`, endpoint pair differences, and genome/energy/infra entropy trajectories.
- `matched_updates_comparison.png` & `matched_updates_occupancy.png`: Side-by-side RGB and occupancy views for seed `1106` across updates `[0, 250, 500, 750, 1000]`.
- `endpoint_gallery.png`: Full grid covering every planned `(condition, seed)` run at the final update (with labeled placeholders for any failed/missing runs).
- CSVs: `per_update_measurements.csv`, `snapshot_measurements.csv`, `run_summary.csv`, `paired_summary.csv`.

## Optional Image Alignment (CLIP / SigLIP — Separate From Ecosystem Measurements)

> Higher CLIP/SigLIP alignment scores or visually appealing patterns reflect prompt/image similarity only; they do **not** demonstrate biological adaptation, food tracking, or survival.

- Not run during this simulation batch (`--score-vision` omitted; missing vision model caches never block simulations).
