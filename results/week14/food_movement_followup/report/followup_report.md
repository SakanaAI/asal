# Food-Movement Follow-Up Report: Image Scoring & Fresh-Seed Confirmation

- **Status**: Supporting experimental follow-up only (no project-completion claim).
- **Original exploratory batch (`1101..1105`)**: Verified byte-for-byte untouched (`2736` files, `4792717950` bytes, SHA-256 `d2e4fac1d3f01da3...`).
- **Fresh confirmation batch (`1106..1110`)**: `fixed` vs `faster`, `400x400`, `1,000` completed updates (`10/10` runs verified).
- **Frozen primary outcome**: Endpoint occupied-cell difference (`genome >= 0`) at completed update `1,000`, `faster minus fixed`.
- **Terminology scope**: Results measure cell occupancy counts, same-mask food reserve overlap, and genome-ID Shannon entropy (`ch 13 >= 0`); they do **not** directly establish organism locomotion, individual adaptation, or behavioral diversity.

## 1. Historical Report Label Clarification (Untouched Original vs New Tables)

In the historical report (`results/week14/food_movement_batch/report/report.md`, preserved untouched), the rightmost column titled **`Signs (+ / - / 0)`** reported **same-mask food-overlap signs** (`same_mask_inside_diff_endpoint`), rather than occupied-cell signs (`occupied_diff_endpoint`). All newly generated reports separate both sign counts explicitly:

| Original Contrast (`1101..1105`) | Mean Occupied Delta | Occupied Signs (+ / - / 0) | Mean Same-Mask Food Delta | Same-Mask Food Signs (+ / - / 0) *(historical "Signs")* |
| --- | ---: | :---: | ---: | :---: |
| `slower_minus_fixed` | +403.2 | `3 / 2 / 0` | +1065.0 | `4 / 1 / 0` |
| `faster_minus_fixed` | +1979.6 | `5 / 0 / 0` | +1179.0 | `5 / 0 / 0` |
| `slower_reverses_minus_fixed` | -102.0 | `3 / 2 / 0` | -146.2 | `1 / 4 / 0` |
| `slower_reverses_minus_slower` | -505.2 | `0 / 5 / 0` | +160.4 | `4 / 1 / 0` |

## 2. Exploratory (`1101..1105`) vs Fresh Confirmation (`1106..1110`): `faster minus fixed`

The exploratory and confirmation cohorts are reported strictly separately:

| Cohort | Pairs | Primary Δ Occupied (Mean ± SD) | Occupied Signs (+ / - / 0) | Δ Time-Avg Occupied (`1..1000`) | Δ Same-Mask Food Overlap | Same-Mask Signs (+ / - / 0) | Δ Genome Shannon Entropy (bits) | Entropy Signs (+ / - / 0) |
| --- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: |
| Exploratory (`1101..1105`) | 5 | +1979.6 ± 1234.7 | `5 / 0 / 0` | +623.1 | +1179.0 | `5 / 0 / 0` | -0.319 | `0 / 5 / 0` |
| Confirmation (`1106..1110`) | 5 | +590.8 ± 1288.9 | `4 / 1 / 0` | +470.1 | +1304.0 | `5 / 0 / 0` | -0.098 | `2 / 3 / 0` |

### Per-Seed Fresh Confirmation Pairs (`1106..1110`, plus Exploratory Reference `1101..1105`)

| Cohort | Seed | Fixed Occ (1000) | Faster Occ (1000) | Δ Occupied (Primary) | Δ Time-Avg Occ (`1..1000`) | Δ Same-Mask Food | Δ Genome Entropy (bits) | Δ CLIP mean20 | Δ SigLIP mean20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exploratory` | `1101` | 35935 | 37463 | +1528 | +639.6 | +2081 | -0.036 | -0.00038 | +0.8195 |
| `exploratory` | `1102` | 25398 | 26774 | +1376 | +1096.9 | +514 | -0.260 | -0.00044 | +0.5605 |
| `exploratory` | `1103` | 11889 | 14589 | +2700 | +965.7 | +2083 | -0.455 | -0.00547 | -0.8850 |
| `exploratory` | `1104` | 11555 | 12128 | +573 | +251.5 | +244 | -0.068 | -0.00319 | -0.2628 |
| `exploratory` | `1105` | 4370 | 8091 | +3721 | +161.7 | +973 | -0.778 | -0.00239 | -0.2267 |
| `confirmation` | `1106` | 11268 | 11631 | +363 | +125.7 | +746 | -0.164 | +0.00088 | -0.1432 |
| `confirmation` | `1107` | 21235 | 21726 | +491 | +198.3 | +212 | -0.063 | -0.00060 | -0.3411 |
| `confirmation` | `1108` | 19161 | 21907 | +2746 | +1361.7 | +2250 | -0.450 | +0.00110 | -0.7151 |
| `confirmation` | `1109` | 19075 | 18386 | -689 | -175.3 | +362 | +0.142 | -0.00158 | +0.6605 |
| `confirmation` | `1110` | 48601 | 48644 | +43 | +840.2 | +2950 | +0.045 | -0.00073 | -0.2955 |

**Repeatability Summary (Confirmation Seeds `1106..1110`)**: Final occupied-cell count under `faster` food exceeded `fixed` in **4 / 5** fresh pairs (mean `+590.8` cells, vs exploratory `5 / 5`, mean `+1979.6`). Genome Shannon entropy decreased under `faster` in **3 / 5** fresh pairs (mean `-0.098` bits, vs exploratory `5 / 5`, mean `-0.319` bits).

## 3. Image Scoring (`"branching colonies"`, Updates `50..1000`, RGB `224x224` LANCZOS Without Overlays)

- **CLIP**: `openai/clip-vit-base-patch32` (`3d74acf9`), score = `-asal_target_loss` (cosine alignment, higher = closer). Units are NOT comparable to SigLIP.
- **SigLIP**: `google/siglip-base-patch16-224` (`7fd15f06`), score = raw `logits_per_image[:, 0]` (CPU `float32`, eager attention, `use_fast=False`, padding `max_length=64`).
- **Statistical unit discipline**: The 20 sampled frames per run (`50..1000`) are autocorrelated timepoints from one simulation trajectory and are NOT treated as independent replicates; within-run correlations below are descriptive only, while run-level (`mean20`) and matched-seed comparisons treat each simulation run/seed pair as one observation.

### Descriptive Within-Run Temporal Associations (Spearman rho over `u=50..1000`, median `[min, max]` across runs)

| Cohort (runs) | Model | rho vs `occupied_cells` | rho vs `occupied_inside_source` | rho vs `genome_shannon_bits` |
| --- | --- | --- | --- | --- |
| `exploratory_n20` (n=20) | CLIP | -0.244 [-0.589, +0.961] | -0.160 [-0.706, +0.971] | -0.769 [-0.983, +0.568] |
| `exploratory_n20` (n=20) | SigLIP | -0.015 [-0.872, +0.561] | -0.024 [-0.850, +0.955] | -0.119 [-0.958, +0.884] |
| `confirmation_n10` (n=10) | CLIP | -0.151 [-0.487, +0.423] | +0.536 [-0.366, +0.952] | -0.763 [-0.952, +0.316] |
| `confirmation_n10` (n=10) | SigLIP | -0.145 [-0.871, +0.483] | +0.313 [-0.728, +0.923] | -0.414 [-0.937, +0.719] |

### Independent Run-Level & Matched-Seed Rank Agreement (`followup_correlations.csv`)

| Scope | Model | Vision Metric | Ecosystem Metric | n | Spearman rho | Pearson r | Same / Opp Signs |
| --- | --- | --- | --- | ---: | ---: | ---: | :---: |
| `run_level_exploratory_n20` | CLIP | `clip_mean20` | `endpoint_occupied` | 20 | -0.129 | -0.317 | n/a |
| `run_level_exploratory_n20` | CLIP | `clip_mean20` | `endpoint_genome_shannon_bits` | 20 | -0.495 | -0.617 | n/a |
| `run_level_exploratory_n20` | SigLIP | `siglip_mean20` | `endpoint_occupied` | 20 | +0.501 | +0.709 | n/a |
| `run_level_exploratory_n20` | SigLIP | `siglip_mean20` | `endpoint_genome_shannon_bits` | 20 | +0.675 | +0.745 | n/a |
| `run_level_confirmation_n10` | CLIP | `clip_mean20` | `endpoint_occupied` | 10 | -0.479 | -0.918 | n/a |
| `run_level_confirmation_n10` | CLIP | `clip_mean20` | `endpoint_genome_shannon_bits` | 10 | -0.006 | +0.614 | n/a |
| `run_level_confirmation_n10` | SigLIP | `siglip_mean20` | `endpoint_occupied` | 10 | -0.515 | -0.605 | n/a |
| `run_level_confirmation_n10` | SigLIP | `siglip_mean20` | `endpoint_genome_shannon_bits` | 10 | +0.976 | +0.935 | n/a |
| `run_level_combined_n30` | CLIP | `clip_mean20` | `endpoint_occupied` | 30 | -0.378 | -0.512 | n/a |
| `run_level_combined_n30` | CLIP | `clip_mean20` | `endpoint_genome_shannon_bits` | 30 | -0.323 | -0.155 | n/a |
| `run_level_combined_n30` | SigLIP | `siglip_mean20` | `endpoint_occupied` | 30 | +0.295 | +0.301 | n/a |
| `run_level_combined_n30` | SigLIP | `siglip_mean20` | `endpoint_genome_shannon_bits` | 30 | +0.763 | +0.775 | n/a |
| `paired_ff_exploratory_n5` | CLIP | `clip_mean20_diff` | `occupied_diff_endpoint` | 5 | -0.100 | -0.303 | 0 / 5 |
| `paired_ff_exploratory_n5` | CLIP | `clip_mean20_diff` | `same_mask_inside_diff_endpoint` | 5 | -0.100 | -0.206 | 0 / 5 |
| `paired_ff_exploratory_n5` | CLIP | `clip_mean20_diff` | `genome_entropy_diff_endpoint` | 5 | +0.500 | +0.346 | 5 / 0 |
| `paired_ff_exploratory_n5` | SigLIP | `siglip_mean20_diff` | `occupied_diff_endpoint` | 5 | -0.100 | -0.404 | 2 / 3 |
| `paired_ff_exploratory_n5` | SigLIP | `siglip_mean20_diff` | `same_mask_inside_diff_endpoint` | 5 | -0.100 | -0.059 | 2 / 3 |
| `paired_ff_exploratory_n5` | SigLIP | `siglip_mean20_diff` | `genome_entropy_diff_endpoint` | 5 | +0.500 | +0.502 | 3 / 2 |
| `paired_ff_confirmation_n5` | CLIP | `clip_mean20_diff` | `occupied_diff_endpoint` | 5 | +0.900 | +0.790 | 3 / 2 |
| `paired_ff_confirmation_n5` | CLIP | `clip_mean20_diff` | `same_mask_inside_diff_endpoint` | 5 | +0.200 | +0.267 | 2 / 3 |
| `paired_ff_confirmation_n5` | CLIP | `clip_mean20_diff` | `genome_entropy_diff_endpoint` | 5 | -1.000 | -0.914 | 1 / 4 |
| `paired_ff_confirmation_n5` | SigLIP | `siglip_mean20_diff` | `occupied_diff_endpoint` | 5 | -0.900 | -0.824 | 0 / 5 |
| `paired_ff_confirmation_n5` | SigLIP | `siglip_mean20_diff` | `same_mask_inside_diff_endpoint` | 5 | -0.200 | -0.536 | 1 / 4 |
| `paired_ff_confirmation_n5` | SigLIP | `siglip_mean20_diff` | `genome_entropy_diff_endpoint` | 5 | +0.700 | +0.790 | 4 / 1 |
| `paired_ff_combined_n10` | CLIP | `clip_mean20_diff` | `occupied_diff_endpoint` | 10 | -0.018 | -0.247 | 3 / 7 |
| `paired_ff_combined_n10` | CLIP | `clip_mean20_diff` | `same_mask_inside_diff_endpoint` | 10 | +0.176 | +0.037 | 2 / 8 |
| `paired_ff_combined_n10` | CLIP | `clip_mean20_diff` | `genome_entropy_diff_endpoint` | 10 | +0.103 | +0.233 | 6 / 4 |
| `paired_ff_combined_n10` | SigLIP | `siglip_mean20_diff` | `occupied_diff_endpoint` | 10 | -0.285 | -0.406 | 2 / 8 |
| `paired_ff_combined_n10` | SigLIP | `siglip_mean20_diff` | `same_mask_inside_diff_endpoint` | 10 | -0.285 | -0.294 | 3 / 7 |
| `paired_ff_combined_n10` | SigLIP | `siglip_mean20_diff` | `genome_entropy_diff_endpoint` | 10 | +0.430 | +0.479 | 7 / 3 |

### Image-Score Ranking vs Ecosystem Measurement Agreement

- **CLIP and SigLIP do not reliably rank simulations or matched-seed shifts by occupancy or food overlap**: Across `n=30` runs, `clip_mean20` correlates *negatively* with `endpoint_occupied` (`rho = -0.378`, `r = -0.512`) and agrees in sign with `faster - fixed` occupied-cell delta in only `3 / 10` pairs (`0 / 5` exploratory). `siglip_mean20` flips sign between exploratory (`rho = +0.501`, `n=20`) and confirmation (`rho = -0.515`, `n=10`) vs `endpoint_occupied`, and matches the `faster - fixed` occupied delta sign in only `2 / 10` pairs (`0 / 5` confirmation).
- **Divergence between models**: Within matched-seed `faster - fixed` shifts, CLIP and SigLIP frequently point in opposite directions (e.g., exploratory `1101/1102` and confirmation `1106/1108/1109`), reflecting distinct pretraining objectives and image preprocessors on separate unit scales.
- **Consistent positive association is with genome Shannon entropy in SigLIP**: Across runs, `siglip_mean20` correlates positively with `endpoint_genome_shannon_bits` (`rho = +0.675` exploratory, `+0.976` confirmation, `+0.763` combined `n=30`; vs CLIP `-0.323` combined), consistent with SigLIP scoring multi-genotype RGB color diversity higher than near-monoculture high-population runs (e.g., seed `1110`), rather than scoring population size or reserve overlap.

## 4. Next Useful Development Questions

1. **Causal decomposition of higher occupancy under faster shifts**: Does `faster` yield higher occupancy mainly because moving reserves prevent local steady-state saturation and expose fresh unoccupied cells to colonization (`resource_metrics` / `cell_events` birth-death rates), or because mobile edges retain higher net energy efficiency?
2. **Seed-level heterogeneity (`min` vs `max` seed variance)**: Total `endpoint_occupied` varies ~8x across seeds (`~4,370` to `~48,644`), far larger than the treatment shift; inspect initial genome pools / early takeover events (`u=0..100`) to see what makes low-occupancy seeds collapse or high-occupancy seeds saturate.
3. **Controller/behavioral assays**: Add direct spatial autocorrelation or lineage-resolved colonization-direction measurements if investigating motion or habitat-tracking claims rather than relying on aggregate occupancy counts or prompt alignment.

## 5. Reproduction Commands & Artifacts

```bash
cd "/home/sparky/Documents/School/CS 4880/coralai-food-movement-batch"

# 1. Score original 20-run batch frames separately (read-only on results/week14/food_movement_batch)
env -u DISPLAY -u WAYLAND_DISPLAY .venv/bin/python -u scripts/score_food_movement_followup_vision.py \
  --batch-dir results/week14/food_movement_batch \
  --output-dir results/week14/food_movement_followup/original_vision_scoring

# 2. Run fresh 10-run confirmation batch (seeds 1106..1110, fixed vs faster)
env -u DISPLAY -u WAYLAND_DISPLAY MPLBACKEND=Agg .venv/bin/python -u scripts/run_food_movement_batch.py \
  --output-dir results/week14/food_movement_followup/confirmation \
  --conditions fixed faster --seeds 1106 1107 1108 1109 1110

# 3. Score confirmation frames separately
env -u DISPLAY -u WAYLAND_DISPLAY .venv/bin/python -u scripts/score_food_movement_followup_vision.py \
  --batch-dir results/week14/food_movement_followup/confirmation \
  --output-dir results/week14/food_movement_followup/confirmation_vision_scoring

# 4. Regenerate combined follow-up report & plots
env -u DISPLAY -u WAYLAND_DISPLAY MPLBACKEND=Agg .venv/bin/python scripts/analyze_food_movement_followup.py
```

- Follow-up figures: `exploratory_vs_confirmation.png`, `vision_vs_ecosystem.png`
- Follow-up tables: `followup_per_seed_pairs.csv`, `followup_all_runs_combined.csv`, `original_all_contrasts_clarified.csv`, `followup_correlations.csv`, `followup_summary.json`
