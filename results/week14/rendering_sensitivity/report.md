# Coralai rendering sensitivity experiment

## Observations

No new simulations were run. All 600 saved scored frames (30 runs, updates 50–1000) were evaluated under seven rendering references by each model: 8,400 scores plus 420 unchanged-image repeat scores.

**Renderer distinction:** the historical scoring pipeline uses energy/infrastructure/**rotation** (channels 0/1/12, max normalization). The original screenshots use energy/infrastructure/**genome ID** (0/1/13, min–max normalization). Therefore genome-display relabeling cannot directly affect the historical scoring input. All 3,000 historical rendering invariance checks passed. The intervention below measures sensitivity of the screenshot renderer, not a genome palette in the historical pipeline.

All 600 reproduced screenshot baselines matched their original pixels exactly. All 600 historical scoring PNGs matched the saved image hashes. Each permutation preserved occupied locations, negative identifiers, empty-cell pixels, energy/infrastructure channels and spatial geometry at 400×400. The saved state arrays and both historical result trees remained unchanged.

The genome display is a single blue intensity channel, not a categorical RGB palette. The same ID bijection is reused within each cohort/seed across conditions and all snapshots, including update 0 in the mapping union. Original per-frame min–max normalization is retained; changing the set of mapped IDs present can change its extrema. A fixed mapping need not give an ID a fixed intensity across time. The unchanged 224×224 LANCZOS preprocessing can mix blue changes into adjacent empty pixels; red/green remain unchanged.

| Model | Historical score max absolute reproduction difference (600 frames) | Unchanged repeat max difference (210 scores) |
| --- | ---: | ---: |
| CLIP | 2.23517418e-07 | 0 |
| SIGLIP | 1.90734863e-06 | 0 |

CLIP retains cosine alignment units; SigLIP retains raw logit units. The prompt is exactly **“branching colonies”**, with no template. Pinned revisions, model/processor hashes, environments and preprocessing are in `protocol.json` and the execution records.

### Screenshot-renderer relabeling effects

Each row summarizes run × mapping effects: 20 exploratory or 10 confirmation runs, each under five mappings. These are descriptive repeated interventions, not independent simulation replicates. MAE below is the mean absolute change in the 20-frame **run mean**; frame changes can cancel in that mean.

| Model | Cohort | Signed run-mean change | Run-mean MAE | Run-mean absolute change range | Mean absolute frame change | Maximum absolute frame change | Mean SD across five mappings within run |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| CLIP | exploratory | -0.00192285 | 0.00280677 | 1.35452e-05–0.0145163 | 0.00428066 | 0.0286926 | 0.00205315 |
| CLIP | confirmation | +9.61813e-05 | 0.00133653 | 9.81688e-05–0.00764251 | 0.00247486 | 0.0283228 | 0.0014574 |
| SIGLIP | exploratory | -0.0431236 | 0.306485 | 0.0112965–0.940149 | 0.670441 | 4.04069 | 0.299188 |
| SIGLIP | confirmation | -0.213561 | 0.439683 | 0.0286201–1.38659 | 0.630994 | 5.42342 | 0.347638 |

### Faster minus fixed rankings

The historical reference and the screenshot baseline are separate renderer comparisons. P0–P4 then isolate relabeling within the screenshot renderer. Values below are means of five matched-seed run-mean differences. Each set of 25 comparisons is five matched seed pairs × five mappings, not 25 independent replicates. Every seed and mapping is retained in `faster_fixed_pairs.csv`.

| Model | Cohort | Historical rotation | Screenshot baseline | P0 | P1 | P2 | P3 | P4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CLIP | exploratory | -0.00237322 | +0.00107566 | +0.000757226 | +0.000588527 | +6.02871e-05 | +0.000237244 | +0.00131049 |
| CLIP | confirmation | -0.000186646 | +1.49041e-05 | +0.000211304 | +0.00135342 | +0.00115603 | +0.00032565 | -0.00047012 |
| SIGLIP | exploratory | +0.00111149 | -0.0443879 | -0.185243 | -0.00849452 | +0.075158 | +0.0367416 | +0.130307 |
| SIGLIP | confirmation | -0.166879 | -0.369583 | -0.362025 | -0.463754 | -0.439417 | -0.410119 | -0.296417 |

| Model | Cohort | Faster/fixed reversals vs screenshot baseline / 25 | Numerical near-ties / 25 | Maximum change in paired gap | Median absolute gap change / historical absolute gap |
| --- | --- | ---: | ---: | ---: | ---: |
| CLIP | exploratory | 4 | 0 | 0.00255914 | 0.468× |
| CLIP | confirmation | 8 | 0 | 0.00653468 | 1.38× |
| SIGLIP | exploratory | 4 | 0 | 0.918776 | 0.397× |
| SIGLIP | confirmation | 7 | 0 | 0.696702 | 0.582× |

A reversal is counted only when both paired gaps exceed the frozen numerical near-tie tolerance (CLIP 1e-6, SigLIP 1e-4), enlarged if unchanged repeats require it. These thresholds distinguish numerical near-ties; they are not significance or perceptual-importance cutoffs. The ratio compares the pure relabeling-induced paired-gap change with the previously saved rotation-rendered gap; historical gaps within tolerance are excluded. It does not attribute that original gap to genome colors.

All within-seed condition comparisons, including slower and slower_reverses in the exploratory cohort, appear in `condition_rank_changes.csv` with both gap magnitudes and near-tie flags. `condition_rankings.csv` records cohort mean rankings; `per_seed_mapping.csv` and `summary.json` expose seed and permutation variability.

| Model | Cohort | All condition-pair reversals / comparisons | Near-ties | Smaller absolute gap in a reversal (min–max) |
| --- | --- | ---: | ---: | --- |
| CLIP | exploratory | 27 / 150 | 1 | 2.34395e-05–0.0012666 |
| CLIP | confirmation | 8 / 25 | 0 | 0.000105783–0.00115949 |
| SIGLIP | exploratory | 32 / 150 | 0 | 0.0102281–0.287807 |
| SIGLIP | confirmation | 7 / 25 | 0 | 0.015543–0.16336 |

## Interpretation

The intervention measures a display dependence at fixed ecosystem state. It provides a direct test of sensitivity to the screenshot renderer’s genome-derived blue channel. The historical rotation-based scoring/entropy correlation cannot be explained by direct genome-ID display coloring in that pipeline, because that channel is absent. The earlier follow-up’s suggestion of a direct genome-color explanation is unsupported by its actual input channels; its historical report is preserved. Rotation, morphology, occupancy, energy and infrastructure may covary with entropy; this experiment does not identify which relationship produced the correlation.

Keep the historical renderer and objective fixed when extending comparable ASAL measurements. A separate, explicitly labeled renderer comparison is justified before treating genome-colored screenshots as interchangeable scoring inputs or using them in optimization. The measured screenshot representation is sensitive to arbitrary genome-ID assignment and its per-frame normalization. A morphology-oriented rendering with an explicit physical scale would be a separate future comparison, not a correction silently applied to these scores.

**“Branching colonies” is a morphology target.** Disagreement with population counts alone does not demonstrate scoring failure. Neither scoring changes nor invariance establish adaptation, locomotion or biological behavioral diversity.

## Limitations and reproduction

Five deterministic mappings, ten cohort/seed groups and this one prompt/renderer pair do not establish sensitivity to all colors or renderers. ID reassignment and its effect on per-frame normalization are jointly tested, not decomposed. The 20 snapshots per run are repeated observations; the two cohorts are kept separate, and conditions sharing a seed are matched. No independent-frame inference or new simulation sweep was performed. Finite model/batching differences are quantified by reproduction and repeat controls.

Only the predetermined eight-state gallery is retained; no examples were selected for extreme scores. Most images were streamed. `frames.json` links every score to source-state/screenshot hashes and rendering pixel hashes; `mappings.json` contains every ID assignment.

```bash
cd "/home/sparky/Documents/School/CS 4880/coralai-food-movement-batch"
env -u DISPLAY -u WAYLAND_DISPLAY PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=.cache/matplotlib MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u scripts/score_rendering_sensitivity.py run --output-dir results/week14/rendering_sensitivity_reproduction
env PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=.cache/matplotlib MPLBACKEND=Agg .venv/bin/python scripts/analyze_rendering_sensitivity.py --output-dir results/week14/rendering_sensitivity_reproduction
```

Choose a fresh output directory. The scoring command uses the recorded existing local model environments/caches, with offline workers; no dependencies or weights are downloaded. Analysis may be regenerated in its own experiment directory. Source simulation and previous scoring directories are read-only.
