# Food movement, confirmation and rendering

Run commands from the repository root. Historical evidence is read-only. Use a **fresh output directory** for each reproduction; the commands below are instructions for future work, not a request to launch another experiment.

## Findings

We tested how food movement changes occupied-cell counts and genome entropy, whether the exploratory effect repeats on fresh seeds, and whether genome display relabeling changes image scores at a fixed saved state. These are supporting experiments; development continues.

The exploratory cohort used four conditions × seeds 1101–1105 (20 runs). Confirmation used fixed/faster × fresh seeds 1106–1110 (10 runs), with **final occupied cells, faster minus fixed**, declared primary before execution. All differences below are faster minus fixed; signs refer to the named outcome.

| Outcome | Exploratory mean; signs + / − / 0 (5 pairs) | Confirmation mean; signs + / − / 0 (5 fresh pairs) |
| --- | ---: | ---: |
| Final occupied cells (primary) | +1,979.6; 5 / 0 / 0 | +590.8; 4 / 1 / 0 |
| Time-averaged occupied cells (updates 1–1000) | +623.1; 5 / 0 / 0 | +470.1; 4 / 1 / 0 |
| Final same-mask food overlap (cells) | +1,179.0; 5 / 0 / 0 | +1,304.0; 5 / 0 / 0 |
| Final genome Shannon entropy (bits) | −0.319; 0 / 5 / 0 | −0.098; 2 / 3 / 0 |

**Higher same-mask food overlap repeated in all 10 seed pairs.** The occupied-cell increase partially repeated, with a smaller fresh-seed mean. Confirmation differences were +363, +491, +2,746, −689 and +43 cells for seeds 1106–1110. The exploratory increase was about 11.1% of fixed-food mean occupancy. Genome entropy changes were mixed in confirmation. The historical original report's ambiguous “Signs” column meant food-overlap signs; current JSON summaries distinguish those from occupancy signs explicitly.

![Matched-seed occupancy, overlap and entropy differences; exploratory and confirmation cohorts remain separate](../results/week14/food_movement_followup/report/exploratory_vs_confirmation.png)

The exact image-scoring prompt was **“branching colonies”**. CLIP cosine and SigLIP raw logits have separate scales. Twenty snapshots per run (completed updates 50–1000) are repeated observations, summarized within runs before matched-seed comparisons.

| Historical rotation-rendered run-mean score | Exploratory faster−fixed mean; agreement with occupancy sign | Confirmation faster−fixed mean; agreement with occupancy sign |
| --- | ---: | ---: |
| CLIP cosine | −0.00237320; 0/5 | −0.000186646; 3/5 |
| SigLIP logit | +0.00111156; 2/5 | −0.166879; 0/5 |

The exploratory SigLIP mean is close to zero because positive and negative pair differences cancel. **“Branching colonies” is a morphology target: disagreement with population counts alone is not scoring failure.** [All seed pairs](../results/week14/food_movement_followup/report/followup_per_seed_pairs.csv) and [descriptive correlations](../results/week14/food_movement_followup/report/followup_correlations.csv) retain the detail.

### Rendering sensitivity

Historical scoring displays **energy/infrastructure/rotation**, not genome ID. All 600 historical scoring PNGs reproduced exactly, and all 3,000 genome-relabeling controls left those inputs unchanged. The separate **genome-based screenshot renderer** changed scores and condition rankings at fixed ecosystem state:

| Model / cohort | Mean absolute change in 20-frame run mean | Faster/fixed reversals vs screenshot baseline | Largest paired-gap change |
| --- | ---: | ---: | ---: |
| CLIP / exploratory | 0.002807 cosine | 4/25 | 0.002559 cosine |
| CLIP / confirmation | 0.001337 cosine | 8/25 | 0.006535 cosine |
| SigLIP / exploratory | 0.3065 logits | 4/25 | 0.9188 logits |
| SigLIP / confirmation | 0.4397 logits | 7/25 | 0.6967 logits |

Each **25 is five matched seed pairs under five mappings**, not 25 independent pairs. Reversals require both gaps to exceed numerical near-tie thresholds (CLIP 1e−6; SigLIP 1e−4); these are not significance or perceptual-importance cutoffs. For confirmation CLIP, the median absolute paired-gap change / historical absolute gap was 1.38, excluding historical near-ties. [Every seed/mapping gap](../results/week14/rendering_sensitivity/faster_fixed_pairs.csv) and [all-condition rank changes](../results/week14/rendering_sensitivity/condition_rank_changes.csv) include magnitudes and flags.

![Rendering effects and paired-gap changes, labeled by model and cohort](../results/week14/rendering_sensitivity/sensitivity.png)

All 600 screenshot baselines matched their saved pixels. Historical score reproduction differed by at most 2.24e−7 CLIP / 1.91e−6 SigLIP; all 420 unchanged-image repeats were exact. The [representative gallery](../results/week14/rendering_sensitivity/representative_gallery.png) was chosen before scoring, with no examples selected for extreme changes.

### Interpretation and limitations

The historical follow-up report's suggestion that the SigLIP/entropy correlation directly reflected genome-color diversity is **superseded**: genome ID is absent from that scoring input. Screenshot sensitivity is a direct rendering intervention, while the cause of the historical correlation remains unresolved. Keep the rotation renderer for comparable ASAL measurements; a separate rendering comparison is justified before substituting genome screenshots or changing an optimization input. Invariance to genome IDs does not by itself validate morphology sensitivity.

Five seeds per cohort, one morphology prompt, finite horizons, and five display mappings limit inference. The intervention combines ID assignment with per-frame normalization and does not establish sensitivity to all colors or renderers. Occupancy, genome entropy and image scores do not establish locomotion, adaptation, behavioral diversity or stronger survival claims. CPU atomic ordering can prevent bitwise trajectory reproduction; trail checkpoint restore omits reserves and is rejected.

Next development goals are broader food/growth/persistence questions (continue [open #36](https://github.com/brevelesgamboa/coralai-asal-4880/issues/36)), temporal ASAL discovery with direct behavioral measurements, a labeled simulation atlas, and a reproducible demonstration/report. None requires repeating these completed batches without a specific reason.

## Archived evidence and protocol

The original reports are archived **in place**, preserving paths, data and fingerprints: [exploratory report](../results/week14/food_movement_batch/report/report.md), [follow-up report](../results/week14/food_movement_followup/report/followup_report.md), [confirmation report](../results/week14/food_movement_followup/confirmation/report/report.md), and [rendering report](../results/week14/rendering_sensitivity/report.md). Use this guide for the current interpretation; the follow-up's direct genome-color explanation is superseded above. CSV/JSON and figures remain reproducibility evidence. Raw runs/checkpoints stay local and must be restored alongside these records for full saved-state validation; they are not included in Git.

| Cohort / study | Settings and detailed evidence |
| --- | --- |
| Exploratory: 20 runs, seeds 1101–1105, four conditions | [Batch protocol](../configs/food_movement_batch/batch_protocol.json), [manifest](../results/week14/food_movement_batch/batch_manifest.json), [measurements/report](../results/week14/food_movement_batch/report/) |
| Confirmation: 10 runs, seeds 1106–1110, fixed/faster | [Frozen primary/secondary outcomes and scoring protocol](../results/week14/food_movement_followup/protocol.json), [preflight](../results/week14/food_movement_followup/preflight.json), [confirmation manifest](../results/week14/food_movement_followup/confirmation/batch_manifest.json), [paired results](../results/week14/food_movement_followup/report/followup_per_seed_pairs.csv) |
| Rendering sensitivity: the same 600 scored states | [Protocol/model/source hashes](../results/week14/rendering_sensitivity/protocol.json), [mappings](../results/week14/rendering_sensitivity/mappings.json), [frame hashes](../results/week14/rendering_sensitivity/frames.json), [validation](../results/week14/rendering_sensitivity/validation.json) |

All simulations used a 400×400 grid, 1,000 completed updates, captures/checkpoints every 50 including update 0, spread initialization, trail environment parameter 4, trail width 4, capacity 20, injection 0.02, infrastructure decay/defense 0, radiation interval 50, cleanup interval 100, genome cap 1000, and log interval 10. Execution was serial, headless, Taichi/Torch CPU with OMP/MKL/TI thread limits 1. The controller and all non-treatment settings are frozen in the manifests and source fingerprints.

| Food condition | Shift interval (updates) | Shift size (+y cells) | Reversal |
| --- | ---: | ---: | --- |
| fixed | 0 | 2 (unused) | none |
| slower | 250 | 2 | none |
| faster | 125 | 2 | none |
| slower_reverses | 250 | 2 | negative shifts after completed update 500 |

Occupancy means `state[0,13] >= 0`. Genome Shannon entropy is the distribution of living genome IDs, in bits; resource entropies use floor bins of width 1 over the whole grid. State and reserve masks use `(x,y)`. Image arrays transpose to `(row=y,column=x)`. Same-mask overlap evaluates both conditions in the **treatment's mask at the same completed update**, not their two different masks. Captures occur after the full update; the legacy `step_log.csv.step` corresponds to `completed_update = step + 1`. Radiation/cleanup retain their historical loop-index schedule. Matching seeds fixes initialization/settings; pre-shift bitwise equality is measured, not assumed (CPU atomic ordering can differ).

## Rendering and scoring

[scripts/coralai_rendering.py](../scripts/coralai_rendering.py) names the active saved-state displays. Future scoring metadata records their channels, normalization, quantization, orientation, dimensions and source hash. Existing artifacts retain their original metadata.

| Path | RGB channels | Normalization / dimensions |
| --- | --- | --- |
| `energy_infrastructure_rotation_max_v1` (historical 600-frame scoring) | 0 / 1 / 12: energy / infrastructure / rotation | Per channel `p/(max(p)+float32(1e-8))`; clip ×255 and truncate to uint8; 400×400 → RGB 224×224 LANCZOS, no overlays |
| `energy_infrastructure_genome_minmax_v1` (headless screenshots) | 0 / 1 / 13: energy / infrastructure / genome ID | Per-frame, per-channel min/max; constant plane zero; same uint8 truncation/orientation; native 400×400, then 224×224 LANCZOS only when scored |
| Legacy pilot [substrates/coralai.py](../substrates/coralai.py) | Energy/10, infrastructure/10, occupied mask ×0.25 | Fixed clipped scales, rounded uint8, 224×224 NEAREST; distinct from both Week 14 paths |

Both current RGB paths normalize across the full spatial plane including empty cells. Genome relabelings use copied display planes only, preserve negative IDs, and reuse each mapping within a cohort/seed across all conditions/times. The mapping union includes living IDs from updates 0–1000. This is a scalar blue intensity, not a categorical palette: per-frame extrema can change an ID's intensity over time. LANCZOS can spread blue differences into neighboring empty image pixels; raw empty pixels and red/green channels remain unchanged.

The prompt is exactly **`branching colonies`**, with no template. CLIP uses `openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, normalized cosine (`-ASAL target loss`); SigLIP uses `google/siglip-base-patch16-224@7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed`, raw `logits_per_image[:,0]` without sigmoid. CLIP loads RGB float32 /255 with its existing normalization; SigLIP uses the pinned slow processor (224 bicubic, rescale /255, mean/std 0.5), CPU float32 eager attention and text padding to 64. Keep these score scales separate. Average 20 snapshots at completed updates 50–1000 within each run; compare matched seeds, not independent frames.

Use [score_food_movement_followup_vision.py](../scripts/score_food_movement_followup_vision.py) for pinned two-model scoring. It checks cached weight hashes against the frozen protocol. Defaults use `../coralai-atlas-validation/.venv/bin/python` and its `.cache/atlas-hf` CLIP cache, plus `.cache/venv-siglip/bin/python` and `.cache/hf-siglip` here; override paths explicitly when moving machines. Workers run offline. The older `score_food_movement_batch_vision.py` remains a compatibility entry point for optional single-model/occupancy runs and records unavailable models as skipped; it is not the pinned evidence pipeline. No new dependencies were added during cleanup.

## Reproduce analysis from saved evidence

```bash
.venv/bin/python scripts/analyze_food_movement_batch.py \
  --batch-dir results/week14/food_movement_batch --output-dir .cache/reproduction/exploratory_report
.venv/bin/python scripts/analyze_food_movement_followup.py \
  --output-dir .cache/reproduction/followup_report
.venv/bin/python scripts/analyze_rendering_sensitivity.py \
  --input-dir results/week14/rendering_sensitivity --output-dir .cache/reproduction/rendering_analysis
```

Choose new paths on subsequent invocations. The combined analyzer reads both saved cohorts and scoring directories by default; use its `--original-dir`, `--confirmation-dir` and corresponding `--*-vision-dir` flags for reproduced inputs. Analysis regenerates CSV/JSON and figures; the current interpretation lives in this guide. Markdown summaries are no longer regenerated. Post-hoc rendering analysis validates saved execution records against the frozen protocol/mappings/frame hashes and records subsequent source changes without treating analysis as rescoring.

## Reproduce scoring or simulations only when requested

Check `df -h .` before execution; allow about 0.244 GB per simulation (~4.9 GB for 20, ~2.4 GB for 10), plus reports/caches. Do not delete evidence to make space. Existing cached dependencies are preferred; recorded versions are in each batch's `requirements-used.txt` and [CPU requirements](../configs/food_movement_requirements.txt).

```bash
# Score saved states into a new directory, preserving prompt/models/preprocessing.
.venv/bin/python scripts/score_food_movement_followup_vision.py \
  --batch-dir results/week14/food_movement_batch --output-dir .cache/reproduction/exploratory_scores
.venv/bin/python scripts/score_food_movement_followup_vision.py \
  --batch-dir results/week14/food_movement_followup/confirmation --output-dir .cache/reproduction/confirmation_scores

# Rendering intervention: streams images; creates protocol before inference.
env MPLBACKEND=Agg OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python \
  scripts/score_rendering_sensitivity.py run --output-dir .cache/reproduction/rendering
.venv/bin/python scripts/analyze_rendering_sensitivity.py --input-dir .cache/reproduction/rendering --output-dir .cache/reproduction/rendering_analysis

# Future simulation reproductions, serial/headless CPU (not needed for analysis).
env -u DISPLAY -u WAYLAND_DISPLAY MPLBACKEND=Agg .venv/bin/python scripts/run_food_movement_batch.py \
  --output-dir .cache/reproduction/exploratory

env -u DISPLAY -u WAYLAND_DISPLAY MPLBACKEND=Agg .venv/bin/python scripts/run_food_movement_batch.py \
  --output-dir .cache/reproduction/confirmation --conditions fixed faster --seeds 1106 1107 1108 1109 1110
```

`--resume --output-dir <batch>` inherits the saved conditions, seeds, and recording schedule, skips verified completed runs, and archives interrupted attempts before restarting them from update 0. Add `--retry-failed` to retry failed runs; otherwise preserve them. Resume refuses changed simulator source/Python/package fingerprints or conditions; it retains initial provenance, dependency records, and patches. Trail **checkpoint restore** is unsupported because checkpoints omit food reserves; batch resume restarts a run rather than restoring its checkpoint. Scoring always refuses collisions, including with the deprecated `--force`. Analysis CLIs require a fresh output directory. Required session records follow [AGENTS.md](../external/coralai/AGENTS.md).

## Checks without simulations or model inference

```bash
env MPLBACKEND=Agg .venv/bin/python -m unittest \
  tests.test_food_movement_safety tests.test_rendering_sensitivity \
  tests.test_food_presentation tests.test_food_movement \
  tests.test_food_movement_batch.FoodMovementBatchTests.test_protocol_400_preflight_and_non_treatment_lock \
  tests.test_food_movement_batch.FoodMovementBatchTests.test_mask_outline_matches_rgb_and_occupancy_orientation \
  tests.test_food_movement_followup.FollowupTests.test_correlations_and_sign_counts \
  tests.test_food_movement_followup.FollowupTests.test_rank_agreements_keeps_clip_and_siglip_separate \
  tests.test_food_movement_followup.FollowupTests.test_tree_digest_detects_any_modification
```

Other batch/follow-up integration tests launch small simulations. CLIP device tests run separately in the CLIP environment (`python -m unittest tests.test_clip_devices`); they mock inference.

## Legacy pilot contract and validation

The [default config](../configs/coralai_pilot.default.json), [config schema](../schemas/coralai_pilot_config.schema.json), [result schema](../schemas/coralai_pilot_result.schema.json), and [format-only example](../examples/coralai_pilot_result.json) are authoritative for the older pilot interface. All fields are required and unknown fields rejected. Simulation fields select seed, shape, steps, environment, hardware, physics and recording; `evaluation` carries prompt/bin width and `output.root` selects a fresh run destination. Patch-specific defaults remain in the runner/schema, not duplicated here.

Each pilot `result.json` records effective config, success/failure, completed steps, relative artifact paths, provenance, optional CLIP/entropy evaluation, and structured errors. The runner saves a final checkpoint even when the interval is zero; evaluation starts null and runs separately. The [pilot validator](../scripts/validate_coralai_pilot.py) checks metadata, checkpoint presence without unpickling controllers, finite 14-channel states/integer IDs, completed-update/log alignment, exact rendered pixels, and entropy within 1e-9. `--baseline <result.json> --parameter <name>` rejects unrelated setting changes (except output.root), validates both runs, compares entropy/stored CLIP loss and provenance. Negative candidate-minus-baseline target loss means improved prompt alignment. These checks do not rerun simulations or CLIP. Legacy validation requires `jsonschema==4.23.0` in addition to Torch/NumPy/Pillow; the minimal batch environment does not include it. Preserve older checkpoint labels where loop-index timing differs.

```bash
.venv/bin/python scripts/validate_coralai_contract.py config configs/coralai_pilot.default.json
.venv/bin/python scripts/validate_coralai_contract.py result examples/coralai_pilot_result.json
# In an existing environment with jsonschema and Torch:
python -m unittest tests.test_coralai_contract tests.test_coralai_pilot_validation
# Replace RUN_ID and use a new output file:
.venv/bin/python scripts/validate_coralai_pilot.py data/raw/pilot/RUN_ID/result.json \
  --output .cache/reproduction/pilot_validation.json
```

Saved-file rendering/entropy tools are [substrates/coralai.py](../substrates/coralai.py), [score_entropy.py](../scripts/score_entropy.py), and [compare_entropy.py](../scripts/compare_entropy.py); [score_coralai.py](../scripts/score_coralai.py) requires the CLIP environment. See the preserved [Week 8 validation evidence](../results/week8/validation/README.md) for historical inputs and reports. For a future candidate comparison keep seed, horizon, grid, hardware, prompt and entropy bins fixed and change only the declared parameter.
