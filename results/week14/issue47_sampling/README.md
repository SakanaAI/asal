# Issue 47, step 1: how repeatable is the temporal-novelty score?

Input: the saved CLIP embeddings from `results/week12/issue37_novelty_multiseed` (45 distinct worlds x 3 seeds, 10 frames each). No simulation or model inference was run.
Reproduce: `python scripts/analyze_novelty_sampling.py --results-dir results/week12/issue37_novelty_multiseed --output-dir <fresh dir>`.

- A numpy copy of ASAL's open-endedness loss reproduces all 202 stored scores (largest difference 2.7e-7), so these numbers can be trusted.
- Every seed shifts all worlds together (SD about 0.0037). The search compares worlds on the same seeds, so that shift is removed before everything below.
- After that, worlds do differ (permutation p = 0.004), but only by about 0.0008 (SD), against about 0.0016 of run-to-run noise for one world on one seed. Reliability of a 3-seed world mean is 0.41: roughly 60% of the spread between world means is noise. The same worlds ranked on two different seeds agree weakly (rank r about 0.3; see `seed_agreement.png`).
- If worlds did not differ at all, the best of 45 would still beat a reference world by about 0.0021 on average (95th percentile 0.0037) purely by luck. The #37 search's selection-score gain over the hand-made world was 0.0021, the same size.
- Frame sampling matters. The world signal comes from the early frames: the last half of the frames, or the last 3, carry no repeatable world signal (reliability 0). Adjacent frames look almost identical to CLIP (median cosine 0.991), so what happens late in a run is nearly invisible to this score.
- A variant that averages similarity to all earlier frames (instead of the maximum) is more repeatable (0.55) and ranks worlds similarly (rank r 0.92). Repeatability is not validity: this only says the score is steadier, not that it measures "keeps changing". Step 2 (a direct change measurement and controls) addresses validity.

Limits: one search (45 worlds, 3 seeds, 48x48 grid, 200 updates, occupancy-only view), reliability from a variance split with few seeds, no direct behavioral measurement yet.
