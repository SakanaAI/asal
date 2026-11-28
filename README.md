# Coralai + ASAL

CSC 4880 work on Coralai ecosystems and ASAL image scoring. The food-movement batch, fresh-seed confirmation, and saved-state rendering study are completed supporting experiments; development continues.

- Start with the [combined analysis, essential figures and reproduction guide](docs/food_movement_batch.md).
- [Archived experimental evidence](docs/food_movement_batch.md#archived-evidence-and-protocol) retains original reports, CSV/JSON, configurations and fingerprints.

Use the existing `.venv` for CPU simulation/analysis. CLIP and SigLIP use separate pinned environments and cached weights; see the guide. Raw run directories stay local; manifests, summaries, and figures record their provenance. Never overwrite historical evidence when reproducing results.

The current historical scoring view is energy/infrastructure/**rotation**. Genome-colored headless screenshots are a different representation. “Branching colonies” is a morphology target; occupancy and genome entropy are separate ecosystem measurements.

Upstream: [ASAL](https://github.com/SakanaAI/asal), [Coralai](https://github.com/aidanbx/coralai), and the preserved [ASAL attribution/setup](docs/ASAL_UPSTREAM_README.md). Repository instructions and required records are in [AGENTS.md](external/coralai/AGENTS.md) and [logs](external/coralai/logs/). The [optional feeding-cycle study](optional/feeding_cycles/README.md) has its own scope.
