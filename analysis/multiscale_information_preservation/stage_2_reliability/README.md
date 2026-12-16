# Temporal-subset reliability

Stage 2A is the same-60 methodological feasibility reproduction, formal
Category C. The source implements distributed and chronological subsets,
independent nuisance fits and baselines, and voxelwise and regional Rest,
Movie and reconfiguration comparisons. The published configuration is a
scientific parameter snapshot. Exact replay requires the original local
Stage 2 module and checksum evidence, supplied through
`HBN_HISTORICAL_STAGE2` and `HBN_PROJECT_ROOT`.

Stage 2B completed on the nonoverlapping 389 development participants,
with prespecified comparisons and bootstrap intervals. See the
[aggregate summary](results/stage_2b.json) and [original contrast table](results/multiscale_reliability_confirmation_v01/9868863/primary_reliability_contrasts.tsv). This is within-session split-half
reliability, not test–retest reliability or an independent holdout. It uses
the Stage 5B selection artifacts, alternating 12-frame temporal blocks and
independent subset nuisance fits. The final reporting resume corrected
tie-aware weighted-rank bootstrap and full-mask reference coordinates.
The implementation requires authorized local Stage 5A/5B results and
receipts, including the original selection and prediction artifacts,
plus the immutable cohort and subset provenance. The original representative
inputs and checkpoints are private. The atlas orientation audit's historical
regional limitations remain documented.

## Exact confirmation replay

Stage 2B verifies the original Stage 5B source bytes and recorded source hash before reproducing the historical selection. The public Stage 5 directory provides [frozen Stage 5A/5B source files](../stage_5_condition_information/scripts/frozen_sources/) for use in a separate authorized replay tree. Their original file layout matters because the scripts resolve dependencies from their own location. Place the frozen source files at `analysis/multiscale_information_preservation/stage_5_condition_information/scripts/` inside that tree. Place the associated Stage 2A source and the frozen study inputs and outputs at their historical relative paths. Set `HBN_FROZEN_STAGE5_DIR` to that Stage 5 script directory if invoking the public Stage 2B entry point. The Stage 2B driver also resolves historical result and configuration directories relative to its own file, so use the published entry point at the matching Stage 2 location inside the authorized replay tree.

From the root of that prepared tree, run:

```bash
ROOT="$PWD" HBN_RUN_ID=1007 HBN_WORKERS=1 \
  python -B analysis/multiscale_information_preservation/stage_2_reliability/scripts/multiscale_reliability.py \
  --output-dir "$PWD/local/reliability-confirmation"
```

The source hash, reference report hash and frozen cohort checks remain active. The initial 60-person consolidation can read the authorized retained-model bundle through `HBN_RETAINED_RESULTS` if it has been stored outside its original location. Published retained-model results are separately available in [prediction_models](../../../prediction_models/).

## Methodological feasibility replay

The [feasibility driver](scripts/reconfiguration_feasibility.py) requires the original cohort and atlas, motion and timing evidence, production maps and the exact local Stage 2 preprocessing module. Use distinct run identifiers for fresh runs.

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export HBN_PROJECT_ROOT="$PWD/local/authorized-study-archive"
export HBN_HISTORICAL_STAGE2="$HBN_PROJECT_ROOT/scripts/preprocessing/stage_2/scripts/stage_2.py"
HBN_RUN_ID=1001 HBN_WORKERS=1 python -B "$ANALYSIS/stage_2_reliability/scripts/reconfiguration_feasibility.py"
```

The driver writes `production_reproduction.tsv` and `temporal_subset_manifest.tsv.gz` under `results/reconfiguration_feasibility_v01/1001/`. Supply the completed run directory to Stage 3 as `STAGE2_RESULT`.
