# Condition information

Stage 5A compares nonspatial, regional and voxelwise representations, including
ReHo and six-network FC. The corrected A10 loader uses Rest and Movie rows
only and excludes the limbic seed from A10b. See
[authoritative Stage 5A results](results/stage_5a.md).

Stage 5B evaluates G0/G0m, Gaussian smoothing, prefiltered downsampling and
spatial components on the frozen 449 and paired nested folds. See
[reviewed Stage 5B results](results/stage_5b.md). Both stages require local
authorized cohort/fold TSVs, atlas, PSC-SD maps and motion QC. Stage 5A also
uses the connectivity anatomy table via `HBN_CONNECTIVITY_RESULT`. The
independent A10 audit takes explicit source, atlas plan and result arguments.

Stage 5B requires the original Stage 5A result bundle via
`HBN_STAGE5A_RESULT`, including saved private out-of-fold/cross-site
predictions, the compact feature evidence and
`checkpoint/pca_info.json`. The portable publication does not supply those
artifacts or establish exact checkpoint regeneration. The provided source
preserves the historical methodology and is not an end-to-end verified replay.

## Corrected development condition analysis

The original results are preserved in the comparison table. The correction re-expressed the C-order Harvard–Oxford parcel rows in the Fortran order of the voxel arrays, and derived the D8 atlas on the sampled lattice before flattening. The correction applies to anatomical mean/RMS features and to the region strata used for the paired shuffle. Rest and Movie use the same permutation within each stratum. The atlas helper verifies the frozen atlas against its plan checksum.

The [corrected summary](results/atlas_orientation_correction_v01/9894342/corrected_performance_summary.tsv) is authoritative. Pair ordering was 0.500 for chance, 0.682 for technical features, 0.697 for global statistics and histogram, 0.940 for corrected anatomical features, 0.902 for intact voxel PCA and 0.722–0.728 for the three corrected shuffles. Technical plus global features reached 0.742. Adding anatomical or voxel features to that combination reached 0.935 or 0.844, respectively. ReHo reached 0.969 and six-network seed connectivity reached 0.993. The [historical comparison](results/atlas_orientation_correction_v01/9894342/historical_vs_corrected_metrics.tsv), [shuffle controls](results/atlas_orientation_correction_v01/9894342/corrected_shuffle_control_comparison.tsv) and [paired contrasts](results/atlas_orientation_correction_v01/9894342/corrected_primary_contrasts.tsv) retain the definitions and inferential results.

Run the data-free orientation and shuffle checks from the repository root.

```bash
python -B analysis/multiscale_information_preservation/stage_5_condition_information/scripts/atlas_orientation_correction.py --synthetic-checks
```

A full correction is a historical replay. It requires the saved Stage 5A/5B and Stage 2B directories, frozen atlas and source atlas files, QC and fold inputs, and the protected ISC, connectivity, ReHo, preprocessing and retained-model audit artifacts in the original layout. Stage 5B still requires the Stage 5A source-audit addendum and predictions. The replay-only `independent_audit_addendum.md` covers the A10 source audit, cross-site thresholds, technical predictors and model-fit accounting. Supply the original `report.md`, `config.json`, out-of-fold and cross-site prediction TSVs, participant roster, fold manifest, selected hyperparameters, matched-quality sensitivity and `checkpoint/pca_info.json` alongside it. The [public audit summary](results/stage_5a_audit_summary.md) is for reading.

## Locked held-out condition discrimination

The locked evaluation trained models on 449 development participants and evaluated them on a 121-participant held-out benchmark drawn from HBN. The 108 ISC-admitted and 107 with no identified pilot exposure are overlapping descriptive sensitivity subsets. The exposure audit identified earlier pilot participation in the broader reserve. The benchmark is a within-dataset evaluation using frozen models, thresholds and preprocessing.

The [benchmark summary](results/locked_benchmark_v01/10188138/benchmark_performance_summary.tsv) reports paired ordering (G0 0.893, G0m 0.909, G4/G8/G12 0.917, D8 0.901, A4 0.967), AUROC, balanced accuracy and paired site-stratified bootstrap intervals. None of the three [primary contrasts](results/locked_benchmark_v01/10188138/primary_noninferiority.tsv) established noninferiority at the 0.03 margin with Bonferroni adjustment. A4 uses the corrected physical anatomical indexing.

The [driver](scripts/locked_benchmark.py) preserves the frozen source hash and Phase A/B gates. Full historical replay requires the authorized development and reserve rosters, overlap audit, frozen methodology, exact Stage 5A/5B sources, production maps, and historical records. Prior benchmark results can be read directly from the aggregate tables. The full driver accesses reserve images after passing its gates.

## Development replay

Use Bash from the repository root. Set the paths below to the authorized archive and its verified local inputs. The archive contains `metadata/preprocessing_motion_policy_v02.json`. Place the frozen cohort and fold TSVs in the analysis configuration directory expected by the drivers. Use the original full split and ISC plan for checks that account for the reserve.

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export HBN_PROJECT_ROOT="$PWD/local/authorized-study-archive"
export HBN_SPLIT="$PWD/local/original_split.json"
export HBN_ISC_PLAN="$PWD/local/original_isc_plan.json"
export HBN_ATLAS="$PWD/local/frozen/atlas.npy"
export HBN_ATLAS_PLAN="$PWD/local/frozen/plan.json"
export HBN_QC="$HBN_PROJECT_ROOT/metadata/fmri_motion_qc_stage2_v01.csv"
export HBN_PROD="$PWD/local/psc_sd"
export HBN_CONNECTIVITY_RESULT="$PWD/local/connectivity"
HBN_RUN_ID=1005 HBN_WORKERS=1 \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/condition_information.py"
```

Stage 5A writes `performance_summary.tsv` and `paired_ordering_metrics.tsv`, plus its private intermediates, to `results/condition_information_baseline_v01/1005/` within Stage 5. For the multiscale command in the root workflow, set `HBN_STAGE5A_RESULT` to the accepted reference bundle. Stage 5B writes `candidate_selection.json` and `primary_noninferiority.tsv` to `results/multiscale_condition_information_v01/<run-id>/`.

For full atlas correction, place the published correction driver inside the authorized tree at the same relative path and retain the frozen archive layout described above. The locked driver also resolves its Stage 5 sources against the archive root. Provide the exact historical sources and authorized benchmark inputs for this command.

```bash
archive="$PWD/local/authorized-study-archive"
(
  cd "$archive" || exit 1
  ROOT="$PWD" HBN_PROJECT_ROOT="$PWD" \
    python -B "$ANALYSIS/stage_5_condition_information/scripts/atlas_orientation_correction.py" \
    --output-dir "$PWD/local/corrected-condition"
)
ROOT="$archive" DEST="$PWD/local/locked-replay" \
  python -B "$ANALYSIS/stage_5_condition_information/scripts/locked_benchmark.py"
```

The correction writes `corrected_performance_summary.tsv` and `corrected_primary_contrasts.tsv`. The benchmark writes `benchmark_performance_summary.tsv`, `primary_noninferiority.tsv` and the sensitivity and compactness tables to its specified output directory.
