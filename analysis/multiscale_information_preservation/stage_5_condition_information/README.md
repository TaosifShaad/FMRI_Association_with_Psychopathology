# Condition information

Stage 5A compares nonspatial, regional and voxelwise representations, including
ReHo and six-network FC. The corrected A10 loader uses Rest and Movie rows
only and excludes the limbic seed from A10b. See
[reviewed Stage 5A results](results/stage_5a.md).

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

The earlier Stage 5A results remain in the repository as historical provenance. Job 9894342 re-expressed the C-order Harvard–Oxford parcel rows in the Fortran order of the voxel arrays, and derived the D8 atlas on the sampled lattice before flattening. The correction applies to anatomical mean/RMS features and to the region strata used for the paired shuffle. Rest and Movie use the same permutation within each stratum. The atlas helper verifies the frozen atlas against its plan checksum.

The [corrected summary](results/atlas_orientation_correction_v01/9894342/corrected_performance_summary.tsv) is authoritative. Pair ordering was 0.500 for chance, 0.682 for technical features, 0.697 for global statistics and histogram, 0.940 for corrected anatomical features, 0.902 for intact voxel PCA and 0.722–0.728 for the three corrected shuffles. Technical plus global features reached 0.742. Adding anatomical or voxel features to that combination reached 0.935 or 0.844, respectively. ReHo reached 0.969 and six-network seed connectivity reached 0.993. The [historical comparison](results/atlas_orientation_correction_v01/9894342/historical_vs_corrected_metrics.tsv), [shuffle controls](results/atlas_orientation_correction_v01/9894342/corrected_shuffle_control_comparison.tsv) and [paired contrasts](results/atlas_orientation_correction_v01/9894342/corrected_primary_contrasts.tsv) retain the definitions and inferential results.

Run the data-free orientation and shuffle checks from the repository root.

```bash
python -B analysis/multiscale_information_preservation/stage_5_condition_information/scripts/atlas_orientation_correction.py --synthetic-checks
```

A full correction is a historical replay. It requires the saved Stage 5A/5B and Stage 2B directories, frozen atlas and source atlas files, QC and fold inputs, and the protected ISC, connectivity, ReHo, preprocessing and retained-model audit artifacts in the original layout. Stage 5B still requires the Stage 5A source-audit addendum and predictions. The expected bundle is described in the root workflow.

## Locked held-out condition discrimination

Job 10188138 trained the locked models on 449 development participants and evaluated them on a 121-participant held-out benchmark drawn from HBN. The 108 ISC-admitted and 107 with no identified pilot exposure are overlapping descriptive sensitivity subsets. The exposure audit identified earlier pilot participation in the broader reserve. The benchmark is a within-dataset evaluation using frozen models, thresholds and preprocessing.

The [benchmark summary](results/locked_benchmark_v01/10188138/benchmark_performance_summary.tsv) reports paired ordering (G0 0.893, G0m 0.909, G4/G8/G12 0.917, D8 0.901, A4 0.967), AUROC, balanced accuracy and paired site-stratified bootstrap intervals. None of the three [primary contrasts](results/locked_benchmark_v01/10188138/primary_noninferiority.tsv) established noninferiority at the 0.03 margin with Bonferroni adjustment. A4 uses the corrected physical anatomical indexing.

The [driver](scripts/locked_benchmark.py) preserves the frozen source hash and Phase A/B gates. Full historical replay requires the authorized development and reserve rosters, overlap audit, frozen methodology, exact Stage 5A/5B sources, production maps, and historical records. Prior benchmark results can be read directly from the aggregate tables. The full driver accesses reserve images after passing its gates.
