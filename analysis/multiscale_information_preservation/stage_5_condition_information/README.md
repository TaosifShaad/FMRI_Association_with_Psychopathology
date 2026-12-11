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
