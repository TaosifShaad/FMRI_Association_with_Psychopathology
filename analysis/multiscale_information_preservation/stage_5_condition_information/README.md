# Condition information

Stage 5A uses the frozen 449-person development cohort, paired Rest/Movie
PSC-SD and participant-grouped nested folds. The technical and nonspatial
controls, regional/voxel models, spatial permutation and feature-fusion
comparisons, and cross-site metrics are in the retained implementation.
See [reviewed results](results/stage_5a.md). The corrected A10 loader uses
condition-specific rows only. A10b excludes the limbic seed.
Paired ordering accuracy asks which image in a pair scores as Movie; it is
different from ordinary single-image classification accuracy.

Historical execution requires the local frozen cohort/fold TSVs, source split,
atlas and atlas plan, processed PSC-SD maps, motion QC and A10 connectivity
anatomical feature table. `HBN_CONNECTIVITY_RESULT` selects the table's
directory. The source audit accepts explicit source, atlas plan and Stage 5A
result paths. Its original local compact-feature NPZ is an authorized-only
input. No participant matrices or predictions are included.
