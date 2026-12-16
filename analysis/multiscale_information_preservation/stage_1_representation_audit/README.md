# Representation audit

## Purpose

Verify the geometry, mask support and numerical reproduction of the production PSC-SD maps in the 60-participant methodological cohort.

## Required inputs

The methodological roster, the production Rest and Movie PSC-SD maps and masks, and the reproduction and normalization runs of Stages 2 and 3. [Required inputs](../REPRODUCIBILITY.md#required-external-inputs)

## Execution

The audit is written by the [consolidation step](../shared/reproduction_consolidation.py) after the Stage 2 and 3 methodological runs. See the [methodological commands](../REPRODUCIBILITY.md#methodological-stages-13-60-participants).

## Important parameters

PSC-SD is computed after frame censoring. PSC uses the voxel baseline of the retained raw BOLD frames. The nuisance design includes an intercept, a linear trend, 24 motion terms and aCompCor. The map is the residual standard deviation with `n − rank` degrees of freedom. The shared mask is the anatomical intersection of both conditions, restricted to voxels with a baseline of at least 5% of the positive median and at most 1% zero occupancy.

## Outputs

The consolidation writes the audit report and verification table to its local run directory.

## Results

- All 120 production maps (60 participants × 2 conditions) were reproduced bitwise; the maximum absolute error was 0.
- Images were 91 × 109 × 91 at 2 mm isotropic, and affines were identical within each participant and to the shared mask.
- Retained frames had a median of 240 (range 198–247), nuisance rank a median of 31, and residual degrees of freedom a median of 209 (minimum 167).
- Shared masks contained a median of 249,844 voxels (range 232,240–281,757).
- All 12 verification checks passed.
