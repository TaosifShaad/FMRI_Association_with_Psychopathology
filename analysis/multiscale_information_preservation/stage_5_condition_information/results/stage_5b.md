# Stage 5B aggregate results

These are the historical development-phase results, using the original Stage 5A reference. The [final synthesis table](../../stage_7_integrated_evaluation/results/final_scientific_synthesis_v01/10193801/tables/T06_multiscale_development.tsv) collates the multiscale development endpoints.

- G0 reproduces Stage 5A A5 (max |Δlogit| 5e-10) and A9 (5e-10).
- Support: the Stage 2 Gaussian keeps voxels only where kernel mass ≥ 0.5, so same-grid representations use the per-participant common support. G0m (the original image on that support) is the primary reference.
- Key results:
  - All 9 primary noninferiority comparisons pass (margin 0.03, Bonferroni over 9).
  - Candidates: G12 (Gaussian) and D8 (downsampling); B = G8 is the strongest component.
  - D6 vs its G9 prefilter: noninferiority not established.
  - All representations selected k = 64 and C = 10 in every fold (top of the grid).

Original-grid Gaussian smoothing and grid downsampling are separate operations.
Noninferiority is specific to the paired-ordering endpoint and the prespecified
margin. It does not establish complete information preservation or equivalence.
The later atlas orientation audit found that regional feature extraction in
Stages 5A/5B indexed a C-order atlas with Fortran-order voxel indices. The
historical results and numerical implementation retain that limitation.
