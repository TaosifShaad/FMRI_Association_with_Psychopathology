# Stage 5A aggregate results

### Key results (paired condition-ordering accuracy, nested CV, 95% CI)

| Configuration | Paired ordering accuracy [95% CI] |
|---|---|
| A1 technical | 0.682 [0.639, 0.722] |
| A2 mask control | 0.500 (exact) |
| A3a statistics | 0.710 |
| A3b statistics + histogram | 0.697 |
| A4 regional | 0.886 [0.855, 0.915] |
| A5 voxel PCA | 0.902 [0.873, 0.929] |
| A6 shuffled (mean of 3 seeds) | 0.624 |
| A7 | 0.742 |
| A8 | 0.898 |
| A9 | 0.844 |
| A10a ReHo | 0.969 |
| A10b seed-FC | 0.993 |

Contrasts (Δ paired ordering accuracy, Bonferroni-adjusted CI):

| Contrast | Δ [adjusted CI] |
|---|---|
| C1 (A5 − A0) | +0.402 [0.362, 0.438] |
| C2 (A4 − A3b) | +0.189 [0.127, 0.254] |
| C3 (A5 − A4) | +0.016 [−0.029, 0.060]; ranking loss worse by 0.159 |
| C4 (A5 − A6) | +0.278 [0.210, 0.344] |
| C5 (A8 − A7) | +0.156 [0.102, 0.209] |
| C6 (A9 − A7) | +0.102 [0.055, 0.151] |

Screening outcomes:
- A (incremental spatial information) and B (coarse anatomy sufficient) are supported.
- F (mixed) is flagged for C3 only.
- C (global intensity dominates), D (technical dominates) and E (weak condition information) are not supported.

Caveats:
- Scan order and scanner protocol are unavailable, so possible condition/scan-order confounding cannot be excluded.
- The bootstrap is conditional on the fitted models.

### Independent audit addendum (2026-12-09)

`results/condition_information_baseline_v01/9360273/independent_audit_addendum.md` (SHA-256 0cd2fcbd52d697e37b0f0b509b03cb02a94860244a4c105a956968913977769b) documents:
- the A10 source-table audit (job 9487472; all checks PASS, no discrepancy);
- cross-site threshold portability versus within-participant ordering portability;
- that the C3 result does not establish equivalence or anatomical sufficiency;
- the 10 A1 technical features;
- the classifier-fit accounting (4,060 retained, 4,340 executed).

The saved Stage 5A run closed with verification PASS.

