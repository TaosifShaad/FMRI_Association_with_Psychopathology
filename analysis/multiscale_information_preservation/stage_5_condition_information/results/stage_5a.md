# Stage 5A condition discrimination

These are the final atlas-aligned results for 449 development participants. Paired ordering tests whether a participant's Movie score exceeds their Rest score. The intervals resample participants within site and are conditional on the fitted models. [Full corrected performance table](atlas_orientation_correction_v01/9894342/corrected_performance_summary.tsv)

| Configuration | Paired ordering accuracy | 95% CI |
| --- | ---: | --- |
| A0 · Chance | 0.500 | Theoretical reference |
| A1 · Technical features | 0.682 | [0.639, 0.722] |
| A2 · Mask control | 0.500 | [0.500, 0.500] |
| A3a · Global intensity statistics | 0.710 | [0.666, 0.751] |
| A3b · Global statistics and histogram | 0.697 | [0.653, 0.737] |
| A4 · Aligned anatomical mean and RMS | 0.940 | [0.918, 0.962] |
| A10a · ReHo | 0.969 | [0.951, 0.984] |
| A10b · Six-network seed connectivity | 0.993 | [0.984, 1.000] |
| A5 · Intact voxel PCA | 0.902 | [0.873, 0.929] |
| A7 · Technical and global | 0.742 | [0.702, 0.782] |
| A8 · Technical, global and anatomical | 0.935 | [0.911, 0.958] |
| A9 · Technical, global and voxel | 0.844 | [0.808, 0.878] |
| A6s1 · Within-region shuffle, seed 1 | 0.724 | [0.682, 0.764] |
| A6s2 · Within-region shuffle, seed 2 | 0.722 | [0.679, 0.762] |
| A6s3 · Within-region shuffle, seed 3 | 0.728 | [0.686, 0.768] |

## Primary comparisons

The intervals are Bonferroni-adjusted across the six primary paired-ordering contrasts. [Full corrected contrasts](atlas_orientation_correction_v01/9894342/corrected_primary_contrasts.tsv)

| Contrast | Difference | Adjusted 95% CI |
| --- | ---: | --- |
| C1 · A5 − A0 | +0.402 | [0.362, 0.438] |
| C2 · A4 − A3b | +0.243 | [0.183, 0.303] |
| C3 · A5 − A4 | -0.038 | [-0.078, 0.004] |
| C4 · A5 − A6 | +0.177 | [0.120, 0.233] |
| C5 · A8 − A7 | +0.194 | [0.142, 0.249] |
| C6 · A9 − A7 | +0.102 | [0.055, 0.151] |

Aligned anatomical features improved paired ordering relative to global statistics and added information to the technical-plus-global model. Within-region shuffling reduced accuracy relative to intact voxel PCA. The adjusted A5–A4 interval includes zero. The study specified no equivalence margin for this comparison, so the original anatomical sufficiency flag should be read as a screening label.

The [cross-site table](atlas_orientation_correction_v01/9894342/corrected_cross_site_metrics.tsv) reports paired ordering and balanced accuracy at the fixed threshold separately. Session order and scanner protocol remain possible confounders.

## Historical provenance

The pre-correction report gave A4 = 0.886, mean A6 ≈ 0.624 and A8 = 0.898. The atlas array-order correction supersedes those estimates and their corresponding contrasts. A5 remains 0.902. [Historical-to-corrected comparison](atlas_orientation_correction_v01/9894342/historical_vs_corrected_metrics.tsv) · [Summary of the original audit](stage_5a_audit_summary.md)
