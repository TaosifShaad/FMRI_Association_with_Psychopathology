# Spatial information preservation

## Purpose

Summarize how spatial scale, sampling and component decomposition change fidelity, amplitude and boundary behaviour of the PSC-SD maps.

## Required inputs

The archived Stage 2, 3 and 5 outputs read by the integration driver. [Required inputs](../REPRODUCIBILITY.md#required-external-inputs)

## Execution

The [integration driver](../stage_7_integrated_evaluation/scripts/integrated_evaluation.py) writes these tables to `DEST4`. [Command](../REPRODUCIBILITY.md#spatial-consolidation-and-integrated-synthesis)

## Important parameters

G4, G8 and G12 are Gaussian filters with the stated FWHM in millimetres, applied on the common support. D8 samples the G12-filtered map at a stride of four voxels (8 mm). The fine component is G0m − G4, the intermediate component is G4 − G8 and the broad component is G8, so the three components sum to G0m. The [representation definitions](../stage_7_integrated_evaluation/results/representation_definitions.tsv) list every representation.

## Outputs

| File | Contents |
| --- | --- |
| [spatial_scale_summary.tsv](results/spatial_scale_summary.tsv) | Agreement and retention by spatial scale |
| [spatial_fidelity_summary.tsv](results/spatial_fidelity_summary.tsv) | Image and regional fidelity relative to G0m |
| [spatial_component_summary.tsv](results/spatial_component_summary.tsv) | Fine, intermediate and broad components |
| [filtering_sampling_summary.tsv](results/filtering_sampling_summary.tsv) | Downsampled representations compared with their prefilters |
| [boundary_normalization_summary.tsv](results/boundary_normalization_summary.tsv) | Boundary and low-baseline effects |

## Results

The full D8 grid has 14,812 spatial samples, compared with 902,629 on the native grid: a 60.94-fold reduction in sample count. This describes grid geometry and is not a measured storage compression. Higher agreement at coarser scales coincided with lower amplitude, between-participant variance and opposite-subset fidelity. [Spatial compactness](../stage_7_integrated_evaluation/results/spatial_compactness.tsv) · [Reliability and fidelity](../stage_7_integrated_evaluation/results/reliability_and_fidelity_389.tsv)
