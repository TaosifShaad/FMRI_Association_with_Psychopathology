# Integrated evaluation

## Purpose

Combine the agreement, fidelity, retention, compactness and condition-discrimination results into one summary per representation, and integrate the locked held-out benchmark. The two externalizing experiments are reported in [Stage 6](../stage_6_clinical_information/README.md).

## Required inputs

The archived outputs of Stages 1–5, the locked benchmark run, the methodology freeze and the independence audit. The synthesis verifies their recorded checksums. [Required inputs](../REPRODUCIBILITY.md#required-external-inputs)

## Execution

[integrated_evaluation.py](scripts/integrated_evaluation.py) writes the development integration (`DEST7`) and the Stage 4 tables (`DEST4`). [final_synthesis.py](scripts/final_synthesis.py) then combines the accepted integration run with the locked benchmark (`DEST`). It reads only aggregate files, receipts and saved predictions. [Commands](../REPRODUCIBILITY.md#spatial-consolidation-and-integrated-synthesis)

## Important parameters

The integration recomputes paired accuracy from saved predictions with 20,000 bootstrap replicates and an independent seed. Results are reported separately for each dimension, with no composite score. Benchmark decisions use the 0.03 margin and Bonferroni adjustment across three primary contrasts.

## Outputs

| File | Contents |
| --- | --- |
| [representation_summary.tsv](results/representation_summary.tsv) | All endpoints for each representation |
| [representation_definitions.tsv](results/representation_definitions.tsv) | Definition, support and grid of each representation |
| [reliability_and_fidelity_389.tsv](results/reliability_and_fidelity_389.tsv) | Agreement, retention and fidelity in the 389 confirmation participants |
| [individual_differences.tsv](results/individual_differences.tsv) | Identification accuracy and between-participant variance retention |
| [spatial_compactness.tsv](results/spatial_compactness.tsv) | Grid sizes, valid samples and model dimensionality |
| [benchmark_summary.tsv](results/benchmark_summary.tsv) | Locked benchmark performance and comparisons |
| [cohort_accounting.tsv](results/cohort_accounting.tsv) | Cohort sizes, sites, roles and roster hashes |

## Results

| Representation | Signed-change agreement | Centered RMS retention | Between-participant variance retention | Locked paired ordering |
| --- | ---: | ---: | ---: | ---: |
| G0m | 0.622 | 1.000 | 1.000 | 0.909 |
| D8 | 0.906 | 0.220 | 0.239 | 0.901 |

Coarser representations were more reliable within participants but retained less amplitude and between-participant variance. Condition information remained high in held-out participants, but **held-out noninferiority to G0m was not established**. D8 uses 14,812 grid samples, compared with 902,629 for the native grid, a 60.94-fold reduction in sample count.
