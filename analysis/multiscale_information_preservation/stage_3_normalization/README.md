# Normalization and robustness

## Purpose

Assess how low baselines, extreme voxels, mask boundaries and normalization choices affect agreement and simulated accuracy in the 60-participant methodological cohort.

## Required inputs

The completed methodological feasibility run, the original Stage 2 preprocessing module, and the diagnostic and simulation settings in [`config/`](../config/). [Required inputs](../REPRODUCIBILITY.md#required-external-inputs)

## Execution

Run the diagnostics and then the robustness driver. Both read the Stage 2 feasibility output from `STAGE2_RESULT` (default `local/results/reliability_feasibility/`). The robustness driver also reads the diagnostics output from `STAGE3_DIAG_RESULT` (default `local/results/reconfiguration_diagnostics/`). Outputs go to `local/results/reconfiguration_diagnostics/` and `local/results/normalization_robustness/`. [Commands](../REPRODUCIBILITY.md#methodological-stages-13-60-participants)

## Important parameters

The real-data and simulation settings are stored in [normalization_diagnostics.json](../config/normalization_diagnostics.json), [normalization_robustness.json](../config/normalization_robustness.json) and [normalization_simulation.json](../config/normalization_simulation.json). The decision rules combine production-map stability, real-data reliability and simulation accuracy. They are recorded in the decision file.

## Outputs

| File | Contents |
| --- | --- |
| [normalization_decision.json](results/normalization_decision.json) | Decision rules, evidence and supported outcome |
| [boundary_normalization_comparison.tsv](results/boundary_normalization_comparison.tsv) | Agreement by normalization estimator and boundary distance |

## Results

The normalization study supported Outcome C. Fine-scale structure was only moderately reliable but reproducible, and smoothing reduced fine-scale recovery in simulations. No normalization estimator passed all simulation criteria. The production PSC-SD maps were therefore retained. Excluding simulation S4 from the oracle-bias check was decided after results were observed. Higher numerical reliability alone does not establish biological accuracy.
