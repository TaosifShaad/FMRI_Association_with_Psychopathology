# Normalization and robustness

The original diagnostics cover extreme values, low baselines and boundary effects.
The robustness study compares normalization estimators and simulations. The
diagnostics retained Category A with unresolved B evidence. The normalization
study retained formal Outcome C with mixed interpretation. Excluding S4 from the
simulation bias check was a post-result decision. The simulation did not produce
near-zero or nonpositive baselines. Increased numerical reliability alone does
not establish biological accuracy.

The historical drivers require the authorized Stage 2 inputs and verification
evidence. Set `STAGE2_RESULT` to the local feasibility products and
`STAGE3_DIAG_RESULT` to the local diagnostics products for the normalization
driver. The parameter snapshots preserve the saved diagnostic and simulation
settings. The archived [normalization decision](results/normalization_robustness_v01/9335501/normalization_decision.json) and [boundary comparison](results/normalization_robustness_v01/9335501/boundary_normalization_comparison.tsv) report the applied rules and aggregate diagnostics.

## Execution with the historical inputs

Use [Stage 2's replay environment](../stage_2_reliability/README.md#methodological-feasibility-replay) including the exact preprocessing implementation. The first driver requires the completed methodological feasibility output. The second also consumes the diagnostics output. Use different numeric identifiers for fresh runs.

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export STAGE2_RESULT="$PWD/$ANALYSIS/stage_2_reliability/results/reconfiguration_feasibility_v01/1001"
HBN_RUN_ID=1002 python -B "$ANALYSIS/stage_3_normalization/scripts/reconfiguration_diagnostics.py"
export STAGE3_DIAG_RESULT="$PWD/$ANALYSIS/stage_3_normalization/results/reconfiguration_diagnostics_v01/1002"
HBN_RUN_ID=1003 python -B "$ANALYSIS/stage_3_normalization/scripts/normalization_robustness.py"
```

The [diagnostics driver](scripts/reconfiguration_diagnostics.py) writes `diagnostic_decision.json` and `spatial_scale_reliability.tsv` under the diagnostics result directory. The [robustness driver](scripts/normalization_robustness.py) writes `normalization_decision.json` and `simulation_accuracy.tsv` to `results/normalization_robustness_v01/1003/`. Those outputs feed spatial consolidation.
