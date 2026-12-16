# Temporal-subset reliability

## Purpose

Measure within-session agreement of PSC-SD maps and their spatial representations between independent temporal subsets. The methodological analysis uses 60 participants. The confirmation uses the remaining 389 participants of the development cohort.

## Required inputs

Frozen rosters and temporal-subset manifest, the motion-QC and preprocessing policy, participant BOLD derivatives, the ordered atlas and the archived Stage 5A and 5B runs. [Required inputs](../REPRODUCIBILITY.md#required-external-inputs)

## Execution

[Methodological commands](../REPRODUCIBILITY.md#methodological-stages-13-60-participants) · [Confirmation command](../REPRODUCIBILITY.md#temporal-subset-confirmation-389-participants)

The confirmation driver accepts only the original Stage 5B source. The [frozen sources](../stage_5_condition_information/scripts/frozen_sources/) provide those bytes.

## Important parameters

Subsets alternate 12-frame blocks. Each subset has its own nuisance fit and baseline. Representations follow Stage 5B: G0, G0m, G4, G8, G12, D8 and the fine (G0m − G4) and intermediate (G4 − G8) components. Intervals use participant bootstrap resampling. Agreement is within a single session and is not test–retest reliability.

## Outputs

| File | Contents |
| --- | --- |
| [reliability_summary.tsv](results/reliability_summary.tsv) | Agreement, retention, identification and condition accuracy for each representation |
| [primary_reliability_contrasts.tsv](results/primary_reliability_contrasts.tsv) | Prespecified contrast families with adjusted intervals |
| [condition_specific_reliability.tsv](results/condition_specific_reliability.tsv) | Rest and Movie agreement |
| [signed_change_reliability.tsv](results/signed_change_reliability.tsv) | Movie − Rest agreement |
| [absolute_change_reliability.tsv](results/absolute_change_reliability.tsv) | Absolute-change agreement |
| [amplitude_retention.tsv](results/amplitude_retention.tsv) | RMS amplitude relative to the reference |
| [between_participant_variance.tsv](results/between_participant_variance.tsv) | Between-participant and error variance ratios |
| [opposite_subset_fidelity.tsv](results/opposite_subset_fidelity.tsv) | Agreement of processed maps with the unprocessed opposite subset |

## Results

In the 389 confirmation participants, within-participant signed-change agreement was 0.622 for G0m and 0.906 for D8. D8 retained 0.220 of the centered RMS amplitude and 0.239 of the between-participant variance. Agreement increased with spatial scale, while amplitude, between-participant variance and opposite-subset fidelity decreased. [Reliability and fidelity summary](../stage_7_integrated_evaluation/results/reliability_and_fidelity_389.tsv)
