# Figures

| Figure | Content and source |
| --- | --- |
| [research_workflow.png](research_workflow.png) | Study workflow from the final presentation: HBN Rest and movie-viewing fMRI; 949 complete paired participants, of whom 629 were motion-eligible; preprocessing with a shared mask and nuisance regression; PSC-SD map generation for 627 accepted pairs; multiscale processing by filtering, decomposition and downsampling; and evaluation of agreement, fidelity, condition discrimination and clinical utility. |
| [psc_sd_generation.png](psc_sd_generation.png) | Rank-adjusted PSC-SD estimation. Drawn by [draw_psc_sd.py](draw_psc_sd.py). The production estimator is [variability_sd.py](../scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py). |
| [multiscale_representations.png](multiscale_representations.png) | Native grid, common support, Gaussian smoothing, decimation and spatial components. Schematic produced by the [final synthesis](../analysis/multiscale_information_preservation/stage_7_integrated_evaluation/scripts/final_synthesis.py). |
| [agreement_information_tradeoff.png](agreement_information_tradeoff.png) | Temporal-subset agreement and information retention in the 389 confirmation participants. Drawn by [draw_agreement.py](draw_agreement.py) from [reliability_and_fidelity_389.tsv](../analysis/multiscale_information_preservation/stage_7_integrated_evaluation/results/reliability_and_fidelity_389.tsv). |
| [condition_discrimination_compactness.png](condition_discrimination_compactness.png) | Locked benchmark paired ordering accuracy against spatial sample count. Produced by the [locked benchmark](../analysis/multiscale_information_preservation/stage_5_condition_information/scripts/locked_benchmark.py) from the [benchmark tables](../analysis/multiscale_information_preservation/stage_5_condition_information/results/locked_benchmark/). |
| [clinical_prediction_multiscale.png](clinical_prediction_multiscale.png) | Cross-validated externalizing prediction across representations in the matched 425-participant experiment. Produced by [multiscale_emotion.py](../analysis/multiscale_information_preservation/stage_6_clinical_information/scripts/multiscale_emotion.py). |

The figures show diagrams or aggregate statistics only. Example brain images from the study archive are not included.
