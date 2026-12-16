# Analysis stages

Each stage directory contains its driver scripts, a README and the aggregate results reported in the study. The [root README](../../README.md) describes data acquisition, preprocessing and map generation. The [reproducibility guide](REPRODUCIBILITY.md) lists the authorized inputs and commands needed to rerun each stage.

| Stage | Cohort | Analysis |
| --- | --- | --- |
| [1. Representation audit](stage_1_representation_audit/README.md) | 60 | PSC-SD geometry and bitwise reproduction |
| [2. Temporal-subset reliability](stage_2_reliability/README.md) | 60 and 389 | Within-session agreement, amplitude, variance and fidelity |
| [3. Normalization](stage_3_normalization/README.md) | 60 | Baseline, boundary and normalization robustness |
| [4. Spatial information](stage_4_spatial_information/README.md) | 60, 389 and 449 | Scale, fidelity, component and sampling summaries |
| [5. Condition information](stage_5_condition_information/README.md) | 449 and 121 | Rest–Movie discrimination and locked held-out benchmark |
| [6. Externalizing prediction](stage_6_clinical_information/README.md) | 449 and 425 | Movie PSC-SD and annotation-weighted multiscale prediction |
| [7. Integrated evaluation](stage_7_integrated_evaluation/README.md) | All | Representation summaries and benchmark synthesis |

| Shared module | Role |
| --- | --- |
| [shared/atlas_indexing.py](shared/atlas_indexing.py) | Atlas row ordering and plan verification for Stages 5–7 |
| [shared/reproduction_consolidation.py](shared/reproduction_consolidation.py) | Consolidation of the methodological Stage 1–3 runs |
| [shared/archive_runs.py](shared/archive_runs.py) | Resolves archived run directories from [config/archive_runs.json](config/archive_runs.json) |

[`config/`](config/) holds the cohort roster hashes, the diagnostic, normalization and simulation settings, and the map from descriptive run names to archived job directories (`archive_runs.json`). New runs write to `local/results/<name>/`. Participant identities, images, feature matrices and predictions are not included.
