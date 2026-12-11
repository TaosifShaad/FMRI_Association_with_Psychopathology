# Beyond Reliability: Multiscale Information Preservation in Functional Brain Images

Does spatial processing that improves the reliability of compact 3D functional
brain images also preserve experimental-condition and individual-difference
information? This project studies this question using residual percent-signal-
change standard deviation (PSC-SD) representations of paired Rest and MovieTP
scans. Psychopathology prediction is a secondary, exploratory application.

## Repository organization

| Path | Contents |
| --- | --- |
| `config/` | Scientific preprocessing policy |
| `scripts/data_acquisition/` | Paired inventories, selective download and completeness checks |
| `scripts/qc/` | Paired-input documentation and PSC-SD output validation |
| `scripts/preprocessing/stage_2/` | Censor-aware nuisance regression, shared-mask screening and residual blocks |
| `scripts/preprocessing/stage_3/` | PSC-SD, ReHo/seed connectivity and emotion-aware representations |
| `scripts/cohort_preparation/` | Development timing admission, fold projection and atlas construction |
| `prediction_models/` | Nine clinical configurations, input adapters, gradient extraction and saved aggregate metrics |
| `analysis/multiscale_information_preservation/` | Protocol, shared consolidation, analysis Stages 1–6 and Stage 7 protocol |

The analysis stages retain their existing names. Stage 4 is partial and uses
the shared consolidation. Stage 7 has a protocol only.

## Software

Python 3.11 was used in the original environment. The dependency files list
portable version targets based on the audited environment. They have not
been tested together in a clean environment. Git, Git-annex and DataLad are
required for acquisition. Linux/POSIX file locking is used for publishing
local representation outputs. Some archived analysis drivers also retain
optional scheduler bookkeeping and local replay gates.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a separate venv with `requirements-catboost.txt` for the CatBoost
configuration. Its NumPy 1.26 dependency differs from the main environment.

## Data and execution

Use [HBN BIDS](https://github.com/ReproBrainChart/HBN_BIDS) at
`053dfef3ec6179298ed3bbf39b54f8ec360df0d7` and
[HBN fMRIPrep-Func](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func) at
`0185632b5b7e948421251ee229a02999606a1e6d`. Obtain data directly through
the providers and follow their access and use terms. The workflow uses
fMRIPrep 25.0.0 MNI152NLin6Asym 2 mm derivatives. The saved acquisition audit
recorded approximately 1,557.81 GiB for the complete selected download.
[Acquisition instructions](scripts/data_acquisition/README.md) cover the
manifest-based download and recovery procedures.

Use a private local area such as `local/` for data and generated outputs.
Participants, eligibility decisions, predictions and timing records stay local.
The [QC instructions](scripts/qc/README.md) document manifest schemas.
The exact original producer of the historical 629-row eligibility manifest
remains unresolved. Supply the authorized original for historical replay or
identify a new selection explicitly.

After generating or supplying an authorized paired manifest, set `SUBJECT`
to a local eligible participant ID and run from the repository root:

```sh
python -B scripts/preprocessing/stage_2/scripts/stage_2.py --subject "$SUBJECT" --manifest local/paired.csv --project-root "$PWD"
python -B scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json --manifest local/paired.csv --project-root "$PWD" --output-root local/psc_sd
python -B scripts/qc/scripts/validate_stage3_variability_v01.py --subject "$SUBJECT" --output-root local/psc_sd
```

The writer produces two PSC-SD maps, one shared mask and a processing record.
It consumes residuals in memory without saving cleaned 4D BOLD.

Continue in this order:

1. [Cohort preparation](scripts/cohort_preparation/README.md) for the original
   development timing and folds and the FSL Harvard–Oxford parcel atlas.
2. [Connectivity](scripts/preprocessing/stage_3/connectivity/README.md) and
   [emotion-aware processing](scripts/preprocessing/stage_3/emotion_aware/README.md).
   Obtain the official Yeo cortical parcellation and FSL references externally.
   Obtain The Present annotation CSVs from [EmoCodes](https://emocodes.org/datasets/)
   under the applicable attribution and noncommercial terms. The annotations
   describe stimulus content, with nominal frame timing.
3. [Clinical evaluation](prediction_models/README.md) for the retained
   PCA/Ridge and CatBoost configurations and local input schemas. The runner
   emits aggregate metrics and fold selections. Exact historical replay
   requires original authorized inputs and reference outputs.
4. [Research protocol](analysis/multiscale_information_preservation/research_protocol.md)
   and stage READMEs document the remaining historical workflow. The
   analysis sources preserve the methods and checks. Replaying them requires
   authorized local cohort, feature and provenance artifacts. Stage 5B
   additionally requires Stage 5A private predictions and PCA checkpoint
   evidence. Stage 2B historical verification checks the exact original
   Stage 5B source SHA-256, which differs from the adapted public file.
   Use the original research environment and verified artifacts for that replay.

A representative Slurm launch for the portable PSC-SD command is:

```sh
sbatch --cpus-per-task=1 --mem=8G --time=01:00:00 \
  --wrap='python -B scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json --manifest local/paired.csv --project-root "$PWD" --output-root local/psc_sd'
```

Launch from the repository root with the venv active and `SUBJECT` exported.
Those resources are an example for one pair. Full cohort computations are
substantially more expensive. Connectivity preparation requires 40 GiB
of free output filesystem space. Local MRI data and feature tables account
for most storage.

## Available findings

- The [historical representation audit](analysis/multiscale_information_preservation/stage_1_representation_audit/results/summary.md)
  reproduced 120 PSC-SD maps bitwise on the 60-person methodological cohort.
- The [condition baselines](analysis/multiscale_information_preservation/stage_5_condition_information/results/stage_5a.md)
  use paired ordering accuracy, not ordinary single-image accuracy. Scan
  order and scanner protocol could contribute to differences between conditions.
- The [multiscale condition study](analysis/multiscale_information_preservation/stage_5_condition_information/results/stage_5b.md)
  selected G12 and D8 under its paired-ordering and noninferiority analysis.
  Same-grid smoothing and actual downsampling are distinct. The historical
  atlas orientation limitation affects regional features and fidelity.
- The [reliability confirmation](analysis/multiscale_information_preservation/stage_2_reliability/results/stage_2b.json)
  used the nonoverlapping 389 development participants. The estimates describe
  within-session split-half reliability.
- The [clinical results](prediction_models/README.md) are exploratory
  development evidence. Cohorts differ between models and the retained
  configurations have not been independently confirmed.

The original aggregate results are separate from verification of the portable
code. Syntax, selected imports and synthetic checks do not establish
participant-level numerical parity or exact cohort reconstruction. Archived
W2 trace equality and end-to-end historical replay of the public adaptations
remain unverified. Individual playback timing and participant emotional
states were not established by the stimulus annotations.
