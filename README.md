# Beyond Reliability: Multiscale Information Preservation in Functional Brain Images

This project evaluates whether spatial processing that improves reliability also
preserves condition-related and individual-difference information in compact 3D
functional brain representations. Psychopathology prediction is a secondary,
exploratory application.

## Data

The workflow uses paired Rest and MovieTP scans from the Healthy Brain Network.
The inputs are available from [HBN BIDS](https://github.com/ReproBrainChart/HBN_BIDS)
and [HBN fMRIPrep-Func](https://github.com/ReproBrainChart/HBN_fMRIPrep-Func).
It uses fMRIPrep 25.0.0 derivatives in MNI152NLin6Asym space at 2 mm resolution.
Obtain participant-level inputs through the original providers and follow their
access and use terms.

## Preliminary workflow

1. Inventory and selectively retrieve the paired derivatives.
2. Apply motion censoring, nuisance regression and shared-mask quality checks,
   then compute residual percent-signal-change standard deviation (PSC-SD).
3. Evaluate reliability, normalization and condition information across spatial
   scales, including regional homogeneity and seed connectivity baselines.
4. Evaluate exploratory clinical prediction models using frozen development folds.
   Emotion-aware representations use annotations of stimulus content.

Source and reproduction instructions are added as each component is published.
