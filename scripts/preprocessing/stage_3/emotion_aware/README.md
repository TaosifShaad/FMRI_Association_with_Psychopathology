# Emotion-aware representations

These maps use stimulus-content annotations of The Present, with nominal
zero-shift alignment. They do not measure participant-specific emotions.
Obtain the 10 Hz and companion 1.2 Hz CSVs from
[EmoCodes](https://emocodes.org/datasets/). The annotations used in this
study are distributed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Credit the source and indicate any changes.

W2 holds annotations on 0.1-second bins, applies the normalized nonnegative
double-gamma kernel causally and samples at the original frame starts before
applying individual censoring. Supported representations use float64 weighted
PSC RMS with Kish ESS ≥30, retained mass ≥80%, at least three episodes, and no
episode contributing more than 50% of retained weight. Outputs include
Positive and Negative maps and anatomical features used by selected clinical
experiments. Regional features include parcel mean and RMS. Whole-Rest RMS
uses the rank-adjusted PSC-SD conversion on the common spatial support.

This portable runner requires authorized local timing and support evidence
for the frozen development cohort. Pass the original timing JSON with a
`participants` mapping, accounting TSV with participant IDs, site, status
and retained original indices, and temporal support TSV with high-rate W2
rows recording ESS, mass, episode statistics, retained frames and eligibility.
The runner retains these scientific checks. It uses the cohort plan and
atlas from cohort preparation plus the completed local PSC-SD receipts.

```sh
for mode in produce final; do
  python scripts/preprocessing/stage_3/emotion_aware/scripts/stage_3_emotion.py "$mode" --run local/emotion --low-annotations local/emocodes_low.csv --high-annotations local/emocodes_high.csv --cohort local/frozen/plan.json --atlas local/frozen/atlas.npy --timing local/timing_admission.json --accounting local/participant_accounting.tsv --support local/participant_temporal_support.tsv --policy config/preprocessing_motion_policy_v02.json --stage2-manifest local/paired.csv --psc-sd-root local/psc_sd --project-root "$PWD" || break
done
```

Keep maps, metadata, anatomical features, control features and worklists local.
The availability counts reported in this study come from its production run.
Trace equality and end-to-end numerical equivalence between this runner and
that run have not been established.
