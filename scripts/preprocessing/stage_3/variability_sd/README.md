# Stage 3 PSC-SD

```sh
python scripts/preprocessing/stage_3/variability_sd/scripts/variability_sd.py --subject "$SUBJECT" --config config/preprocessing_motion_policy_v02.json --manifest local/paired.csv --project-root "$PWD" --output-root local/psc_sd
```

Stage 2's residual blocks feed the original rank-adjusted float64
sum-of-squares estimator. Outputs are three float32 NIfTI files
(`rest_sd.nii.gz`, `movie_sd.nii.gz`, `shared_mask.nii.gz`) and a
`processing_record.json`. Publication is atomic for each participant and
checks run identities, geometry and map integrity. No cleaned 4D files are
written.

The study's production run accepted 627 pairs, using a combined
implementation held in the study archive. This standalone script implements
the same estimator with per-participant integrity checks. Participant-level
numerical equivalence with the production run has not been established.
