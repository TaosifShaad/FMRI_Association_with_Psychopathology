# Paired eligibility and PSC-SD quality control

The study's motion-eligible manifest contained 629 Rest/MovieTP pairs. The
scripts that produced the motion QC table and this manifest are not part of
this repository. Replaying the study cohort requires authorized copies of
these records or a separately verified reconstruction. A newly generated
eligibility table does not establish membership of the study cohort.

The numerical motion, paired eligibility, geometry and signal checks are part
of Stage 2. The policy is in `config/preprocessing_motion_policy_v02.json`.
For Stage 2, supply a local CSV with unique `participant_id`, boolean
`censoring_paired_eligible`, `paired_exclusion_reasons`, and
`rest_confounds_path` and `movie_confounds_path`. The input paths locate
the matching BOLD and masks through the configured suffixes. The archived
motion table records, for each condition, mean/median/max FD, counts above
0.5 mm and nonsteady-state counts, contaminated and usable frames, retained
design rank and effective residual degrees of freedom.

Run read-only final-map validation with the local participant ID in SUBJECT:

```sh
python scripts/qc/scripts/validate_stage3_variability_v01.py --subject "$SUBJECT" --output-root local/psc_sd
```

For frozen replay, add `--historical-manifest PATH`. It must include
`participant_id`, `policy_config_sha256`, `processing_script_sha256`,
and the expected contaminated frames, usable frames, retained design rank
and effective residual degrees of freedom for each condition, with
`rest_expected_` and `movie_expected_` prefixes. The default check validates
new-run map geometry, mask support, values and payload hashes. It does not
modify the processing record.
