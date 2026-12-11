# Stage 2 preprocessing

Supply the local eligibility CSV described in the QC documentation and set
the project root for relative derivative paths. Absolute paths are accepted.
The published policy preserves the original window [3,250) at TR 0.8 seconds,
censoring, design, spatial masks and numerical thresholds.

```sh
python scripts/preprocessing/stage_2/scripts/stage_2.py --subject "$SUBJECT" --manifest local/paired.csv --project-root "$PWD"
```

The CLI summarizes eligibility. For computation, call
`preprocess_participant(subject, config=policy)` with `cohort_qc_table`
and optionally `project_root`. Iterate `Participant.residual_blocks()`
to consume float64 residuals without writing a cleaned 4D image. The historical
bounded replay harness checked frozen source, receipts and participant maps.
It remains with the original research implementation and is independent of
ordinary preprocessing.
