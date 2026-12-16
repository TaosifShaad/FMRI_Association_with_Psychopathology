# Development cohort and anatomical atlas

In this study, the cohort went from 627 accepted pairs to 488 development
participants, then 449 after nominal zero-shift MovieTP admission.
The 425-person subset used by selected emotion models additionally requires
both Positive and Negative representations. The tool projects the original
folds onto admitted development participants. It does not generate a new split
or load reserve images.

Supply authorized local copies of the frozen ISC configuration, original
split, accepted plan and Stage 2 manifest. The configuration contains the
source hashes, affine, atlas file hashes and ordered parcel labels, and timing
receipts keyed by participant ID. Receipts specify raw event and sidecar
paths/hashes, derivative run identity, site, timing metadata and the saved
admission decision. The split supplies development IDs and sites plus the five
outer and four inner train/validation partitions. The accepted plan supplies
`plan.cohort` rows with IDs and shared-mask hashes. The Stage 2 manifest
supplies IDs and chosen Movie paths. Keep all these inputs local.

Obtain the original FSL Harvard–Oxford cortical and subcortical
`maxprob-thr25-2mm` atlases and corresponding XML labels. Supply the pinned
versions that match the configuration hashes.

```sh
python scripts/cohort_preparation/scripts/prepare_cohort.py --config local/isc_config.json --split local/original_split.json --accepted-plan local/accepted_plan.json --stage2-manifest local/stage2_manifest.csv --project-root "$PWD" --mask-root local/psc_sd --atlas-root local/atlas_inputs --output-dir local/frozen --reference-plan local/original_isc_plan.json
```

If archived absolute paths have moved, pass `--original-root` to rebase them.
The command writes a private development plan and ordered 63-region atlas.
The optional reference verifies development roster, fold-role and atlas
identity. Exact reconstruction of the study's plan from these inputs has not been
demonstrated.
