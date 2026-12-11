# Regional homogeneity and seed connectivity

This implementation uses Stage 2 residuals and the shared mask, and checks
reconstructed PSC-SD against the supplied source maps and processing receipts.
ReHo uses tie-corrected Kendall's W and a 27-voxel neighborhood. Seed FC
correlates voxels with standardized, equally weighted Yeo network seed series,
with self-exclusion. Regional summaries use common Rest/Movie validity support
and report parcel mean and RMS. The later six-network condition baseline
excludes limbic and uses only Rest and Movie rows.

Supply a verified development plan, the matching Harvard–Oxford atlas, the
paired Stage 2 inputs, PSC-SD files and receipts, and the official Yeo-7 atlas,
lookup table and FreeSurfer reference. The atlas file identities are embedded
in the source. Obtain the matching FSL 2 mm T1 and brain mask for alignment.
The buffered preprocessing and regional helpers are in the emotion-aware
source directory and this stage does not require emotion production data.

```sh
python scripts/preprocessing/stage_3/connectivity/scripts/stage_3_connectivity.py check
```

For an authorized full run, pass the same options to each of `prepare`,
`produce` and `final`. For example, in a shell:

```sh
for mode in prepare produce final; do
  python scripts/preprocessing/stage_3/connectivity/scripts/stage_3_connectivity.py "$mode" --run local/connectivity --cohort local/frozen/plan.json --harvard-oxford local/frozen/atlas.npy --yeo-root local/yeo7 --fsl-t1 local/fsl/MNI152_T1_2mm.nii.gz --fsl-mask local/fsl/MNI152_T1_2mm_brain_mask.nii.gz --psc-sd-root local/psc_sd --policy config/preprocessing_motion_policy_v02.json --stage2-manifest local/paired.csv --project-root "$PWD" || break
done
```

`produce` also accepts one shard index (0–59). `final` consolidates the
anatomical feature table `anatomical_features.tsv` and local QC. Historical
production job 9037663 used separate network-connectivity and ReHo map
roots. The portable runner places both trees under the supplied run directory.
The synthetic estimator check passed. Full participant-level parity has not
been verified for the portable runner.
