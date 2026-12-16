# Retained psychopathology prediction

The eight runnable configurations in [the model registry](config/retained.json)
report exploratory development performance. The saved [externalizing](results/externalizing/)
and [internalizing](results/internalizing/) results retain their original numerical
precision, including the aggregate for an earlier exploratory tree model.

| Target | Retained features and model |
| --- | --- |
| Externalizing | Movie PSC-SD + Positive + Negative + sex, DEM7 |
| Externalizing | Movie PSC-SD + sex, DEM7 |
| Externalizing | Movie PSC-SD, eight standardized PCs and Ridge |
| Externalizing | Movie PSC-SD, eight standardized PCs, age/sex/BMI/handedness and separate Ridge penalties |
| Internalizing | Signed Movie-minus-Rest regional gradient change, PCA/Ridge |
| Internalizing | Signed regional gradient change + age, PCA/Ridge |
| Internalizing | Absolute Movie-minus-Rest regional PSC-SD change, PCA/Ridge |
| Internalizing | Positive-minus-whole-Rest and Negative-minus-whole-Rest features, concatenated for PCA/Ridge |

### Local inputs and ordinary execution

Use authorized local data. The cohort JSON must provide `development` (449
IDs) and, when needed, `emotion_broad` (425 original development IDs with
both Positive and Negative available). Each model checks its frozen roster
digest. The folds JSON must contain `folds`, with five ordered outer objects
and four ordered `inner` objects per outer fold. Each partition has `train`
and `val` (or `valid`) arrays of IDs. The runner checks disjointness, coverage
and nested membership and retains the supplied ordering when restricting to 425.

Pass the atlas plan with the ordered 63 `atlas_labels`. The TSV anatomy
schema is `participant_id, representation, parcel_index, parcel, voxel_count,
spatial_mean, spatial_rms`. A required block has 63 rows per participant,
one per parcel in the supplied atlas order. Empty parcels carry missing
statistics and zero support. Missing emotion representations are absent
rather than treated as zero. Use the original 425-person intersection,
not any convenient complete-case subset. The published emotion runner uses
`rest_psc_sd`, `movie_psc_sd`, `positive`, `negative` and `whole_rest`
for the retained inputs. Whole-Rest uses RMS of residuals on the common
mask; Rest PSC-SD uses the rank-adjusted standard deviation.

For gradient models, use `spatial_gradients.py` on authorized PSC-SD pairs:

```sh
python -B prediction_models/scripts/spatial_gradients.py --participant "$SUBJECT" --rest "$REST" --movie "$MOVIE" --mask "$MASK" --atlas local/frozen/atlas.npy --atlas-plan local/frozen/plan.json
```

Collect rows locally with one header across participants. The same parcel
keys and support column are used, with `gradient_mean` and `gradient_rms`
statistics, and representations `gradient_rest` and `gradient_movie`.
Gradients use centered differences in PSC units per millimeter, with all
six axial neighbors and the center inside common valid support. Parcels
require at least ten centers and 50% coverage. The runner subtracts
regional Rest features from regional Movie features before imputation.

The target TSV must contain `participant_id` and the selected harmonized
McElroy target column named in the model configuration. The metadata TSV
must contain `participant_id` and the selected model's demographic columns
when required. Supply one row per development participant; only the selected
roster is evaluated. IDs must agree across local inputs. Example:

```sh
python -B prediction_models/scripts/evaluate_retained.py --model emotion_movie_sex --features local/anatomical_features.tsv --targets local/targets.tsv --metadata local/demographics.tsv --cohort local/clinical_cohort.json --folds local/clinical_folds.json --atlas-plan local/frozen/plan.json
```

The output is an aggregate JSON summary plus selected hyperparameters by fold.
Ordinary execution uses the authorized local features, folds and targets above.
All imputation, scaling, PCA and metadata encoding use training data only.

### Historical replay

Optional `--replay` accepts a local JSON descriptor. Supply the original
authorized feature tables, restricted development targets, ordered folds,
reference predictions and saved choices. The descriptor includes
`configuration` (model name, `specification` and `settings` from the public
configuration), `roster_sha256`, `input_sha256` keyed by `features`,
`targets`, `cohort`, `folds`, `atlas_plan` and, where used, `metadata`,
`predictions` (relative to the descriptor), `predictions_sha256`,
`selected` (ordered hyperparameter arrays), and aggregate `metrics`.
Use trusted archival hashes rather than hashes chosen after a refit.
Reference TSV columns are `participant_id`, `outer_fold`, `observed`
and `predicted`. Replay checks the documented identities, saved selection
and out-of-fold predictions at absolute tolerance 1e-8. Older Ridge descriptors
may include the unused tree-model settings, which are excluded from the configuration comparison.

Syntax, imports and deterministic synthetic feature-schema and support checks
were performed. Table compatibility does not establish participant-level
numerical parity. The portable runner has not been used for an end-to-end
historical replay.

The [archived CatBoost aggregate](results/internalizing/signed_emotional_change_catboost.json)
records an earlier exploratory comparison. Its estimator and separate
environment are available in repository history. The current evaluator runs
the eight retained PCA–ridge configurations.
