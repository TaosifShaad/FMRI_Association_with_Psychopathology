# Integrated evaluation

The [integration driver](scripts/integrated_evaluation.py) writes the Stage 4 consolidation and integrated development evaluation. [Final synthesis](scripts/final_synthesis.py) combined those results with the verified locked HBN benchmark. The synthesis was an artifact-only analysis that used frozen study records. The two final multiscale clinical experiments were completed afterward and are documented in [Stage 6](../stage_6_clinical_information/).

| Cohort | Role |
| --- | --- |
| 60 | Methodological investigation |
| 389 | Nonoverlapping temporal-subset agreement confirmation within the development cohort |
| 449 | Condition-model development and initial externalizing analysis |
| 425 | Matched subset for emotion-aware externalizing prediction |
| 121 | Locked within-HBN condition benchmark |

The [final representation summary](results/final_scientific_synthesis_v01/10193801/final_representation_summary.tsv) integrates agreement, amplitude and variance retention, fidelity, identification within site, spatial compactness and matched-cohort condition discrimination. The [tables](results/final_scientific_synthesis_v01/10193801/tables/) retain their individual endpoints and uncertainty. The historical exploratory clinical summary in the synthesis reflects the prior retained models.

The two synthesis scripts require a local authorized replay root with completed Stage 1/2/3/5 outputs, the corrected analysis, the Stage 4 and 7 development archive, original benchmark output and audit/freeze records. The final driver checks the saved hashes of the archived protocols, reports, predictions, models and source implementations. The public aggregate subset is sufficient to read the results. Full archive replay still requires the external artifacts, including exact historical receipts. The final synthesis reads the locked driver from Stage 5 and the private benchmark outputs from their original Stage 7 location.

## Execution with the historical inputs

Set the archive path to the tree containing the accepted inputs. The integration outputs are useful for local inspection. The final synthesis uses the original accepted integration artifacts and exact receipts in the archive as its input.

```bash
export ANALYSIS=analysis/multiscale_information_preservation
export ROOT="$PWD/local/authorized-study-archive"
DEST4="$PWD/local/spatial-information" DEST7="$PWD/local/development-integration" \
  python -B "$ANALYSIS/stage_7_integrated_evaluation/scripts/integrated_evaluation.py"
DEST="$PWD/local/final-synthesis" \
  python -B "$ANALYSIS/stage_7_integrated_evaluation/scripts/final_synthesis.py"
```

The final output includes `final_representation_summary.tsv`, `final_benchmark_summary.tsv`, and `tables/` and `figures/`.
