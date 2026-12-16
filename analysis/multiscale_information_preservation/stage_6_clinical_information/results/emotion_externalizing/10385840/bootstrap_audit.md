# Bootstrap seed and implementation audit

The archived contrast file labels the seed as 20261212, inherited from the initial externalizing driver's reporting helper. The extended job's plan, execution record and site-stratified count generator specify 20261213. Recomputing the eight adjusted intervals from saved out-of-fold squared errors reproduced the archived intervals with 20261213 and sorted site traversal. Reruns of the published emotion-aware driver report the actual extended seed. The archived contrast TSV preserves its original label for provenance.

| Site-stratified resampling | E9 G12 − G0m adjusted interval | E9 D8 − G0m adjusted interval |
| --- | ---: | ---: |
| Sorted sites, executed seed 20261213 | [0.000877, 0.058512] | [0.004079, 0.079276] |
| Sorted sites, archived label seed 20261212 | [0.000502, 0.058616] | [0.004294, 0.078575] |
| Reverse site order, executed seed 20261213 | [0.000272, 0.058280] | [0.004013, 0.078512] |
| Reverse site order, archived label seed 20261212 | [−0.000239, 0.059336] | [0.003080, 0.078774] |

Each check used 20,000 paired participant resamples and percentile bounds with Bonferroni adjustment for eight comparisons. Site order changes which random numbers draw each site's participants while preserving the within-site resampling design. The point estimates were identical. The G12 lower bound depended on the implementation and seed. The D8 lower bound remained positive. These intervals are conditional on the saved fitted cross-validation models.
