# Stage 5A source audit summary

This summary condenses the original `independent_audit_addendum.md` from the pre-atlas-correction baseline archive. The full report is an external Markdown input for Stage 5B replay. The public summary is for interpretation and the replay expects the original file.

- The independent connectivity audit rebuilt A10a ReHo and A10b six-network seed connectivity from the Rest and Movie source rows. It verified all required participant-condition groups and compared 786,272 finite feature values. The largest absolute discrepancies were 9.7 × 10⁻¹⁷ for ReHo and 1.0 × 10⁻¹⁶ for connectivity, with no eligibility mismatches. The reconstruction used the original threshold of at least 10 valid voxels and 50% parcel coverage and excluded the limbic seed from A10b.
- Within-person ordering and classification at a fixed 0.5 probability threshold are separate endpoints. The latter was much less portable across sites for several PSC-SD configurations. Use the [corrected cross-site table](atlas_orientation_correction_v01/9894342/corrected_cross_site_metrics.tsv) for atlas-aligned estimates.
- The archived anatomical sufficiency flag was a screening label. The baseline A5–A4 comparison did not establish equivalence. See the [corrected contrast and interpretation](stage_5a.md#primary-comparisons).
- The technical model used ten recording-quality and acquisition features. Residual degrees of freedom were descriptive. Their value was redundant with the usable-frame count in the frozen cohort.
