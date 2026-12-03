# Proposition 3.19: reliability of empirical JS cores

The preprint's §3, Definition 3.18 and Proposition 3.19 are instantiated for a
fixed measurable score and measurable error set on a probability space. For a
finite data measure, the probability measure parameter is the normalized
measure in the paper. The formal statements do not assume independence
between the ordinary score and its error-masked version.

- `LearningDynamicsProp319.empirical_error_count` identifies the empirical
  CDF of the masked score (sentinel 2) with the empirical error mass. Population
  coverage and error mass are defined directly by the corresponding sets.
- `LearningDynamicsProp319.finite_sample_reliability` proves (9) and (10)
  with the exact radius on one measurable event whose complement has
  probability at most δ. The bound applies simultaneously to every cutoff
  τ and every eligible minimum coverage κ.
- `LearningDynamicsProp319.almost_sure_uniform_rate` proves the stated
  Big-O rate for successive finite prefixes of a single i.i.d. validation
  stream. Its proof uses the manuscript's δ_N = N⁻² schedule and
  Borel–Cantelli. The supremum is defined as zero when no cutoff is eligible.

`lake build` builds the original verification modules and this proof. Sharp
DKW is proved in `SharpDKW.lean` and imported, not assumed.
