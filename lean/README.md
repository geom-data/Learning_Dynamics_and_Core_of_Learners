# Laws of Learning Dynamics in Lean

Companion formalization of Inkee Jung and Siu Cheong Lau,
[*Laws of Learning Dynamics and the Core of Learners*](https://arxiv.org/abs/2602.05026v2).
The [standalone statement map](Learning_Dynamics_Verification_Map_All_Checked.html) covers 22
theoretical entries: all checked. It gives the original and revised TeX line references and describes the representations and hypotheses actually used by Lean. Remarks and experiments are out of scope.

## Build

Install Git and [Elan](https://lean-lang.org/install/), then run:

    lake exe cache get
    lake build

The lockfile pins Lean 4.24.0 and Mathlib revision
f897ebcf72cd16f89ab4577d0c826cd14afaafc7. Warnings are treated as errors.
The default entry point is LearningDynamicsComplete.lean. Its audit and the
module-level audits are recorded in AXIOM-AUDIT.txt. No user axioms or admitted
proofs are used.

## Main completed proofs

Definition 3.10 is represented in EnsembleProcess.lean using the integral of the native stage losses, not a separate loss field.

- **Theorem 2.8** (SingleModelLaw.lean): entropy convergence for an actual
  infinite sequence of models, with at least two native labels per stage.
  The extracted subprocess preserves nested domains and decreasing loss.
- **Proposition 2.9** (SelectedCalibration.lean): a prediction-selected
  measurable set inherits calibration from the original domain; the
  normalized accuracy identity and entropy bounds follow.
- **Theorem 3.14** (ExactCore.lean): both mass bounds with the explicit
  inverse-envelope minimum over 2 through C, and the convergence statement.
  Each head retains its native loss and entropy normalization. The theorem
  needs the pointwise overlap bound; the paper's global active-model cap
  implies it.
- **Proposition 3.19** (Prop319.lean): equations (9) and (10) on one measurable
  event with the exact confidence radius, and the almost-sure uniform
  O(sqrt(log N/N)) rate. Sharp DKW is proved, not assumed. See
  [the Proposition 3.19 note](PROPOSITION-3.19.md).

- **Proposition 3.16** (EnsembleCalibration.lean): both accuracy estimates from constituent calibration; the limiting corollary is also checked.
- **Definition 3.18** (EmpiricalCore.lean): population and empirical accuracy are partial at zero coverage as in the manuscript. Assigning one there gives the total form used by the bound.
- **Definitions 4.1 and 4.2** (LifelongFormal.lean): realized-path recurrences and retention conditions together with environment-dependent sample laws. No independence across stages or existence theorem for those paths is asserted.

Earlier results and representations are in LearningDynamics.lean,
LearningDynamicsSupplement.lean, and LearningDynamicsVerification.lean.
SharpDKW.lean and its imported modules implement the sharp concentration proof.
The proof of the sharp uniform case follows the reverse-martingale approach
of [Le Boudec (2026), arXiv:2607.04387v1](https://arxiv.org/abs/2607.04387v1),
with a direct common-tilt argument in place of minimax.

This private release does not select a public software license.
