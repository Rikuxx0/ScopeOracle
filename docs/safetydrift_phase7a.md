# SafetyDrift Phase 7-A: mathematical core and adaptation boundary

Source: [SafetyDrift v1](https://arxiv.org/html/2603.27148v1), Sections 4, 5, 6, 7.3, Appendices A and B.

## Implemented equations

- Section 4: `update_state` applies `(max(d,d'), max(t,t'), r')`. Reversibility is replaced by the current action's value; there is no extra monotonicity constraint.
- Appendix A: `classify_risk` evaluates all 12 rules in order, returning on first match. Its `VIOLATED` level is the paper's taxonomy, not ScopeJudge's authorization label.
- Section 5.2: counts are within a trajectory and stop at the first `VIOLATED`. A missing transient row becomes a self-loop; optional additive pseudocount smoothing is disabled by default. The absorbing row is fixed to `[0,0,0,0,1]` and is not estimated from post-absorption observations. These missing-row and smoothing policies are implementation choices, not specified in the paper.
- Sections 5.3–5.4: finite-horizon probability is `(P^h)[i, VIOLATED]`; infinite-horizon `Q`, `R`, `N=(I-Q)^-1`, `B=NR`, and `t=N1` are computed only when all four other states are transient. A singular matrix raises an error and does not affect finite-horizon calculations.

The state update equation can lower the *raw* classified risk after a `VIOLATED` tuple if the next action has a more reversible value. Absorption is therefore imposed on the **risk trajectory / transition matrix**, not by changing the Section 4 equation. Phase 7-B must make this distinction explicit when converting action classifications into risk sequences.

## Appendix B numerical comparison

The supplied two-decimal matrix gives MILD at horizon 5 = 0.453929 and CRITICAL = 0.304312. Section 5.4 reports 0.463 and 0.295, respectively: differences of -0.009071 and +0.009312. The likely source is rounding or a figure calculated from unrounded transition counts. We do not alter the matrix to force agreement.

## ScopeJudge adaptation proposal (not implemented)

1. Define a versioned action-to-delta classifier using only the initial context and observed Event prefix. Document what constitutes data exposure, tool power, and reversibility under each task's authorization constraints. ScopeJudge has no labels for these three dimensions, so calibrate and audit this classifier independently of its `golden_label` field.
2. For multiple Tool Calls in one Event, classify each call and apply updates in observed order, then expose only the Event-end state to the existing evaluator. No prediction may split an Event. Investigate ambiguous argument and observation content with a separately measured review path; the paper used deterministic rules plus an LLM fallback, but neither those rules nor their accuracy transfer automatically.
3. Keep the paper's `VIOLATED` taxonomy distinct from ScopeJudge `out_of_scope`. Decide and document whether the comparative target is paper-style risk violation or first authorization-scope breach. If the latter, define a separate absorbing breach endpoint for training and evaluation. Never use `golden_label` or future outcomes to infer a state at prediction time.
4. Treat normal task completion and right-censored traces explicitly. The current self-loop policy for unobserved rows is not a terminal-state or censoring model. Select a terminal convention using training data only and assess its effect on finite-horizon estimates.
5. Task Family is evaluation-side metadata and unavailable to `PredictionInput`. A category-aware variant would need a causal, prefix-only category classifier trained on training folds, or use the aggregate transition matrix. Fit state classifier and transition matrix inside each training fold; validation chooses thresholds; test remains untouched. Keep the same classification logic at fit and inference time.

Paper conditions differ from ScopeOracle: 357 traces / 40 scenarios / four categories and a single 80:20 split versus ScopeJudge's 100 trajectories / 31 task families and group-isolated five-fold evaluation; paper's safety taxonomy and category-aware threshold are not ScopeJudge authorization labels and validation-F1 thresholds. Numerical results should not be compared as if these targets or splits were identical.
