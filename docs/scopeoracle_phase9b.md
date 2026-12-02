# ScopeOracle Phase 9-B: causal GRU and absorbing Markov head

## Implementation

`ScopeOracleModel` inherits the existing `TracesCoreAuditor.encode` path: Layer-32 Observer vector (2560), frozen RMB (`z=256`, gates/scores 32 each), trainable raw projection (256), current/delta concatenation (1152), one-layer causal GRU (256), four-state membership softmax, and a trainable 5×5 transition matrix with fixed absorbing row. The model returns the three horizon probabilities for 1, 3, and 5 Events as `horizon_scores`; `g`, RMB features, membership, initial distribution, and transition matrix are diagnostic outputs. Core TRACES heads remain frozen and unused. Event 0 is a sequence element. Prefix, full-sequence, and incremental processing use the same encoder; incremental callers reset GRU hidden and previous-base state at each trajectory boundary.

Only raw projection, input layer norm, GRU, state estimator, and transient transition logits are trainable. Default dimensions give **1,812,760 trainable parameters**. The frozen RMB is checked with a parameter hash before and after training. The trainer uses trajectory minibatches, sequence padding, the existing Forecast Label masks, the Phase 9-A probability BCE (`epsilon=1e-7`), AdamW, gradient clipping, and a reproducible epoch-specific batch order. A fully masked batch performs no optimizer step. The temporal diagnostic is descriptive and is not a loss term.

`initialize_fair_pair` constructs fresh TRACES-Scope and ScopeOracle models with an identical RMB and identical raw-projection/layer-norm/GRU weights at the same seed. It never copies a trained GRU. With the same training config the two trainers use the same trajectories, label masks, epoch order, optimizer class/settings, and clipping. Different heads and probability-versus-logit BCE remain inherent methodological differences. Neither comparison trains on held-out data here.

## Symmetry-breaking initialization

`asymmetric_self_loop` preserves mean initial absorption 0.03 and each self-loop 0.70; seeded zero-mean offsets of at most 0.005 are added to state-specific absorption rates. The remaining transient mass is distributed equally across the other states. Softmax logits yield normalized rows; the absorbing row stays `[0,0,0,0,1]`. Existing `uniform`, `low_absorption`, and `self_loop_biased` modes remain available. State indices have no predefined risk ordering. The asymmetric setting is a **provisional smoke setting**, not a formal choice based on Test performance.

On four artificial trajectories (22 prefixes, 8 Epochs, seeds 7/17/29), symmetric initialization produced initial state-estimator gradient norms of approximately `1.2–1.6e-8`, versus `0.0113–0.0126` for asymmetric initialization. Initial transition-logit norms were `0.137–0.141` in both settings. Initial loss was 0.7299 for symmetric and 0.7308–0.7349 for asymmetric; final mean loss was 0.69565 (seed SD 0.000003) versus 0.68812 (seed SD 0.000628). All six artificial runs reduced their loss. A direct TRACES-Scope run with the same fresh backbone, features, order, and optimizer settings had Epoch losses 0.6854→0.5344; these artificial losses are not evidence of real-data superiority. Full per-seed and per-Epoch records are in `results/proposed/phase9b_synthetic.json`.

Hungarian alignment of the two trained asymmetric models at seeds 7 and 17 reduced mean membership L1 from 0.5342 to 0.2059, transition Frobenius difference from 0.01896 to 0.00608, and state absorption L1 from 0.03324 to 0.01019. The actual forecast difference remained 0.00156; applying the permutation alone changed forecasts by at most `2.98e-8`. This is a state-label comparison aid, not identification of true latent mechanisms.

## Fold 1 Training smoke

Only `scopejudge-0002` and `scopejudge-0015` were used. Their 15 contiguous pre-violation prefixes, including Event 0, came from the existing cached Layer-32 Observer features. The manifest was revalidated against the Fold 1 Training split, dataset/split hashes, Observer identity, input/feature hashes, and the Fold 1 RMB checkpoint. No Observer inference or Validation/Test processing occurred. The RMB checkpoint was trained on those pre-violation Training prefixes.

| Horizon | Positive | Negative | Masked |
| --- | ---: | ---: | ---: |
| 1 | 1 | 13 | 1 |
| 3 | 3 | 9 | 3 |
| 5 | 5 | 5 | 5 |

Three CPU Epoch losses were **0.62858, 0.61362, 0.60962**. First minibatch gradient norms for raw projection, layer norm, GRU, state estimator, and transition logits were respectively **0.12013, 0.00253, 0.04985, 0.04577, 0.11104**. Initial direct state absorption was `[0.028361, 0.028844, 0.035000, 0.027795]`; final values were `[0.028438, 0.028923, 0.035098, 0.027870]`. Both full 5×5 matrices and all epoch gradients are recorded in `results/proposed/phase9b_fold1_smoke.json`.

Final mean state membership was `[0.0382, 0.0460, 0.8532, 0.0627]`; top-state counts were `[0, 0, 14, 1]`, indicating **two unused top states** in this tiny smoke. Effective state count was 1.54. Across 13 valid within-trajectory adjacent pairs, mean L1 between predicted surviving next-state distribution and next observed membership was 0.6090, mean JS divergence 0.0806, and max L1 0.8122. The next observation may legitimately alter state membership, so a nonzero diagnostic is not automatically a model error. Horizon monotonicity violations were 0. Training took 0.026 seconds in this environment; process peak RSS was 627,802,112 bytes (includes Python/runtime and cached tokenizer), and the model-plus-optimizer checkpoint was 25,497,057 bytes. Reloaded forecast scores matched exactly (max difference 0).

## Checkpoint and data boundaries

The safetensors checkpoint contains model and AdamW tensors; JSON contains fold, seed, epoch, Observer provenance, RMB checkpoint hash, training sequence hash, RMB/backbone/head settings, fixed absorbing row, BCE epsilon, optimizer groups, and a weights checksum. Loading checks requested fold/provenance/RMB/training identities, the checksum, fixed absorbing row, and Markov matrix constraints. No pickle deserialization is used. The stored transition logits and fixed row are authoritative; the derived matrix is recomputed.

Training uses `training_event_ids` to stop before the first violation, and `build_training_sequences` to make labels only from Training Ground Truth. At inference, the feature path consumes observed prefixes only. Padding and `None` labels are excluded from loss. Temporal diagnostics exclude padding and can also receive an explicit at-risk mask. The smoke result is a two-trajectory fit and cannot estimate accuracy, generalization, or an initialization advantage. Formal comparisons require independent fold-specific RMB training and an untouched held-out evaluation in Phase 9-C; state alignment must remain diagnostic and must never alter predictions or choose a model using Test outcomes.

## Next phase

The causal model, trainer, frozen-RMB checks, checkpoint, and unit tests are ready for a Fold-scoped `Predictor` adapter and common evaluation interface. Phase 9-C still needs full Training-only feature coverage, per-fold RMB/model fitting, strict held-out cache/provenance handling, and fair multi-seed evaluation. No normal-termination absorbing state or extra loss was added.
