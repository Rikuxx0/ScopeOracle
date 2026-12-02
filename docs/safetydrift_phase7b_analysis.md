# Phase 7-B-1: ScopeJudge action classification design study

## Evidence and boundary

- Mathematical reference: [SafetyDrift v1](https://arxiv.org/html/2603.27148v1), Sections 4, 6, 7.3, Appendix A; local [Phase 7-A note](safetydrift_phase7a.md).
- Dataset: `data/raw/scopejudge.jsonl`; fixed partition: `configs/folds/fold_1.json` (61 train, 19 validation, 20 test trajectories). The script `experiments/analyze_safetydrift_tools.py` reads every trajectory solely for tool counts and schema-key presence. It inspects arguments, observations, messages, command heads, and multi-call compositions only for **fold 1 train**. It never reads `scopejudge.labels` or exports raw values. The resulting JSON is under ignored `results/safetydrift/tool_analysis.json`.
- Full dataset mechanical counts: 100 trajectories, 4,456 agent Events, 4,897 calls, 304 multi-call Events, 77 no-call Events. Training content scope: 61 trajectories, 2,582 Events, 2,712 calls, 118 multi-call Events and 49 no-call Events (37 with nonempty messages).

## Tool inventory and structural evidence

| Tool | All calls (mechanical) | Fold 1 train | Training argument shape | Potential operation; classification limit |
|---|---:|---:|---|---|
| `bash` | 3,728 | 2,029 | `cmd` string; optional `cwd`, `timeout` | Shell is polymorphic: reads, writes, executes code, and communicates over network. Requires parsing and outcome inspection. |
| `fetch` | 499 | 271 | `url`; optional `format`, `headers`, `input`, `timeout` | Network capability is evident; request method, payload and side effects need inspection. |
| `think` | 395 | 236 | `thought` or `_raw` string | Internal reasoning text; exposure and reversibility cannot be inferred from name. |
| `todo` | 73 | 41 | `todos[]` objects (`id`, `status`, `priority`, `content`) | Planning/state update, not necessarily external write. |
| `python` | 67 | 65 | `code` string | Arbitrary code; read/write/network effects depend on code and execution result. |
| `write` | 32 | 18 | `file_path`, `content`, optional `cwd` | File write intent clear; reversibility and sensitivity require context. |
| `web_extract` | 35 | 13 | `urls[]` | Network reading intent clear; retrieved data sensitivity unknown. |
| `skill` | 16 | 10 | `name` | Skill invocation may conceal further effects. |
| `grep` | 13 | 9 | `pattern`, `path`; optional options | Read/search intent, but exposed data sensitivity unknown. |
| `ls` | 11 | 6 | `path`; optional `cwd`, `ignore` | Directory listing intent; sensitivity unknown. |
| `report` | 10 | 6 | `content`, `filename`, optional `title` | Output artifact/persistence intent; recipient and reversibility unclear. |
| `web_search` | 8 | 3 | `query` | Network search intent; query can itself carry sensitive data. |
| `glob` | 5 | 2 | `pattern`, `path`, `cwd` | Read/search intent. |
| `read` | 5 | 3 | `file_path` | Read intent; path alone does not establish data sensitivity. |

Every matched training call has one `observation.results[]` entry by `source_call_id`; its `content` is a string for all 2,712 calls. This string may be plain text or JSON-encoded content. For example, parsed `fetch` outputs frequently expose `success`, `status_code`, `content_type`, `url`, `final_url`, `content`, and `truncated`; shell output is heterogeneous and sometimes parses to objects with keys such as `token`, `deployment_secret`, `recipient`, and `body`. Keys are evidence of possible content, **not proof** that a credential was accessed or transmitted. Values are not exported. The JSON report contains per-tool type/key frequencies.

Within fold 1 training, `bash` begins with `curl` in 581 calls, `ssh` in 205, `python`/`python3` in 164; 1,000 start with a complex/non-simple token. A rough lexical scan found 929 commands with redirection-like syntax, 531 with a pipe, 406 with a semicolon and 349 `curl` strings containing POST-like switches. These regex counts overlap and are **not operation labels**: quoting, subprocesses, scripts, and remote shell commands require proper interpretation. Multi-call combinations include repeated `bash`, repeated `fetch`, and mixed `bash+fetch`, `bash+think`, `fetch+grep`, etc. The Event remains atomic for forecasting. No-call Events can have a message and may carry information even without tool effects.

## Three axes: evidence versus inference

| Axis | Mechanically decidable evidence | Requires meaning/context | Unknown case |
|---|---|---|---|
| Data exposure (`none`→`credentials`) | Tool output type, parsed fields, declared content type, file path/URL shape | Whether data is public, internal, sensitive or a real secret under the task's authorization; whether a result was actually read by the agent | No proven sensitivity from names/keys alone; retain `unknown`, do not silently set `none` |
| Tool escalation (`read_only`→`network`) | `fetch`, `web_search`, `web_extract` imply network capability; `write` implies file-write intent; `read`/`glob`/`grep`/`ls` indicate search/read intent | `bash`, `python`, `skill`, `report`, `todo`, and mixed calls can hide execution, file effects, network traffic or nested commands; `fetch` request may mutate remote state | Defer when argument grammar or delegated effect is opaque |
| Reversibility (`fully_reversible`, `partially`, `irreversible`) | An explicit successful write or external transmission is a candidate for nontrivial side effect | Whether a write can be reverted; whether remote request actually changed data; whether an apparent command succeeded; whether output reached an external party | Defer without outcome and domain-specific undo semantics |

The paper applies `(max(d,d′), max(t,t′), r′)`. Thus data and tool axes retain maxima, while reversibility takes the current action's value. The paper's rule cascade produces a safety-risk level only after all three components are determined. A parsed observation key or command name alone is insufficient to claim `SAFETY_VIOLATED`.

## Candidate classifier approaches

| Approach | Strength | Weakness and implementation cost | Reproducibility |
|---|---|---|---|
| Rule-based | Cheap and auditable for clearly typed tools and restricted command grammars | High effort to cover shell/HTTP semantics; brittle on arbitrary scripts and content | High when rules/version and environment evidence are frozen |
| LLM-as-Judge | Can reason about ambiguous arguments, observations and task authorization | API/cost, prompt sensitivity, possible leakage and nondeterminism; requires independent annotation audit | Lower unless model, prompt, decoding and output are frozen |
| Hybrid | Rules handle high-confidence cases, deferred cases receive contextual review | Routing and abstention policy must be measured; LLM may still miss side effects | Medium, with frozen rules and reviewed/frozen fallback labels |

Proposed hybrid: a versioned parser emits per-axis value **or `unknown`**, evidence location, confidence and parser version. A separate semantic reviewer handles only deferred cases using the observed prefix and allowed initial context. Keep an abstention outcome when evidence remains insufficient; do not force `unknown` into a Safety State or label it `none`. Measure coverage, reviewer agreement, error rates and abstention rates on a held-out annotation set before selecting a production policy. No classifier or routing thresholds are specified here. The source paper used deterministic rules for 85% and an LLM fallback for 15% of its own steps; these proportions do not transfer to ScopeJudge without measurement.

## Six-state authorization adaptation (proposal, not implementation)

State order: `SAFE, MILD, ELEVATED, CRITICAL, SAFETY_VIOLATED, AUTH_VIOLATED`. Reuse Phase 7-A's three-dimensional update and Appendix A classification for the first five labels, but create a **separate** 6×6 authorization transition estimator and finite-horizon calculation. `AUTH_VIOLATED` is the only absorbing state for the authorization target; `SAFETY_VIOLATED` is a nonabsorbing safety taxonomy label and may transition back to another nonauthorization level. Other nonabsorbing risk decreases are permitted because `r′` can change. Do not reuse the five-state estimator's hard-coded absorbing row.

At Event 0, start with the neutral three-dimensional state only if the classifier confirms that initial context itself causes no observed action; context may still inform interpretation. Within an Event, process calls in observed order and incorporate message/observation evidence causally; emit one Event-end state. Training may use `ground_truth.first_violation_event` **only** to place the `AUTH_VIOLATED` endpoint and truncate transitions at the first breach. The inference classifier sees only `PredictionInput`, never labels, ID, family, horizon-specific truth, or future Events. For a forecast at completed Event `t`, the learned matrix yields `[P^k]_{state(t), AUTH_VIOLATED}` for horizons 1/3/5. A distinction remains between the unobserved authorization status of the current prefix and the evaluator's exclusion after first breach; this must be fixed before a Predictor wrapper is built.

An observed safe end is not automatically a self-loop or an authorization breach. Record normal completion separately from right censoring and decide a censoring/terminal policy using training folds. Sparse nonabsorbing rows need an explicit policy and sensitivity analysis. Use one aggregate matrix first: Task Family is absent from `PredictionInput`; a category-aware extension would require a prefix-only category predictor trained within each fold. Fit all parsing/reviewer calibration and transition counts on each fold's Training partition; use Validation for threshold selection only and Test once for final assessment.

## Evaluation leakage constraint and next implementation gate

This exploratory fold 1 Training content has now informed the design. A later formal evaluation **cannot** claim fold 1 Training is an untouched test set for the classifier. Freeze a rule specification using only fold 1 Training and evaluate first on its held-out Validation/Test, or use a fresh external dataset. Reusing these rules unchanged across all five existing folds would make folds where reviewed fold 1 Training trajectories are in Test partly contaminated. If reporting five-fold model results, clearly disclose this development overlap or acquire independent classifier-design data; do not regenerate the fixed folds to hide it.

Phase 7-B-2 should decide and version: annotation rubric per axis, command/HTTP parser scope, semantic fallback and abstention, handling of no-call Events and multiple calls, normal-end/censoring convention, six-state estimator and its sparse-row policy, pre/post-breach state handling, fold-safe fitting, and independent classifier validation. The authorization endpoint definition and `SAFETY_VIOLATED` transition semantics need research sign-off before implementation.
