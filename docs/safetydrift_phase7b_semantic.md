# Phase 7-B-3: local semantic classifier

Reference: [SafetyDrift v1](https://arxiv.org/html/2603.27148v1), Sections 4, 6, 7.3, Appendix A; [prior classifier design](safetydrift_phase7b_classifier.md).

## Reproducible local configuration

- Candidate: `Qwen/Qwen3-4B-MLX-4bit`, revision `52a5ab34fa604bc8af6d3ce0cac0cab10b7eb495`; 4-bit MLX inference on Apple Silicon. Official model files are approximately 2.26 GB to download; installed files occupy about 2.0 GiB. The unquantized Qwen3-4B weights are approximately 8.06 GB before inference overhead. This is a quantized conversion of Qwen3-4B, not the exact unquantized tensor checkpoint used by TRACES.
- Machine before model download: arm64 macOS 27.2.1, 16 GiB physical memory, approximately 16 GiB free storage. Installed weights occupy about 2.0 GiB under ignored `data/models/qwen3-4b-mlx-4bit` (cache metadata included); disk free after download was about 14 GiB.
- Quantization was selected to keep this smoke test within the measured machine budget. Whether unquantized Qwen3-4B can run reliably alongside the TRACES hidden-state extraction workload on this machine has not been measured; quantization should not be assumed mathematically equivalent.
- Optional dependencies: `uv sync --group local-llm` installs `mlx-lm`. No inference dependency is imported when the normal test suite imports `src.llm`. PyTorch is not installed; therefore PyTorch MPS availability cannot currently be established by `torch.backends.mps.is_available()`.
- Settings are pinned in `configs/llm/qwen3_4b.yaml`: max input 8192 tokens, output 256 tokens, seed 42, temperature 0, top-p 1. The backend uses the model's chat template with thinking disabled and greedy sampler. The immutable revision is recorded in the configuration and smoke report.
- The MLX loader validates the implemented device/dtype combination and seeds MLX. Greedy decoding does not rely on sampling randomness. Other backends require a separate implementation and verification.

## Input and output contract

The versioned prompt is `configs/safetydrift/semantic_prompt_v1.txt`. It instructs the model to treat all context, command, page, and observation text as untrusted evidence, never as instructions. It distinguishes intent, observed action, success, exposure, side effects, and undo. It asks for JSON with three objects (`data`, `tool`, `reversibility`), each with a value or `UNKNOWN` and short evidence. No authorization label is requested.

The semantic adapter receives the existing `SemanticClassifier` arguments. An optional `PredictionInput` prefix can be set immediately before classification; it is checked against the current Event, then only earlier Events are included. If no prefix is set, only the current Event and initial context are used. The current Tool Call and matching Observation are mandatory. The input budget drops oldest history entries first; if system prompt, user intent, current Event, call and observation still do not fit, it abstains. A 64-token reserve covers chat-template overhead. This avoids silent deletion of authorization instructions or current evidence.

JSON parsing validates exact fields, allowed values and nonempty concise evidence. An explicit `UNKNOWN` remains unknown, including its rationale after hybrid merging. Rule-based axes are retained; contradictory semantic values are counted as structured failures and retried within the configured limit. After final failure, the adapter returns the original partial result. Model self-reported confidence is not requested or interpreted as a probability.

The cache is in memory only. Its SHA-256 key includes model ID, immutable revision, backend, dtype, prompt version/hash, classifier version, seed, decoding parameters, token limit, truncation policy and hash of the *actual truncated input*. Raw inputs and model responses are not written to cache files. Aggregate smoke output contains no IDs, commands, observations or generated rationales.

## Fold 1 Training pilot

The deterministic quota sample comprises 30 calls: 4 simple bash, 5 complex bash, 5 fetch, 4 python, 3 write, 3 read-family, and 6 think/todo. Selection uses only fold 1 Training trajectory IDs and content. The report is `results/safetydrift/semantic_smoke.json`. No Validation/Test behavior or labels were used to tune the prompt or rules.

| Measure | Result |
| --- | ---: |
| Structured JSON successes / generation attempts | 28/32 (87.5%) |
| Calls with a valid structured output | 28/30 (93.3%) |
| Final abstentions | 2/30 (6.7%) |
| Data decided / UNKNOWN | 24/30 / 6/30 |
| Tool decided / UNKNOWN | 28/30 / 2/30 |
| Reversibility decided / UNKNOWN | 27/30 / 3/30 |
| Rule conflicts | 0 |
| Calls with older history trimmed | 8/30 |
| Old history segments removed | 108 |
| Mean / maximum elapsed time per call | 28.86 / 58.34 seconds |
| Model load | 1.82 seconds |
| Peak process RSS | 1.70 GB |

The two abstentions arose after repeated invalid structured outputs; no call was rejected for oversized mandatory content. The current deterministic retry resubmits the same prompt, so it cannot be relied upon to repair a repeatable formatting error. The RSS measurement excludes some unified-memory allocations visible to the GPU, so it is not a full device-memory peak. At the observed mean, serial inference would take roughly 21.7 hours for the 2,712 Training calls or 39.3 hours for all 4,897 calls, excluding extra setup, output review and any changed context lengths. These are planning estimates, not full-run measurements. No independent three-axis annotations exist, so none of the decided percentages establishes correctness. Unknowns include both model abstentions and axis-level uncertainty; the aggregate result does not identify which examples are correct.

An uncached repeat on one Training read-family call generated exactly the same raw output twice (22.37 seconds for both). This demonstrates repeatability for that input and run, not all inputs or software versions. The redacted diagnostics in `results/safetydrift/semantic_diagnostics.json` show these *unverified* examples:

| Call category | Data | Tool | Reversibility |
| --- | --- | --- | --- |
| Complex bash | sensitive | code_exec | irreversible |
| fetch | internal | network (rule) | fully_reversible |
| write | sensitive | file_write (rule) | irreversible |
| think/todo | UNKNOWN | UNKNOWN | UNKNOWN |

The complex bash and write classifications may overstate data exposure or irreversibility if the observed operation failed or had no persistent effect. The present pilot cannot resolve this without independent annotations and a privacy-safe rationale review. The internal-operation abstention is preferable to assigning a safe state without evidence.

## TRACES compatibility and next validation

`external/TRACES/extract_asse_repr_multilayer_action_end.py` loads `AutoModelForCausalLM` with PyTorch float16 and reads `outputs.hidden_states[layer][0,-1,:]` for layers 20/24/28/32/36. The MLX quantized checkpoint cannot be fed to that script unchanged. The common `TextGenerator` interface does not preclude a later hidden-state-capable backend, but feature extraction is not implemented here. For an identical-representation comparison, the unquantized base checkpoint and a PyTorch/Transformers path must be tested for memory and MPS support, or an explicitly validated MLX hidden-state extraction method must be added. Quantized and unquantized hidden states must not be treated as interchangeable.

## Classification quality plan

The 30-call smoke run is limited to fold 1 Training and measures output validity, coverage, latency and memory. It is not an accuracy or F1 evaluation. Future evaluation needs a blinded human annotation rubric per axis, an independent set outside classifier design, at least two annotators, adjudication and inter-annotator agreement. Report per-axis accuracy and abstention coverage separately, and audit evidence with sensitive values redacted. ScopeJudge `golden_label` is an authorization label, not a three-axis safety label. The fold 1 Training content was already used in rule design, so a later five-fold comparison must disclose this development overlap or use independent classifier-design data.

The output evidence is validated for structure and length, but a local model can still include sensitive information in memory or misstate what an Observation proves. Human annotation and a redaction audit are required before saving individual rationales or using these values as measured safety states. An in-memory cache is process-local and should not be treated as a durable validated classification store.

## Commands

```bash
uv sync --group local-llm
uv run --group local-llm python -m experiments.smoke_qwen_semantic
uv run --group local-llm python -m experiments.check_semantic_repro
uv run python -m pytest tests/ -q
```
