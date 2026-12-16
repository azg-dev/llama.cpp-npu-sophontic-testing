# Sophontic 124M on Hexagon: test status

Status as of 2026-12-16. This is a route assessment and reproducibility plan, not an NPU benchmark report. The fixed-shape [exporter](export_sophontic_v1.py) is ready; no Hexagon inference run has been completed in this fork.

## Pinned inputs

- Backend source: `haozixu/llama.cpp-npu`, branch `htp-backend`, commit `57e34a34e0293894bd026280875703561c0106ef` (the upstream tip when this fork was created).
- Model: Sophontic Geometric Reasoner 124M, release `v1.0.0`, checkpoint `sophontic-reasoner-phase4b-step1000.safetensors`.
- Checkpoint SHA-256: `07ec2e4489b3bfdfaf5aa19e5b39221908ae73eae186ea2b7148fb35c78ce843`; size 652,181,176 bytes. The checkpoint is not included here.
- Source manifest: the model release identifies a GPT-2-family backbone with 12 layers, 12 attention heads, 768-wide embeddings, 1,024 positions, and float32 source weights. It maps the checkpoint to the custom PyTorch runtime, not a stock GPT-2 inference entry point.

## Why plain GPT-2 conversion is not an equivalent test

The released runtime adds the special latent-token rows and performs four latent feedback updates over four designated positions, then runs a fifth forward pass for the final answer readout. Each update copies a shifted hidden state into one latent slot. The final answer is selected from logits at a particular answer position. A single ordinary GPT-2 forward pass or a generic GGUF conversion does not preserve that request path. Any quantized or transformed copy must first pass output-parity checks against the release runtime.

## Route status

| Route | What the source establishes | Status for this exact checkpoint |
| --- | --- | --- |
| Custom HTP backend in this fork | Its current conversion notes list some Qwen and Llama models; it describes an older llama.cpp base and a separate HTP operator library. | Not run. The published converter does not list GPT-2 or the Sophontic latent-feedback runtime. A converter-only result would not establish equivalent inference. |
| Upstream llama.cpp Hexagon backend | The merged backend is marked experimental, names supported Hexagon generations and core operations, and lists tests on larger model families. | Not run. The upstream test list does not establish support for this 124M checkpoint or its five-pass latent readout. A custom runner and parity check would be required. |
| Qualcomm AI Hub / QNN | The Workbench documents real-device inference jobs and says the service is free to use. It is a separate runtime from either llama.cpp backend. | A fixed-shape export matched the release CPU reference on one official request. The first QNN compile attempt rejected int64 I/O; a retry with the documented `--truncate_64bit_io` option compiled successfully to QNN DLC with FP16 HTP precision for the hosted Galaxy S24. A profile-enabled inference attempt then failed because measured memory usage exceeded the device limit. A separate real-input job was submitted with profiling disabled and `compute_unit=npu`. AI Hub marked it failed: the runtime log shows the QNN HTP backend and graph loaded, then graph execution failed after a DMA transport error on the skel side (error 1100). No output or timing was returned. This does not establish a successful full-model run on Hexagon. |
| Existing CPU reproduction | The inference hub has a partial CPU-only reproduction of selected released items and held-out probes. | Context only. It is not an Android, Hexagon, or NPU result. |

## Test gate

1. Download only the pinned release asset and verify the SHA-256 above before loading it. The adapter `benchmarks/export_sophontic_v1.py` performs this check and writes a fixed-request `.pt2` graph, input arrays, and CPU reference logits.
2. Preserve the release tokenizer, special-token IDs, four latent slots, feedback update order, and final answer position.
3. Compare accelerator outputs with the official runtime on the same fixed prompts. Record any precision change and report mismatches rather than silently accepting them.
4. Time the full request path, including all five transformer passes. Record the model precision, sequence length, device/SoC, runtime and compiler versions, and peak memory.
5. Claim an NPU result only after device logs or profiler data show the intended graph ran on Hexagon without CPU fallback. Compilation alone is not a benchmark. QNN compilation alone is not an inference result.

## Artificial Analysis context, not a Hexagon result

The Artificial Analysis Tiny Open Source Models page covers models up to 4B. Its current rendered table shows 12 of 52 model entries. The rows below are the entries in that view whose reported **total** parameter count is strictly below 3B. Their values are the Artificial Analysis Progress Index v1, not the current Intelligence Index and not scores for Sophontic.

| Model | Total parameters reported | AA Progress Index v1 |
| --- | ---: | ---: |
| LFM3-1.7B | 1.7B | 229 |
| MiniCPM5-2B | 2.6B | 222 |
| Qwen3.5 2B (Reasoning) | 2.3B | 178 |
| LFM3-VL-2B | 1.9B | 174 |
| LFM2.5-2.6B | 2.7B | 172 |
| Exaone 4.0 1.2B (Reasoning) | 1.3B | 172 |
| Qwen3.5 2B (Non-reasoning) | 2.3B | 172 |

This is a filtered set from the visible table, not a complete extraction of all 52 entries. Entries labeled 3B or above are excluded from a strict `<3B` comparison unless their published total count is below 3B.

A separate MoE reference is MiniCPM5-15B-A2.5B: Artificial Analysis reports 2.77B active parameters per token and 15B total parameters, with Intelligence Index 11. Its current Intelligence Index version is v5.0.2. It is under 3B **active** parameters, not under 3B total parameters. Active-parameter count does not determine storage: the full 15B parameter set, KV cache, and runtime overhead matter, so this is not a phone-fit claim.

Artificial Analysis also publishes a separate mobile-phone program using its own quantized builds, task suite, llama.cpp runner, and physical phones. Those measurements are useful methodological context, but they are not directly comparable to a Snapdragon Hexagon result or to the Sophontic synthetic tasks. No Artificial Analysis score is assigned to Sophontic because it is not listed there.

## Sources

- Sophontic model release and checkpoint manifest: https://github.com/SophonticAI/Geometric-Reasoner-124M/releases/tag/v1.0.0 and https://github.com/SophonticAI/Geometric-Reasoner-124M/blob/v1.0.0/demo/models/manifest.json
- Sophontic latent-chain runtime: https://github.com/SophonticAI/Geometric-Reasoner-124M/blob/v1.0.0/demo/models/pytorch/holodiff/v5_chain_forward.py
- Existing CPU-only reproduction: https://github.com/azg-dev/inference/blob/main/docs/sophontic-124m-cpu-reproduction.md
- Custom HTP backend: https://github.com/haozixu/llama.cpp-npu/tree/htp-backend
- Upstream experimental Hexagon backend: https://github.com/ggml-org/llama.cpp/pull/16547
- Qualcomm AI Hub Workbench FAQ: https://workbench.aihub.qualcomm.com/docs/hub/faq.html
- Artificial Analysis Tiny models: https://artificialanalysis.ai/models/open-source/tiny
- MiniCPM5 MoE details: https://artificialanalysis.ai/articles/openbmb-s-minicpm5-15b-a2-5b-scores-the-highest-of-any-open-weights-model-under-4b-active-parameters and https://artificialanalysis.ai/models/minicpm5-15b-a2-5b
- Artificial Analysis mobile benchmark method: https://artificialanalysis.ai/articles/mobile-phone-intelligence-inference
