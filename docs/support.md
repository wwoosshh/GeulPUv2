# What GeulPU runs — environments, architectures, formats and models

<!-- geulpu-doc v1.0.10 2027-01-02 v0.23.0 2026-11-10 73a2e9111c19e6ad -->
<p><sub>Doc version <b>v1.0.10</b> · 2027-01-02 · <a href="versions.md">Version index</a> · First seen v0.23.0 (2026-11-10)</sub></p>

**[한국어](../지원범위.md)** · [README](../README.md) · [User guide](user-guide.md) · [Glossary](glossary.md)

This page lists, in tables, **which environments** (OS and GPU) GeulPU runs on and **which model architectures, weight formats and
model files** it runs there. These tables cover v1.0.10. Some formats work only with the specific combinations listed below. The tables come from the engine's architecture registry ([구조/등록.gl](../구조/등록.gl) and
each architecture's `엔진.gl`), the app's model list ([앱/data/models.json](../앱/data/models.json)) and the check records
([문서/0.26.0.md](../문서/0.26.0.md), [문서/0.25.0.md](../문서/0.25.0.md), [문서/0.24.0.md](../문서/0.24.0.md) and others).

[Environments](#1-environments--os-and-gpu-backend) · [Architectures](#2-architectures--what-each-model-family-gets) ·
[Formats](#3-weight-formats--per-environment) · [Model list](#4-model-list--files-the-app-downloads) ·
[Memory](#5-by-graphics-memory-and-ram) · [Not yet](#6-not-yet-supported) · [Checked hardware](#7-checked-hardware)

✓ means supported, — means not yet.

### v1.0.10 · Spark-X 4B

| XHToken GGUF | Embedding and output | Head gate and attention output | Logits matching the CPU reference |
|:--|:--|:--|--:|
| [X2.5 4B Q4_K_M](https://huggingface.co/XHToken/Spark-X2.5-4B-GGUF/blob/54bbe6ab3cecc6e75d3890380dbd77e142b3627d/Spark-X2.5-4B-Q4_K_M.gguf) | Shared Q6_K | Q4_K · Q4_K | 3,145,728 / 3,145,728 |
| [X2.6 4B Q4_K_M](https://huggingface.co/XHToken/Spark-X2.6-4B-GGUF/blob/0a9d1b456a1d36262a7f2bf2196ca9458ce5b314/Spark-X2.6-4B-Q4_K_M.gguf) | BF16 · Q8_0 | BF16 · Q8_0 | 3,145,728 / 3,145,728 |

On one 16 GB V100, CUDA exact mode ran all 36 layers. Generation and KV matched across input splits and repeats.
Inputs of 524 and 1,036 tokens crossed the window and reduction boundaries. We checked repeated chat and compared standard and streaming arithmetic replies.
Other sizes and conversions remain untested. Vulkan, fast mode and speculative decoding are unsupported.
[Verification log](../문서/모델지원작업.md)

### v1.0.9 · LiquidAI LFM2.5-8B-A1B

We tested CUDA exact mode on one 16 GB V100.

| LiquidAI file | Embedding and output | Experts | Generation and KV | Logits matching the CPU reference |
|:--|:--|:--|:--|--:|
| [Q4_K_M](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/blob/49c14831707011e64d70b2ebd8462ba08d608434/LFM2.5-8B-A1B-Q4_K_M.gguf) | Q6_K | Q4_K · Q6_K | All 24 layers matched | 3,072,000 / 3,072,000 |
| [Q8_0](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B-GGUF/blob/49c14831707011e64d70b2ebd8462ba08d608434/LFM2.5-8B-A1B-Q8_0.gguf) | Q8_0 | Q8_0 | All 24 layers matched | 3,072,000 / 3,072,000 |

The first two layers use dense FFNs. Each of the remaining 22 layers selects four of 32 experts per token.
With one slot and a 1,024-token context, three prompts gave repeatable answers. Streaming and standard arithmetic replies matched.
We did not test other sizes or conversions. Vulkan and fast mode are unsupported.
[Verification log](../문서/모델지원작업.md)

### v1.0.8 · GPT-OSS 20B

We tested CUDA exact mode on a single 16 GB V100.

| File | Main matrices | Experts | Generation and KV cache | Chat |
|:--|:--|:--|:--|:--|
| [ggml-org MXFP4](https://huggingface.co/ggml-org/gpt-oss-20b-GGUF/blob/41e8a94d15d62070b36cf4553a0250717ecf46b8/gpt-oss-20b-MXFP4.gguf) | Q8_0 | MXFP4 | All 24 layers matched across runs | Three repeated prompts and matching streamed arithmetic reply |
| [Unsloth Q8_0](https://huggingface.co/unsloth/gpt-oss-20b-GGUF/blob/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4/gpt-oss-20b-Q8_0.gguf) | Q8_0 | MXFP4 | All 24 layers matched across runs | Three repeated prompts and matching streamed arithmetic reply |
| [Unsloth Q4_K_M](https://huggingface.co/unsloth/gpt-oss-20b-GGUF/blob/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4/gpt-oss-20b-Q4_K_M.gguf) | Q5_0 · Q8_0 · Q4_K | MXFP4 | All 24 layers matched across runs | Three repeated prompts and matching streamed arithmetic reply |

The table uses the file names from each publisher. The app identifies both ggml-org MXFP4 and Unsloth Q8_0 as `MXFP4_MOE`.

Each file matched its independent CPU reference bit for bit across 24 rows of 201,088 logits.
All 32 experts per layer fit in GPU memory with one slot and a 1,024-token context.
Both standard and streaming responses separate the final answer from analysis.
Tool calls and the 120B model remain unverified.

### v1.0.7 · LiquidAI LFM3 1.7B

We tested the [official GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/tree/cd0c74c575b5c416f3011b5b4c298077f26ca8c2) in CUDA exact mode only.

| File | 16 GB V100 | CPU reference | Chat |
|:--|:--|:--|:--|
| Q4_K_M | Generation and KV matched across all 24 layers | 3,072,000 logits matched bit for bit | Each of three prompts gave the same answer and stop reason twice |
| Q8_0 | Generation and KV matched across all 24 layers | 3,072,000 logits matched bit for bit | Each of three prompts gave the same answer and stop reason twice |

Ordinary and streaming responses agreed on both content and reasoning with thinking enabled and disabled.
For “What is 2 + 2? Give only the number.” Q4_K_M returned 4 with thinking enabled and 2 with thinking disabled.
With thinking disabled, llama.cpp b13741 also returned 2 for the same file and input tokens.
When the prompt was shortened to “What is 2 + 2?”, GeulPU returned 4. A repeatable response can still be incorrect.
Q8_0 answered 4 with either setting on the same arithmetic prompt.

For Q8_0, all 2,048,000 logits at positions 249–264 matched the CPU reference bit for bit across the 256-token window boundary.

### v1.0.6 · IBM Granite 3.3 Instruct

We tested four IBM dense text files. The Q4_K_M variants use a shared Q6_K embedding table and a mix of Q4_K and Q6_K for the V and down projections.

| Model | GGUF | CUDA exact mode · V100 16 GB |
|:--|:--|:--|
| 2B | Q4_K_M | All 40 layers · CPU logits match · repeated chat |
| 2B | Q8_0 | All 40 layers · CPU logits match · repeated chat |
| 8B | Q4_K_M | All 40 layers · CPU logits match · repeated chat |
| 8B | Q8_0 | All 40 layers · CPU logits match · repeated chat |

For each file, generation and KV cache checks passed on a 16 GB V100. All 1,179,816 logits matched the CPU reference bit for bit. Each of three questions about France’s capital, arithmetic and a greeting produced the same reply twice and ended with `stop`.
The template uses `July 26, 2024` by default. Set `chat_template_kwargs.date_string` to supply a different date. Fast mode and Vulkan are unsupported.

### v1.0.5 · LFM2 · LFM2.5

All 14 dense text files ran all layers and repeated chats on a 16 GB V100 in CUDA exact mode.
Counts show how many logits per file matched the CPU reference bit for bit. The final column shows replies to
2 + 2 in the same order as the GGUF formats. The correct answer is 4. [Chat results by file](../문서/모델지원작업.md)

| Model | GGUF | Layers | Matching logits | Answers to 2 + 2 |
|:--|:--|--:|--:|:--|
| LFM2 350M | Q4_K_M · Q8_0 | 16 | 1,572,864 | 2 · 2 |
| LFM2 700M | Q4_K_M · Q8_0 | 16 | 1,572,864 | 4 · 4 |
| LFM2 1.2B | Q4_K_M · Q8_0 | 16 | 1,572,864 | 4 · 4 |
| LFM2.5 350M | Q4_K_M · Q8_0 | 16 | 1,572,864 | 4 · 4 |
| LFM2.5 1.2B Instruct · LiquidAI | Q4_K_M · Q8_0 | 16 | 1,572,864 | 4 · 2 |
| LFM2.5 1.2B Instruct · bartowski | Q4_K_M · Q8_0 | 16 | 1,572,864 | 2 · 2 |
| LFM2.5 2.6B | Q4_K_M · Q8_0 | 30 | 3,072,000 | 4 · 4 |

## 1. Environments — OS and GPU backend

| OS | GPU backend | GPUs and conditions | Checked on |
|---|---|---|---|
| Windows x64 (10, 11) | CUDA | NVIDIA RTX 30 series and newer (Ampere, Ada, Blackwell). Only the graphics driver is needed — no CUDA toolkit | RTX 3080 Ti · RTX 4070 Ti · RTX 5070 |
| Windows x64 | Vulkan 1.3 — 48 KB or more of shared memory | AMD, Intel, NVIDIA GTX 10 and older — GPUs not on the CUDA path | Radeon RX 9060 XT (two PCs) · RTX 4070 Ti (Vulkan) |
| Windows x64 | Vulkan 1.3 — 32 KB of shared memory | GPUs with 32 KB of shared memory, such as AMD's Windows driver and Intel integrated GPUs (some formats and models only — sections 2 and 3) | Intel UHD Graphics 770 · the 32 KB limit emulated on an RTX 4070 Ti |
| Linux x86-64 (glibc 2.34 or newer) | CUDA | NVIDIA, driver only | H100 NVL (MIG 3g.47gb — remote server) · WSL2. Independent test (UPM GING, 0.21.0): RTX 6000 Ada · H100 NVL MIG · A100 MIG |
| Linux x86-64 · Windows x64 | CUDA — compute capability 7.x | NVIDIA cards older than the RTX 30 series that have compute capability 7.0 to 7.5 (Tesla V100 · T4, RTX 20, GTX 16). They lack the integer tensor-product instruction, so the app builds their CUDA modules with replacement instructions: the values are the same bit for bit, and prompt processing is slower than on cards that have the instruction. The app picks Vulkan instead when the card's Vulkan driver offers cooperative matrices. The llama.cpp replay check does not run on this path | Tesla V100 16 GB (Ubuntu 24.04, NVIDIA driver 580; Windows 11, NVIDIA data-center driver 582.99 — 0.24.1). Not checked on other cards |
| Linux x86-64 | Vulkan 1.3 | GPUs not on the CUDA path — the architectures and formats of the Vulkan columns in sections 2 and 3 | Tesla V100 16 GB (Ubuntu 24.04, NVIDIA driver 580 — 0.24.0) |
| macOS | — | Not supported | — |

On first start the app checks the GPU and picks CUDA for NVIDIA RTX 30 and newer and for NVIDIA cards with compute capability 7.x whose
Vulkan driver offers no cooperative matrices, Vulkan otherwise (changeable in the settings). With the same
model and settings the output is bit-identical across GPUs and backends ([section 7](#7-checked-hardware)) — except that fast mode for
BF16 files multiplies on BF16 tensor cores on GPUs of compute capability 8.0 or higher (1.0.0 — note 5 in section 2), and its output is
the same only within a GPU family (Ampere · Ada, and Hopper · Blackwell).

## 2. Architectures — what each model family gets

The architecture is the GGUF file's `general.architecture`. Fine-tuned models run when the architecture matches (the chat template in
the file is executed as it is).

| Architecture | Model families | Weight formats | CUDA | Vulkan | Vulkan 32 KB | Computation modes | 8-bit KV cache · fast attention | Speculative decoding | Prompt cache | Logit lens |
|---|---|---|---|---|---|---|---|---|---|---|
| `qwen2` | Qwen2.5 · Qwen2.5-Coder · DeepSeek-R1-Distill-Qwen · A.X 4.0 Light | Q8_0 · Q4_0 · k-quants · IQ4_XS · F16 · BF16 · F32 | ✓ | ✓ | ✓ ¹ | exact · fast ⁵ | ✓ ² | ✓ | ✓ | ✓ |
| `qwen3` | Qwen3 | same | ✓ | ✓ | ✓ ¹ | exact · fast ⁵ | ✓ ² | ✓ | ✓ | ✓ |
| `llama` | Llama 3.1 · 3.2 · Mistral 7B v0.3 · DeepSeek-R1-Distill-Llama · HyperCLOVAX-SEED · MiniCPM5 · Mi:dm 2.0 · Kanana 1.5 | same | ✓ | ✓ | ✓ ¹ | exact · fast ⁵ | ✓ ² | ✓ | ✓ | ✓ |
| `qwen35` | Qwen3.5 · Qwen3.8 (full-attention and linear-attention layers mixed) | Q8_0 · k-quants · IQ4_XS · Ingot mixed IQ3 · Saluki IQ2-mix · F16 · BF16 · F32 | ✓ | — | — | exact · fast | — | — | — | — |
| `qwen35moe` | Qwen3.5 · 3.6 MoE | same | ✓ | — | — | exact | — | — | — | — |
| `qwen3moe` | Qwen3-30B-A3B · Qwen3-Coder-30B-A3B-Instruct | Verified files below | ✓ | — | — | exact | — | — | — | — |
| `phi3` | Phi-3 Mini 4K · Phi-3.5 Mini · Phi-4 Mini · Phi-4 14B | Verified files below | ✓ | — | — | exact | — | — | — | — |
| `exaone4` | EXAONE 4.0 1.2B · 32B | Verified files below | ✓ | — | — | exact | — | — | — | — |
| `gemma4` | Gemma 4 E2B · E4B · 12B · 26B-A4B · 31B | Q8_0 · K · selected BF16 and mixed files ⁴ | ✓ | — | — | exact | — | — | — | ✓ |
| `gpt-oss` | GPT-OSS 20B | ggml-org MXFP4 · Unsloth Q8_0 / Q4_K_M | ✓ | — | — | exact | — | — | — | — |
| `lfm3` | LiquidAI LFM3 1.7B | Q4_K_M · Q8_0 | ✓ | — | — | exact | — | — | — | — |
| `granite` | IBM Granite 3.3 Instruct 2B · 8B | Q4_K_M · Q8_0 | ✓ | — | — | exact | — | — | — | — |
| `lfm2` | LFM2 · LFM2.5 (dense text) | Q4_K_M · Q8_0 | ✓ | — | — | exact | — | — | — | — |
| `lfm2moe` | LiquidAI LFM2.5-8B-A1B | Q4_K_M · Q8_0 | ✓ | — | — | exact | — | — | — | — |
| `spark2_5` | Spark-X2.5 · X2.6 4B | Q4_K_M | ✓ | — | — | exact | — | — | — | — |
| `gemma2` | Gemma 2 IT 2B · 9B | Q4_K_M · Q8_0 | ✓ | — | — | exact | — | — | — | — |
| `gemma3` | Gemma 3 270M · 1B · 4B · 12B · 27B (0.24.0 — fine-tunes of those sizes too) | Q8_0 · K · selected mixed files ³ | ✓ | — | — | exact | — | — | — | — |
| `deepseek2` | GLM-4.7-Flash · Kanana-2-30B-A3B (0.24.0 — MLA attention + MoE) | k-quants (per-head matrices also Q8_0 · Q5_0 · k-quants) | ✓ | — | — | exact | — | — | — | — |
| `qwen4exp` | Qwen4-35B-A3B (1.0.0 — hyper-connections, n-gram embeddings and MoE; sparse attention for contexts beyond 2,048 tokens) | k-quants | ✓ | — | — | exact | — | — | — | — |
| `inkling2_loop` | Inkling-2-Mini (1.0.0 — layer looping, block attention residuals and MoE) | Q8_0 · k-quants ⁶ | ✓ | — | — | exact | — | — | — | — |

1. Vulkan with 32 KB of shared memory takes Q8_0, Q4_0 and k-quant files of models with head size 128 and RoPE over the whole head
   (not F16 · BF16 · F32 or IQ4_XS).
2. The 8-bit KV cache and fast attention need a k-quant or IQ4_XS file of a model with head size 128 and query width equal to the
   hidden width (`qwen3`'s fast attention is F2B, with an exponent per block).
3. Gemma 3 270M and 1B support Q8_0. Both sizes also passed V100 tests with Q4_K_M, Q5_K_M and Q6_K.
   The 270M IQ4_XS file also passed on the V100. Its 1B counterpart has only been checked with a synthetic header.
   In these mixed files, q, k, v, gate and up use Q5_0, Q5_1, IQ4_NL or Q8_0. The output projection and down projection use Q4_K, Q5_K, Q6_K or IQ4_XS. Embeddings and the output head use Q8_0. [Test log](../문서/모델지원작업.md)
4. Gemma 4 E2B and E4B use per-layer inputs and KV sharing. For 26B-A4B down projections whose depth is not a multiple of 256, the loader preserves Q5_0 values in Q8_0 blocks. See below for QAT, Q8_0, BF16 and mixed expert combinations.
5. Fast mode for files whose matrices are all BF16 multiplies on BF16 tensor cores on NVIDIA GPUs of compute capability 8.0 or higher,
   and models with head size 128 run attention on tensor cores as well (1.0.0 — items 1.4 and 2.3 of [contract.md](../계약/contract.md)).
   The output is the same within a GPU family (Ampere · Ada, and Hopper · Blackwell) and differs between families. The setting is
   "Computation mode — BF16 files (GPUs of compute capability 8.0+)" (Fast by default). Fast mode for F16 · F32 files and on compute
   capability 7.x and Vulkan devices keeps the integer contract as before.
6. Inkling 2 runs from files whose large matrices are all Q8_0 and from Q4_K_M files (experts mixing k-quants, Q8_0 and Q5_0 — the
   attention, embedding and output matrices must be Q8_0). It is not in the app's model list yet; add the file with **Add a GGUF file**.

MoE architectures (`qwen35moe`, `deepseek2`, the 26B-A4B of `gemma4`, `qwen4exp`, `inkling2_loop`) keep expert weights that do not fit in graphics memory in RAM (pinned memory). **Tool
calls** depend on the chat template, not the architecture — the server reads Qwen's `<tool_call>` JSON, Llama 3's JSON, Qwen3.5 and
Qwen3-Coder XML, MiniCPM XML, Gemma 4's `<|tool_call>call:`, `<tool_call>` JSON written as text (Mi:dm 2.0), functionary's
`<function=name>` (Kanana 1.5), GLM's `<arg_key>` form (GLM-4.5 · 4.7 — 0.24.0) and Inkling 2's thinking, text and tool-call blocks
(1.0.0). Details in [문서/에이전트.md](../문서/에이전트.md).

> **Gemma 4 · v1.0.1**　In CUDA exact mode, Google's E2B, 12B and 26B-A4B QAT files use Q4_0 layers and tied Q6_K embeddings. E2B also uses a Q6_K per-layer embedding table.
> Unsloth 12B Q4_0 passed with six Q4_1 FFN down projections. Q4_1 is limited to the down projection in dense Q4_0 models without per-layer inputs.
> Two Unsloth 26B-A4B files use Q8_0 dense matrices and tied embeddings. UD-IQ4_NL combines IQ3_S and IQ4_NL experts. On a 16 GB V100, a subset of experts used host memory.
> MXFP4_MOE combines MXFP4 and Q5_1 experts and was verified on an H100. Both files switch formats in the final layer. [Layer layouts](../구조/gemma4/기록.md)
> Google's 26B-A4B QAT model keeps expert weights in Q4_0. All 30 layers passed generation and repeated chat tests on a 16 GB V100.
> On an H100, the full 30-layer Unsloth 26B-A4B Q8_0 file passed generation and repeated chat in exact mode. The router uses F32 weights. BF16 passed the same tests after merging both shards into one GGUF.
> The app requires a single file. BF16 used host memory for some experts on a 47 GB H100 slice. Tests for F16 and F32 experts used a two-layer synthetic file.
> E2B and E4B accept Q8_0 and floating-point files (F16, BF16 and F32) with per-layer inputs and KV sharing. Full-file tests covered Q8_0 and BF16 at both sizes. [Test log in Korean](../문서/모델지원작업.md)
>
> Dense K-quant layers can use one Q8_0 matrix for both embeddings and output.
> Full 48-layer [humanizer 12B](https://huggingface.co/jialinyyzz/humanizer) Q4_K_M and Q6_K files passed generation and repeated rewriting tests in CUDA exact mode. This combination excludes per-layer inputs, KV sharing, MoE and separate output heads.

> **v1.0.1 · EXAONE 4.0 1.2B**　We tested LG AI Research’s BF16 · Q8_0 · Q4_K_M · Q5_K_M · Q6_K · IQ4_XS files on a V100 in CUDA exact mode.
> The BF16 and Q8_0 files each use one format for all matrices. The K and IQ4_XS files share a Q6_K embedding table with the output. [Architecture details](../구조/exaone4/기록.md)

> **v1.0.1 · EXAONE 4.0 32B**　The official Q8_0, Q4_K_M, Q5_K_M, Q6_K and IQ4_XS files passed all 64 layers and repeated chat on an H100. All logits matched the CPU reference for a 20-token input with a 1,024-token context.
> Q4_K_M also passed a 5,543-token prompt with sliding attention and cache reuse at an 8,192-token context. A full 128K prompt and split BF16 files remain untested.

> **v1.0.1 · Phi**　Each file passed full-layer generation, CPU logit comparison and repeated chat in CUDA exact mode.
>
> | Model | Verified GGUF files | GPU |
> |---|---|---|
> | Phi-3 Mini 4K Instruct | Microsoft q4 · F16 | V100 |
> | Phi-3 Mini 4K Instruct | bartowski Q8_0 · Q4_K_M · IQ4_XS · IQ4_NL · Q3_K_M · IQ3_M · IQ3_S | V100 |
> | Phi-3 Mini 4K Instruct | bartowski IQ3_XS · IQ3_XXS · Q2_K · IQ2_M · IQ2_S · IQ2_XS · IQ2_XXS | V100 |
> | Phi-3.5 Mini Instruct | bartowski Q8_0 · Q4_K_M · Q5_K_M · Q6_K · IQ4_XS | V100 |
> | Phi-4 Mini Instruct | Unsloth BF16 · Q8_0 · Q4_K_M · Q5_K_M · Q6_K | V100 |
> | Phi-4 Mini Instruct | bartowski Q4_0 · Q4_1 · Q4_K_S · Q4_K_L · Q5_K_S · Q5_K_L · Q6_K_L | V100 |
> | Phi-4 Mini Instruct | bartowski Q2_K · Q2_K_L · Q3_K_S · Q3_K_M · Q3_K_L · Q3_K_XL | V100 |
> | Phi-4 Mini Instruct | bartowski IQ4_XS · IQ4_NL · IQ3_M · IQ3_XS · IQ3_XXS · IQ2_M | V100 |
> | Phi-4 14B | bartowski Q4_K_M · Q4_K_L · Q5_K_L · Q6_K_L · Q4_0 · Q4_1 · Q3_K_M · Q3_K_XL · Q2_K · Q2_K_L | V100 |
> | Phi-4 14B | bartowski IQ4_XS · IQ4_NL · IQ3_M · IQ3_XS · IQ2_XS · IQ2_M · IQ2_S | V100 |
> | Phi-4 14B | bartowski F16 | H100 |
>
> Microsoft q4 uses a mix of K quantizations. IQ3_M uses IQ3_S embeddings. Q2_K uses Q3_K for the attention output and FFN down projections.
> Q3_K_M uses Q3_K embeddings and a separate Q6_K output. Phi-4 Q4_K_L, Q5_K_L and Q6_K_L use separate Q8_0 embeddings and output weights.
>
> **Chat quality**　On Phi-3 Mini 4K, IQ3_XS · IQ3_XXS · IQ2_M each hit the 128-token limit on one of three prompts. Q2_K · IQ2_S · IQ2_XS each hit it twice. IQ2_XXS reached the limit on all three. Phi-3.5 Mini IQ4_XS reached the same limit on the greeting. These files remain available for manual use and are excluded from automatic recommendations.
>
> We tested Phi-3.5 Mini Q4_K_M on short inputs with context settings of 1,024 and 8,192 to exercise both LongRoPE tables. A 4,605-token prompt at the 8,192 setting also passed generation and cache reuse tests. We tested Q8_0, Q5_K_M, Q6_K and IQ4_XS using 20 input tokens with an 8,192-token context. The listed Phi-4 Mini files passed ordinary chat tests with a 1,024-token context. Tool calling is unsupported. Neither Mini model has been tested on a full 128K input.
>
> **v1.0.1 · Qwen and Llama**　Q4_0 files can use Q4_1 for individual FFN down projections in CUDA exact mode.
> V100 tests covered Qwen3 0.6B, Qwen2.5 1.5B Instruct and Llama 3.2 1B Instruct with tied Q6_K embeddings. A second Qwen3 0.6B file used Q4_0 embeddings and a separate Q6_K output.
> For Qwen2.5 0.5B Instruct we verified Q4_0, Q4_K_M and Q5_K_M files with tied Q8_0 embeddings.
> The Q4_0 file uses some Q4_1 down projections. The Q4_K_M and Q5_K_M files use Q5_0 and Q5_1 for most projections, respectively.
> The bartowski Q2_K and Q3_K_M files for this model mix IQ4_NL with Q5 formats. The Q2_K file uses Q3_K down projections. This file contains no Q2_K tensors.
> This model expands some integers to eight bits without changing their values, so VRAM use can exceed the file size. [Test log in Korean](../문서/모델지원작업.md)

> **Q2_K · v1.0.1**　Full Qwen3 0.6B, Qwen2.5 1.5B Instruct and Llama 3.2 1B Instruct files passed generation and repeated chat on a V100 in CUDA exact mode.
> The loader keeps q, k, gate and up weights packed at two bits. It expands accompanying Q3_K layers to the Q6_K layout.
> For Qwen3 0.6B, we verified both tied Q6_K embeddings and Q2_K embeddings with a separate Q6_K output head. Q2_K output heads, attention output projections, FFN down projections and experts are unsupported.

> **IQ3_M and IQ3_XS · v1.0.1**　In CUDA exact mode, we verified both bartowski formats for Qwen3 0.6B and Qwen2.5 1.5B Instruct, IQ3_M for Llama 3.2 1B Instruct and IQ3_XS for Qwen2.5 0.5B Instruct.
> All six full files passed generation and repeated chat on a V100. Every logit matched the CPU reference.
> IQ3_S and IQ3_XXS matrices expand to 134 bytes per 256 weights. The 0.5B IQ3_XS file uses IQ4_NL and Q5_0 with IQ3_S down projections.

> **IQ4_NL · v1.0.1**　Unsloth Qwen3 0.6B and Llama 3.2 1B Instruct passed full generation and repeated chat on a V100 in CUDA exact mode. Both use tied Q6_K embeddings. Llama uses Q5_K for the value projections. The bartowski Qwen3 0.6B file also passed with IQ4_NL input embeddings and a separate Q6_K output head. IQ4_NL keeps its four-bit indices and one FP16 scale per 32 weights.
>
> **IQ2 and UD mixes · v1.0.1**　The following full files passed generation on a V100 in CUDA exact mode. Every logit matched the CPU reference. IQ2_S and IQ2_XS expand to 138 bytes per 256 weights, IQ2_XXS to 134 bytes. Allow more VRAM than the file size.
>
> | Model | bartowski | Unsloth |
> |---|---|---|
> | Qwen3 0.6B | IQ3_XXS · IQ2_M | UD-IQ2_M · UD-IQ3_XXS · UD-Q2_K_XL · UD-Q3_K_XL |
> | Qwen2.5 0.5B · 1.5B Instruct | IQ2_M | — |
> | Llama 3.2 1B Instruct | — | UD-IQ2_M · UD-IQ2_XXS |
>
> **IQ1 chat validation pending**　The four Unsloth UD-IQ1_S and UD-IQ1_M files for Qwen3 0.6B and Llama 3.2 1B Instruct matched CPU logits in the V100 generation test. All 24 chat requests reached the 128-token limit with poor answers. The app excludes those four file hashes from recommendations. Manual loading remains available. Each block of 256 weights expands to 134 bytes for IQ1_S and 138 bytes for IQ1_M.
>
> **Chat quality**　In a separate test, Qwen3 0.6B UD-IQ2_XXS repeated its response until the 128-token limit on all three prompts. The app excludes that specific file from recommendations. UD-Q2_K_XL also added a factual error to a capital-city answer. Logit agreement measures computational reproducibility.

> **Q3_K · v1.0.1**　Full Q3_K_M files for Qwen3 0.6B, Qwen2.5 1.5B Instruct and Llama 3.2 1B Instruct passed generation and repeated chat on a V100.
> The loader preserves the integers and scales in a Q6_K layout, so VRAM use can exceed the file size. Only the Phi combinations above support Q3_K embeddings. Q3_K output heads and experts remain unsupported.

> **Qwen3 MoE · v1.0.1**　`qwen3moe` accepts K quants, IQ4_XS and Q8_0 in CUDA exact mode. Full 48-layer Q4_K_M files for Qwen3-30B-A3B and Qwen3-Coder-30B-A3B-Instruct passed generation and repeated chat tests on an H100.
> The 48-layer 30B-A3B IQ4_XS, Q5_K_M, Q6_K and Q8_0 files also passed generation and repeated chat on an H100. Expert gate and up formats must match. Vulkan is unsupported. [Architecture notes in Korean](../구조/qwen3moe/기록.md)

> **v1.0.4 · [Gemma 2 IT](../문서/모델지원작업.md)**　We verified generation through every layer and repeated chat on a 16 GB V100 with a 1,024-token context and one slot. All 6,144,000 logits per file matched the CPU reference bit for bit across the four 2B and 9B Q4_K_M and Q8_0 files. We checked only the headers for 27B.

> **v1.0.3 · [Underdog Saluki 27B](https://huggingface.co/LoyalAI/Underdog-Saluki-27B-1.0/tree/d258ed882da9a5105cc9dfce55af15b6cb63ae62)**　The base, MTP and MTP Abliterated IQ2-mix files use IQ1_M embeddings and a separate IQ3_S output. Their projections mix IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q4_K, IQ4_XS and Q8_0. We tested generation through all 64 layers and repeated chat in CUDA exact mode on a 16 GB V100 with a 1,024-token context and one slot. All 5,959,680 logits per file matched the CPU reference. Both MTP files run without the extra prediction layer. We reused the verified CPU reference for the base and MTP files because their core tensors and input tokens match.
>
> **v1.0.2 · [Ingot-I](https://huggingface.co/dendriteholdings/Ingot-I-Affine-9B/tree/c025f0e55faaaa2ffbae1ecb5f446c8adc75b1a8) · [Ingot-II](https://huggingface.co/dendriteholdings/Ingot-II-Affine-9B/tree/ca21ba1a1bef4dd4a9fa189b1f95bc1911dc8814) · [Ingot-III](https://huggingface.co/dendriteholdings/Ingot-III-Affine-9B/tree/14d5bd5f01a53cd22ee80c9c3b775549e939ad90) Affine 9B**　These three GGUFs require CUDA exact mode. I and III use IQ3_XXS for both embeddings and output. II uses Q2_K embeddings and IQ4_XS output. All three mix IQ3_S, IQ3_XXS, IQ4_XS, Q6_K and Q8_0 projections. Each passed 32-layer generation and repeated chat on a V100. All 5,959,680 logits per file matched the CPU reference bit for bit.
>
> **Qwen3.5 · v1.0.1**　The bartowski 0.8B Q4_K_L and Q5_K_L files and the 2B Q4_K_L file share a Q8_0 matrix between embeddings and output. All three passed 24-layer tests on a V100.
>
> **Qwen3.5 and Qwen3.6 35B-A3B · v1.0.1**　The bartowski Q4_K_L, Q5_K_L and Q6_K_L files for both models passed all 40 layers on an H100 and matched the CPU reference. All six use separate Q8_0 embeddings and output weights. Both models also passed with Unsloth UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL, UD-Q3_K_XL, UD-Q2_K_XL, UD-IQ2_M and UD-IQ2_XXS.
> Both models passed with Unsloth UD-IQ4_NL, UD-IQ3_S and UD-IQ3_XXS. For each file, Qwen3.5 uses the same expert down format in all 40 layers. Qwen3.6 uses a different format in three layers.
> Qwen3.5 also passed with Unsloth Q3_K_S and Q3_K_M.
>
> **Qwen3.6-35B-A3B · v1.0.1**　These files passed 40-layer generation and repeated chat tests on an H100.
> - bartowski Q4_K_M and IQ4_XS
> - Unsloth UD-Q5_K_M, UD-Q6_K, UD-Q8_K_XL, UD-IQ4_XS and MXFP4_MOE
> - Unsloth UD-IQ4_NL_XL
> - Unsloth UD-Q3_K_S, UD-Q3_K_M and UD-IQ1_M
> - HauhauCS Q5_K_P, Q6_K_P and Q8_K_P
>
> UD-Q3_K_S uses IQ3_XXS for routed expert gate and up projections. UD-IQ2_M, UD-IQ2_XXS and UD-IQ1_M use IQ2_XXS for those projections. UD-Q2_K_XL mixes IQ2_XS and IQ3_XXS. Check the tensors in other files even when their labels match.
>
> UD-IQ3_S and UD-IQ3_XXS each take less than 14 GB on disk. Their routed experts alone need about 17.23 GB after conversion, so a 16 GB GPU cannot hold all the experts. UD-IQ4_NL uses IQ3_S for gate and up in every layer. UD-IQ4_NL_XL uses IQ4_NL in half of them.
>
> Q8_K_P uses F16 for routed expert gate and up projections in 13 layers and Q8_0 for down projections in all layers. UD-Q8_K_XL uses BF16 for gate and up in one layer and for down in four layers. The two IQ4_XS files also differ. All three routed expert matrices use IQ4_XS in the bartowski file. Unsloth uses IQ3_S for gate and up. [Per-matrix requirements in Korean](../구조/qwen35/기록.md)
>
> **Qwen3.8-27B · v1.0.1**　HauhauCS Q4_K_P, Q5_K_P, Q6_K_P and Q8_K_P passed 64-layer tests on an H100. Q4_K_P uses different gate and up formats. Q8_K_P uses BF16 for Q, K, V and the output head. These tests excluded MTP speculative decoding.
>
> **Synthetic tests**　Four-layer `qwen35` and `qwen35moe` fixtures matched the CPU reference on a V100. Tests covered Q4_K embeddings with a separate Q8_0 output.
> Separate four-layer tests covered tied Q8_0 embeddings with K-quant layers in both architectures.
> In attention layers, dense fixtures mixed Q8_0 with Q4_K and Q6_K across Q, K and V. The MoE fixture used Q8_0 for Q and K and Q4_K for V.
> Dense FFN tests also covered three gate/up pairs – IQ4_XS/Q5_K, Q8_0/Q5_K and IQ4_XS/Q8_0.
> The [file verification table](../README.md) distinguishes synthetic tests from full-file results. MoE still requires matching gate and up formats. [Test log](../문서/모델지원작업.md)

## 3. Weight formats — per environment

A checkmark means the backend can handle this format in at least one model. See section 2 for each model’s supported backends. For example, GPT-OSS 20B Q8_0 and Q4_K_M require CUDA exact mode.

| Format | CUDA | Vulkan (48 KB or more) | Vulkan 32 KB | Architectures |
|---|---|---|---|---|
| Q8_0 | ✓ | ✓ | ✓ | `qwen2` · `qwen3` · `llama` · `qwen35` · `qwen35moe` · `gemma4` · `gpt-oss` · `lfm3` · `granite` · `lfm2` · `lfm2moe` · `gemma2` · `gemma3` · `inkling2_loop` · `qwen3moe` · `phi3` · `exaone4` |
| Q4_0 (files whose tensors are all Q4_0) | ✓ | ✓ | ✓ | `qwen2` · `qwen3` · `llama` |
| k-quants — Q4_K_M · Q5_K_M · Q6_K (files mixing Q4_K · Q5_K · Q6_K) | ✓ | ✓ | ✓ ¹ | See section 2 for each model. For GPT-OSS 20B, only Unsloth Q4_K_M. |
| IQ4_XS | ✓ | — | — | `qwen2` · `qwen3` · `llama` · `qwen35` · `qwen35moe`. Also `qwen3moe` experts in v1.0.1. |
| F16 · BF16 · F32 (unquantized files — converted at load to the precision contract's 16-bit block format) | ✓ | ✓ | — | `qwen2` · `qwen3` · `llama` · `qwen35` · `qwen35moe` |
| Q5_0 | ✓ | — | — | GPT-OSS 20B Q4_K_M embeddings and selected projections. Some `deepseek2` per-head matrices, `gemma4` 26B-A4B down projections and `inkling2_loop` experts. Also mixed Gemma 3 and Qwen2.5 0.5B files in v1.0.1. |
| Q2_K · Q3_K · IQ1–IQ3 · IQ4_NL · MXFP4 · Q4_1 · Q5_1 | ✓ | — | — | Only the combinations listed in section 2. Check the embeddings, output head and layer formats for each file. |
| Split GGUF (`-00001-of-…`) | merge into one file with llama.cpp's `llama-gguf-split --merge`, then as above | | | |

**v1.0.1** Gemma 3 now advertises its existing W16 path (F16, BF16 and F32) in model search.
The 270M BF16 file passed the header check. The CUDA generation tests in note 3 cover the mixed K files.

Examples of files with mixed tensor formats appear in [문서/형식섞임.md](../문서/형식섞임.md). The app's **Find models** shows,
for each Hugging Face GGUF repository, which files run by these tables and whether they fit this PC's graphics memory.

## 4. Model list — files the app downloads

The files in the app's model list (the app checks their SHA-256 after downloading). **Checked** is the backend and date this file
was run on with GeulPU; under **Tool calls**, ✓ means the tool-call test passed in the app (with the server for the Gemma 4 31B, which does not fit on
this PC), — means the chat template has no tools, and
blank means not yet tested with that file. `crosscheck` is the reference model of the reproducibility check; `untested` means the
bits were checked only with a synthetic model of the same shape. File sizes are in units of 10⁹ bytes (Windows Explorer's
1024-based units show them a little smaller).

| Model | Architecture | Size | Format · file | CUDA | Vulkan | Vulkan 32 KB | Tool calls | Checked | License | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | `qwen2` | 7B | Q8_0 · 8.1 GB | ✓ | ✓ | ✓ | | crosscheck (reproducibility reference) | MIT | |
| Qwen2.5-7B-Instruct | `qwen2` | 7B | Q8_0 · 8.1 GB | ✓ | ✓ | ✓ | | CUDA · 2026-10-15 | Apache-2.0 | |
| Qwen2.5-7B-Instruct | `qwen2` | 7B | Q4_K_M · 4.7 GB | ✓ | ✓ | ✓ | | CUDA · 2026-10-15 | Apache-2.0 | |
| Qwen2.5-3B-Instruct | `qwen2` | 3B | Q8_0 · 3.6 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-23 | Qwen Research License | research and evaluation only |
| Qwen2.5-1.5B-Instruct | `qwen2` | 1.5B | Q8_0 · 1.9 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-23 | Apache-2.0 | |
| DeepSeek-R1-Distill-Qwen-7B | `qwen2` | 7B | Q4_K_M · 4.7 GB | ✓ | ✓ | ✓ | | CUDA · 2026-10-15 | MIT | |
| Qwen2.5-Coder-7B-Instruct | `qwen2` | 7B | Q8_0 · 8.1 GB | ✓ | ✓ | ✓ | | CUDA · 2026-10-15 | Apache-2.0 | |
| Qwen2.5-Coder-14B-Instruct | `qwen2` | 14B | Q4_K_M · 9.0 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-23 | Apache-2.0 | |
| Qwen2.5-14B-Instruct | `qwen2` | 14B | Q4_K_M · 9.0 GB | ✓ | ✓ | ✓ | | CUDA · 2026-10-15 | Apache-2.0 | |
| DeepSeek-R1-Distill-Qwen-14B | `qwen2` | 14B | Q4_K_M · 9.0 GB | ✓ | ✓ | ✓ | | CUDA · 2026-10-15 | MIT | |
| DeepSeek-R1-Distill-Llama-8B | `llama` | 8B | Q4_K_M · 4.9 GB | ✓ | ✓ | ✓ | — | CUDA · Vulkan · 2026-10-23 | MIT · Llama 3.1 Community License | |
| Qwen3-8B | `qwen3` | 8B | Q8_0 · 8.7 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-15 | Apache-2.0 | |
| Qwen3-8B | `qwen3` | 8B | Q4_K_M · 5.0 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-15 | Apache-2.0 | |
| Qwen3-4B | `qwen3` | 4B | Q8_0 · 4.3 GB | ✓ | ✓ | ✓ | ✓ | CUDA · Vulkan · 2026-10-23 | Apache-2.0 | |
| Qwen3-4B | `qwen3` | 4B | Q4_K_M · 2.5 GB | ✓ | ✓ | ✓ | ✓ | CUDA · Vulkan · 2026-10-23 | Apache-2.0 | |
| Qwen3-1.7B | `qwen3` | 1.7B | Q8_0 · 1.8 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 32 KB emulation · 2026-10-15 | Apache-2.0 | |
| Qwen3-0.6B | `qwen3` | 0.6B | Q8_0 · 0.6 GB | ✓ | ✓ | ✓ | ✓ | CUDA · Vulkan · 2026-10-23 | Apache-2.0 | |
| Qwen3-14B | `qwen3` | 14B | Q4_K_M · 9.0 GB | ✓ | ✓ | ✓ | | untested (bits checked with a synthetic model) | Apache-2.0 | |
| Qwen3.6-35B-A3B | `qwen35moe` | 35B | Q4_K_M · 20.4 GB | ✓ | — | — | | CUDA · 2026-10-24 | Apache-2.0 | MoE — about 10.5 GB of RAM on a 12 GB GPU |
| Qwen4-35B-A3B | `qwen4exp` | 35B | Q4_K_M · 36.1 GB | ✓ | — | — | ✓ | CUDA (H100 · Linux — the app through its API, no screen) · 2026-12-12 | Apache-2.0 | MoE · the 14 GB n-gram embedding table stays in graphics memory — a 24 GB GPU is recommended · not run on the app's screen · 1.0.0 |
| Qwen3.5-9B | `qwen35` | 9B | Q4_K_M · 5.7 GB | ✓ | — | — | | CUDA · 2026-10-25 | Apache-2.0 | |
| Qwen3.5-4B | `qwen35` | 4B | Q4_K_M · 2.7 GB | ✓ | — | — | | CUDA · 2026-10-25 | Apache-2.0 | |
| Qwen3.5-0.8B | `qwen35` | 0.8B | Q8_0 · 0.8 GB | ✓ | — | — | | CUDA · 2026-10-24 | Apache-2.0 | |
| Gemma-4-E2B-it | `gemma4` | 4.6B | Q4_K_M · 3.1 GB | ✓ | — | — | ✓ | CUDA · 2026-11-11 | Apache-2.0 | per-layer inputs (PLE) · 0.24.0 |
| Gemma-4-E4B-it | `gemma4` | 7.5B | Q4_K_M · 5.0 GB | ✓ | — | — | ✓ | CUDA · 2026-11-11 | Apache-2.0 | per-layer inputs (PLE) · 0.24.0 |
| Gemma-4-12B-it | `gemma4` | 12B | Q4_K_M · 7.1 GB | ✓ | — | — | ✓ | CUDA · 2026-10-25 | Apache-2.0 | |
| Gemma-4-26B-A4B-it | `gemma4` | 25.2B | Q4_K_M · 16.8 GB | ✓ | — | — | ✓ | CUDA · 2026-11-11 | Apache-2.0 | MoE — about 10 GB of RAM on a 12 GB GPU · 0.24.0 |
| Gemma-4-31B-it | `gemma4` | 31B | Q4_K_M · 18.3 GB | ✓ | — | — | ✓ | CUDA (H100 · Linux — with the server) · 2026-11-11 | Apache-2.0 | 24 GB of graphics memory or more · not run in the app's screens · 0.24.0 |
| Gemma-3-4B-it | `gemma3` | 4B | Q4_K_M · 2.5 GB | ✓ | — | — | — | CUDA · 2026-11-10 | Gemma Terms of Use | text only · 0.24.0 |
| Gemma-3-12B-it | `gemma3` | 12B | Q4_K_M · 7.3 GB | ✓ | — | — | — | CUDA · 2026-11-10 | Gemma Terms of Use | text only · 0.24.0 |
| Gemma-3-27B-it | `gemma3` | 27B | Q4_K_M · 16.5 GB | ✓ | — | — | — | CUDA (H100 · Linux — with the server) · 2026-11-11 | Gemma Terms of Use | text only · a 24 GB GPU is recommended · not run in the app's screens · 0.24.0 |
| Gemma-3-1B-it | `gemma3` | 1B | Q8_0 · 1.1 GB | ✓ | — | — | — | CUDA · 2026-11-10 | Gemma Terms of Use | Catalog file · 0.24.0 |
| Gemma-3-270M-it | `gemma3` | 270M | Q8_0 · 0.3 GB | ✓ | — | — | — | CUDA · 2026-11-10 | Gemma Terms of Use | Catalog file · 0.24.0 |
| GLM-4.7-Flash | `deepseek2` | 30B | Q4_K_M · 18.3 GB | ✓ | — | — | ✓ | CUDA · 2026-11-10 | MIT | MoE — about 10 GB of RAM on a 12 GB GPU · 0.24.0 |
| Llama-3.1-8B-Instruct | `llama` | 8B | Q4_K_M · 4.9 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-16 | Llama 3.1 Community License | |
| Llama-3.1-8B-Instruct | `llama` | 8B | Q8_0 · 8.5 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-16 | Llama 3.1 Community License | |
| Llama-3.2-3B-Instruct | `llama` | 3B | Q8_0 · 3.4 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 32 KB emulation · 2026-10-16 | Llama 3.2 Community License | |
| Mistral-7B-Instruct-v0.3 | `llama` | 7B | Q4_K_M · 4.4 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-16 | Apache-2.0 | |
| Mistral-7B-Instruct-v0.3 | `llama` | 7B | Q8_0 · 7.7 GB | ✓ | ✓ | ✓ | | CUDA · Vulkan · 2026-10-16 | Apache-2.0 | |
| HyperCLOVAX-SEED-Text-Instruct-1.5B | `llama` | 1.5B | Q4_K_M · 1.1 GB | ✓ | ✓ | ✓ | — | CUDA · Vulkan · 2026-10-23 | HyperCLOVA X SEED Model License | |
| A.X-4.0-Light | `qwen2` | 7B | Q4_K_M · 4.4 GB | ✓ | ✓ | ✓ | ✓ | CUDA · Vulkan · 2026-11-09 | Apache-2.0 | context up to 16,384 |
| Midm-2.0-Base-Instruct | `llama` | 11.5B | Q4_K_M · 7.0 GB | ✓ | ✓ | ✓ | ✓ | CUDA · Vulkan · 2026-11-10 | MIT | |
| kanana-1.5-8b-instruct-2505 | `llama` | 8B | Q4_K_M · 4.9 GB | ✓ | ✓ | ✓ | ✓ | CUDA · Vulkan · 2026-11-10 | Apache-2.0 | |
| Kanana-2-30B-A3B-Thinking-2601 | `deepseek2` | 30B | Q4_K_M · 18.6 GB | ✓ | — | — | ✓ | CUDA · 2026-11-10 | Kanana License Agreement | MoE — about 11 GB of RAM on a 12 GB GPU · 0.24.0 |
| MiniCPM5-2B | `llama` | 2B | Q4_K_M · 1.6 GB | ✓ | ✓ | ✓ | ✓ | CUDA · Vulkan · 2026-10-23 | Apache-2.0 | |

All CUDA checks ran on an RTX 4070 Ti. Files outside the list run too when their architecture and format are in sections 2 and 3 —
add them with **Add a GGUF file** or **Find models** (the engine checks a file before loading it). License conditions (use policies,
commercial use) are in [the user guide's supported models](user-guide.md#supported-models) and in the app's model descriptions.

## 5. By graphics memory and RAM

Files GeulPU has run, by graphics memory. A dense model needs the file and the context (KV cache) in graphics memory; an MoE model keeps
the experts that do not fit in RAM (that much RAM must be free as well).

| Graphics memory | Dense models | MoE models (need extra RAM) |
|---|---|---|
| 4 GB | Qwen3-0.6B Q8_0 · Qwen3.5-0.8B Q8_0 · Gemma-3-270M Q8_0 · Gemma-3-1B Q8_0 · HyperCLOVAX-SEED 1.5B Q4_K_M · MiniCPM5-2B Q4_K_M | — |
| 6 GB | Qwen3-1.7B Q8_0 · Qwen2.5-1.5B Q8_0 · Qwen3-4B Q4_K_M · Qwen3.5-4B Q4_K_M · Gemma-3-4B Q4_K_M · Gemma-4-E2B Q4_K_M · Llama-3.2-3B Q8_0 · Qwen2.5-3B Q8_0 | — |
| 8 GB | 7B · 8B · 9B Q4_K_M (Qwen3-8B · Qwen3.5-9B · Qwen2.5-7B · R1-Distill-Qwen-7B · R1-Distill-Llama-8B · Llama-3.1-8B · Mistral-7B · A.X 4.0 Light · Kanana 1.5) · Gemma-4-E4B Q4_K_M · Qwen3-4B Q8_0 | — |
| 12 GB | 7B · 8B Q8_0 · Mi:dm 2.0 Q4_K_M · Gemma-4-12B Q4_K_M · Gemma-3-12B Q4_K_M · 14B Q4_K_M (with a shorter context) | Qwen3.6-35B-A3B (about 10.5 GB of RAM) · GLM-4.7-Flash (about 10 GB) · Kanana-2-30B-A3B (about 11 GB) · Gemma-4-26B-A4B (about 10 GB) |
| 16 GB and more | Qwen2.5-14B · Qwen2.5-Coder-14B · R1-Distill-Qwen-14B Q4_K_M | as above, with less RAM |
| 24 GB and more | Gemma-3-27B Q4_K_M (about 17 GB at a context of 4,096) · Gemma-4-31B Q4_K_M (about 20 GB) — measured on the remote H100 server (they do not fit on this PC) | Qwen4-35B-A3B Q4_K_M (1.0.0 — the 14 GB n-gram embedding table and the weights outside the experts stay in graphics memory, the experts that do not fit go to RAM; it does not fit a 16 GB GPU — checked on the remote H100 server with 16 and 64 experts per layer in graphics memory) |

## 6. Not yet supported

| Architecture (GGUF) | Models | Why · plan |
|---|---|---|
| `glm4moe` | GLM-4.5 · 4.6 · 4.7 (355B) · GLM-4.5-Air (106B) | no such architecture yet — ordinary (GQA) attention + MoE. The only GLM GeulPU takes is GLM-4.7-Flash (`deepseek2`) |
| `glm-dsa` | GLM-5 · 5.1 · 5.2 · 5.3 (754B) | no such architecture yet — the same MLA + MoE as `deepseek2` plus DSA (sparse attention over 2,048 keys per query) and 64 heads. About 450 GB at 4 bits |
| `glm5-next` | GLM-5.3-Flash (321B) | no such architecture yet — linear-attention layers, DSA layers, mHC and image input. About 190 GB at 4 bits |
| other `deepseek2` models | DeepSeek-V3 · R1 · Kimi-K2 · DeepSeek-V2 (-Lite) | files with expert group selection, softmax routing or MTP layers are not taken yet |
| `qwen3moe` | Qwen3-235B-A22B | 235B is unverified. See section 2 for 30B-A3B and Coder. |
| `phi3` | Phi-4 Mini | Tool calling is unsupported. See section 2 for verified chat files. |
| `mixtral` and others | Mixtral | no such architecture yet |
| `raon1` | Raon-1 mini (Krafton) | planned — stage 24-3 of the 0.24.0 plan, moved to a later release |
| `gemma4` | E2B, E4B and 26B-A4B | Full F16 files are unverified. See section 2 for Q8_0 and BF16. |
| `exaone4` | EXAONE 4.5 | Support covers selected 4.0 files only. |
| `gemma3` | 1B IQ4_XS | Only a synthetic header has been checked. |
| Image and audio input | vision and audio parts of multimodal models | text only |

**v1.0.10** supports the specific combinations in section 2. For example, we verified Q5_1 in selected mixed Gemma 3 and Qwen2.5 files and in Gemma 4 MXFP4_MOE.

Vulkan remains unavailable in the release for `qwen35`, `qwen35moe`, `gemma4`, `gpt-oss`, `lfm3`, `granite`, `lfm2`, `lfm2moe`, `spark2_5`, `gemma2`, `gemma3`, `deepseek2`, `qwen4exp` and `inkling2_loop`.
Fast mode remains unavailable for these architectures except `qwen35`. The newer architectures also lack speculative decoding and the prompt cache.

`deepseek2` decoding is still slower than llama.cpp's fastest configuration (about 0.6–0.85 times; long prompts are processed
1.5–1.75 times faster — [문서/MoE전문가캐시.md](../문서/MoE전문가캐시.md)). `gemma3` is slower than llama.cpp as well (decoding at about 0.65–0.9 times,
prompt processing at about 0.6–1.05 times — [구조/gemma3/기록.md](../구조/gemma3/기록.md)). So are Gemma 4 E2B · E4B (decoding at
about 0.8 times, prompt processing at about 0.7–1.03 times — [구조/gemma4/기록.md](../구조/gemma4/기록.md)). So is Gemma 4 26B-A4B
(decoding at about 0.7–0.8 times on an H100 NVL MIG slice; prompt processing at about 0.72 times for 2,048 tokens and 1.43 times
for 512 — same record).

## 7. Checked hardware

| GPU | Architecture | OS · backend | What was checked |
|---|---|---|---|
| RTX 4070 Ti 12 GB | Ada (sm_89) | Windows · CUDA · Vulkan | reference PC — every architecture, format and model file up to 0.24 against the CPU reference, bit for bit; the 32 KB shared-memory limit emulated. The output of a single BF16 · F16 tensor-core instruction (`mma`) equals the bit model of family A (Ampere · Ada) — 1.0.0's BF16 fast-mode engine has not been run on this card |
| RTX 3080 Ti · RTX 5070 | Ampere · Blackwell | Windows · CUDA | the reproducibility check (DeepSeek-R1-Distill-Qwen-7B Q8_0 — 32 math problems, 82,673 steps): outputs and logits bit-identical to the 4070 Ti |
| Radeon RX 9060 XT | RDNA4 | Windows · Vulkan (two PCs, two drivers) | the same check equal to the CUDA reference in all 82,673 steps (exact mode) |
| Intel UHD Graphics 770 | integrated GPU | Windows · Vulkan (32 KB shared memory) | five requests · 240 steps of Qwen2.5-1.5B Q4_K_M with logits equal to CUDA (0.12.0) |
| H100 NVL — MIG 3g.47gb | Hopper (sm_90) | Linux · CUDA (remote server) | 0.12.1's reproducibility test 24/24; 0.24.0's GLM-4.7-Flash, Kanana-2, Gemma 3 4B · 12B and Gemma 4 26B-A4B modules and test outputs byte-identical to the 4070 Ti (for the 26B-A4B, between the 4070 Ti's expert cache and all experts in VRAM here). The Gemma 3 27B and Gemma 4 31B, which do not fit on the 4070 Ti, are verified here (their modules are byte-identical; chat checked with the server). The 0.24.0 release package's reproducibility check gives 32/32 equal to the reference outputs (2026-11-21). 1.0.0: fast mode for BF16 files (contract 1.4 · 2.3) — Qwen3-8B BF16's execution paths agree with each other and all logit rows equal the family-H CPU reference. Qwen4-35B-A3B (all logit rows equal to the CPU reference; the app run through its API with chat and tool calls) and Inkling 2 Q8_0 · Q4_K_M (the five execution paths agree, no mismatch with the CPU reference); the test outputs of twelve models of the other architectures are byte-identical to those from before Qwen4 and Inkling 2 were added |
| Tesla V100-SXM2 16 GB | Volta (sm_70 — compute capability 7.0) | Linux · CUDA with replacement instructions · Vulkan (Ubuntu 24.04, NVIDIA driver 580); Windows · CUDA with replacement instructions (Windows 11, NVIDIA data-center driver 582.99 — the card runs compute-only (TCC), so Vulkan does not see it) | Windows (the 1.0.0 release package, 2026-12-14): from an empty data folder the app picks CUDA by itself, loads Qwen2.5-7B-Instruct Q4_K_M and chats; after a restart the same request gives the same tokens and logit hashes; the same request run with the 0.24.1 package gives the same tokens and logit hashes in fast mode (8-bit KV cache and fast attention) and in exact mode; the reproducibility check gives 32/32 equal to the reference outputs; the hardware diagnosis passes. Windows (the 0.24.1 release package, 2026-12-06): from an empty data folder the app picks CUDA by itself, loads Qwen2.5-7B-Instruct Q4_K_M and chats; after a restart the same request gives the same tokens and logit hashes; the reproducibility check gives 32/32 equal to the reference outputs; the hardware diagnosis passes. The rest on Linux: Vulkan (0.24.0): Qwen2.5-7B-Instruct Q4_K_M and Q8_0 in exact mode — tokens, all logits of 48 steps and logit-lens values bit-identical to the H100 on CUDA; the Linux package installed fresh (add a model, load, chat, CLI). CUDA for compute capability 7.x (after 0.24.0): the same two files give the same 48 logit rows and logit-lens values as the H100; four structure-regression cases (Qwen2.5-7B fast mode with the 8-bit KV cache and fast attention, Llama-3.2-3B Q8_0, MiniCPM5-2B, Qwen3-0.6B Q8_0) equal the RTX 4070 Ti's records; Qwen3.5-9B Q4_K_M (exact and fast mode) and a Qwen3.8-14B fine-tune, architectures that run on CUDA only: the five execution paths agree with each other (not yet compared with another GPU); the app picks CUDA by itself, builds the module, loads in exact and fast mode and passes its hardware diagnosis. Speed on this card with Qwen2.5-7B Q4_K_M, exact mode, against Vulkan on the same card: generation 101 vs 65 tokens/s, a 2,048-token prompt 876 vs 623 tokens/s, eight concurrent requests 166 vs 133 tokens/s; fast mode (CUDA only) 120 tokens/s, 1,813 tokens/s and 245 tokens/s |
| RTX 6000 Ada · H100 NVL MIG · A100 MIG 7g.40gb | Ada · Hopper · Ampere | Linux · CUDA — independent test by UPM GING (0.21.0) | reproducibility kit 144/144, reproducibility check 32/32, all of their own suites passed ([repro-kit/independent](../repro-kit/independent/upm-ging-2026-11/README.md)) |

This page is updated in every release that changes the architectures, formats or model list. Changes are listed in
[CHANGELOG.md](../CHANGELOG.md).
