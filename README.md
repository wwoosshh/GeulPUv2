<div align="center">

<img src="docs/img/logo.png" width="88" alt="GeulPU">

# GeulPU

**Run language models on your own GPU and reproduce results bit for bit.**

Chat with GGUF models or use the OpenAI-compatible API.<br>Record a run, branch from any token and compare models or quantizations in the debugger.

[![Release](https://img.shields.io/github/v/release/wwoosshh/GeulPUv2?label=release&color=10b981)](https://github.com/wwoosshh/GeulPUv2/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/wwoosshh/GeulPUv2/ci.yml?branch=main&label=CI)](https://github.com/wwoosshh/GeulPUv2/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-39474e)](LICENSE)

[Download](https://github.com/wwoosshh/GeulPUv2/releases/latest)　·　[Release notes](CHANGELOG.md)　·　[한국어](README.ko.md)

<!-- geulpu-doc v1.0.10 2027-01-02 v0.5.0 2026-10-18 0b40786a3cf7f0ff -->
<p align="center"><sub>Doc version <b>v1.0.10</b> · 2027-01-02 · <a href="docs/versions.md">Version index</a></sub></p>

</div>

## Documentation

<p align="center">
  <a href="docs/user-guide.md"><img src="docs/img/readme/start-en.svg" width="264" alt="Get started · Install and run a model"></a>
  <a href="docs/support.md"><img src="docs/img/readme/models-en.svg" width="264" alt="Model support · GPUs, formats and VRAM"></a>
  <a href="docs/debugger-guide.md"><img src="docs/img/readme/debug-en.svg" width="264" alt="Debugger · Record, replay and branch"></a>
  <a href="docs/model-evaluation-guide.md"><img src="docs/img/readme/evaluate-en.svg" width="264" alt="Evaluation · Build and compare GGUF files"></a>
  <a href="docs/research-guide.md"><img src="docs/img/readme/research-en.svg" width="264" alt="Research · Design reproducible runs"></a>
  <a href="docs/development.md"><img src="docs/img/readme/build-en.svg" width="264" alt="Development · Build, test and contribute"></a>
</p>

<p align="center">
  <a href="docs/python-api.md">Python API</a>　·　<a href="docs/cli.md">CLI</a>　·　<a href="docs/llama-replay.md">llama.cpp replay</a>　·　<a href="docs/glossary.md">Glossary</a>　·　<a href="docs/versions.md">All docs and versions</a>
</p>

<details>
<summary>Project information and contributing</summary>

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Privacy](PRIVACY.md) · [MIT License](LICENSE) · [Citation](CITATION.cff) · [PyPI](https://pypi.org/project/geulpu/) · [Versioning](docs/versioning.md)

<a id="where-geulpu-is-going"></a>
GeulPU helps you change one condition in a local run and trace the first token where the results diverge. Explore the [research archive](https://github.com/wwoosshh/GeulPU) and [experiments](experiments/README.md).

</details>

## Why changing the batch leaves the answer intact

Imagine sending the same question twice, once alone and once alongside seven other requests. If the top two tokens are close, even a small rounding difference can change the next word and everything that follows.

GeulPU keeps **the score of every candidate token** invariant. In Exact mode, it uses exact integer sums for dot products and fixes the order and rounding of floating-point operations. With the same model file, input tokens and settings, the scores, called **logits**, match bit for bit across batch sizes and supported GPUs.

![The same request run alone and in a batch of eight produced matching tokens and log probabilities in a replay test](docs/img/readme/invariance-en.svg)

In a [published test](docs/same-bits.md), Qwen2.5-7B-Instruct Q4_K_M generated 160 tokens per run. All five solo runs and all five batched runs matched the reference tokens and log probabilities. This test used GeulPU 0.15.0 on an RTX 4070 Ti.

**Try it yourself**　Load a model, then run this command from the repository root.

```sh
python 도구/same_bits.py --url http://127.0.0.1:44544/v1 --label GeulPU --strict
```

For random sampling, keep the seed fixed too. Changing the model or quantization can change the scores. Fast mode with BF16 tensor cores can differ across GPU families. Choose **Exact** for comparisons across devices.

[Precision contract](계약/contract.md)　·　[Prompt cache study](docs/prompt-cache-reproducibility.md)　·　[Reproduction kit](repro-kit/README.md)

## Supported models and hardware

Run on a GPU under **Windows 10 or 11 x64** or **Linux x86-64** (glibc 2.34+). Use CUDA on NVIDIA or Vulkan 1.3 on compatible GPUs including AMD and Intel. A CUDA fallback covers compute capability 7.x, including the V100. macOS and CPU-only inference are unsupported.

Choose a GGUF format at the intersection of your model and GPU. This table describes **release v1.0.10**. Vulkan memory figures refer to shared memory per workgroup.

| Model | CUDA | Vulkan ≥ 48 KB | Vulkan 32 KB ¹ |
|:--|:--|:--|:--|
| Qwen2.5 · Coder | Q8_0 · Q4_0 · K · IQ4_XS · FP | Q8_0 · Q4_0 · K · FP | Q8_0 · Q4_0 · K |
| Qwen3 | Q8_0 · Q4_0 · K · IQ4_XS · FP | Q8_0 · Q4_0 · K · FP | Q8_0 · Q4_0 · K |
| Llama 3.1 / 3.2 · Mistral 7B v0.3 | Q8_0 · Q4_0 · K · IQ4_XS · FP | Q8_0 · Q4_0 · K · FP | Q8_0 · Q4_0 · K |
| Qwen3.5 / 3.8 | Q8_0 · K · IQ4_XS · FP | — | — |
| Underdog Saluki 27B | IQ2-mix ↓ | — | — |
| Ingot-I / II / III Affine 9B | IQ3_S · IQ3_XXS ↓ | — | — |
| Qwen3.5 / 3.6 MoE | Q8_0 · K · IQ4_XS · FP | — | — |
| Qwen3 MoE · 30B-A3B / Coder | K · Q8_0 · IQ4_XS ↓ | — | — |
| EXAONE 4.0 · 1.2B / 32B | Q8_0 · K · IQ4_XS · BF16 ↓ | — | — |
| Phi-3 Mini 4K / 3.5 Mini / 4 Mini / 4 | Q8_0 · K · IQ · FP ↓ | — | — |
| Qwen4-35B-A3B | K | — | — |
| GPT-OSS · 20B | MXFP4 · Q8_0 · Q4_K_M ↓ | — | — |
| LFM3 · 1.7B | Q4_K_M · Q8_0 | — | — |
| Granite 3.3 Instruct · 2B / 8B | Q4_K_M · Q8_0 | — | — |
| LFM2 · 350M / 700M / 1.2B | Q4_K_M · Q8_0 | — | — |
| LFM2.5 · 350M / 1.2B Instruct / 2.6B | Q4_K_M · Q8_0 | — | — |
| LFM2.5 · 8B-A1B (MoE) | Q4_K_M · Q8_0 | — | — |
| Spark-X2.5 · X2.6 4B | Q4_K_M | — | — |
| Gemma 2 IT · 2B / 9B | Q4_K_M · Q8_0 | — | — |
| Gemma 3 · 270M / 1B | Q8_0 · K | — | — |
| Gemma 3 · 4B / 12B / 27B | Q8_0 · K | — | — |
| Gemma 4 · 12B / 31B | Q8_0 · K | — | — |
| Gemma 4 · E2B / E4B / 26B-A4B | K · Q8_0 · BF16 | — | — |
| GLM-4.7-Flash · Kanana-2-30B-A3B | K | — | — |
| Inkling-2-Mini | Q8_0 · Q4_K_M ² | — | — |

- DeepSeek-R1-Distill-Qwen and A.X 4.0 Light use the Qwen2.5 row. DeepSeek-R1-Distill-Llama, HyperCLOVAX-SEED, MiniCPM5, Mi:dm 2.0 and Kanana 1.5 use the Llama row.
- **↓** Formats vary by size and source. Check the file combinations in the table below.
- **K** covers Q4_K_M, Q5_K_M and Q6_K. **FP** covers F16, BF16 and F32. **—** means unsupported.
- **¹** Vulkan with 32 KB requires a head size of 128 and RoPE over the whole head.
- **²** Inkling 2 takes Q8_0 or Q4_K_M with Q8_0 attention, embeddings and output.

### v1.0.10 · Spark-X 4B

CUDA exact mode passed 36-layer generation and repeated chat.

| XHToken GGUF | CUDA · V100 16 GB | Vulkan |
|:--|:--|:--|
| Spark-X2.5 4B | Q4_K_M | — |
| Spark-X2.6 4B | Q4_K_M | — |

[File checks and limits](docs/support.md)

### v1.0.9 · LiquidAI LFM2.5-8B-A1B

Both files passed all 24 layers and repeated chat tests in CUDA exact mode.

| LFM2.5-8B-A1B | CUDA · V100 16 GB | Vulkan |
|:--|:--|:--|
| Q4_K_M | ✓ | — |
| Q8_0 | ✓ | — |

[File checks and limits](docs/support.md)

### v1.0.8 · GPT-OSS 20B

| GPT-OSS 20B | CUDA · V100 16 GB | Vulkan |
|:--|:--|:--|
| ggml-org MXFP4 | ✓ | — |
| Unsloth Q8_0 | ✓ | — |
| Unsloth Q4_K_M | ✓ | — |

We verified 24-layer generation, chat and streaming in CUDA exact mode for all three files.

See [file checks and limits](docs/support.md).

### v1.0.7 · LiquidAI LFM3 1.7B

Chat ran on the original Q4_K_M and Q8_0 files in CUDA exact mode on a 16 GB V100.
With thinking disabled, Q4_K_M answered some arithmetic prompts incorrectly. See [test results and limitations](docs/support.md).

### Added in v1.0.6 · CUDA exact mode

We tested four original IBM Granite 3.3 Instruct files on a 16 GB V100.

| IBM Granite 3.3 | Q4_K_M | Q8_0 |
|:--|--:|--:|
| Instruct 2B | 1.44 GiB | 2.51 GiB |
| Instruct 8B | 4.60 GiB | 8.09 GiB |

Sizes are for the GGUF files on disk. All 40 layers ran on each file. Logits matched the CPU reference bit for bit, and each of three prompts produced the same reply twice.

### Added in v1.0.5 · CUDA exact mode

| Model · 모델 | GGUF | Verification · 검증 |
|:--|:--|:--|
| LFM2 350M | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2 700M | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2 1.2B | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2.5 350M | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2.5 1.2B Instruct · LiquidAI | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2.5 1.2B Instruct · bartowski | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2.5 2.6B | Q4_K_M · Q8_0 | V100 · 30 layers · 실파일 30층 · CPU ✓ |

[Verification log](문서/모델지원작업.md) · We checked generation and repeated chat on all 14 files. Some files repeated an incorrect sum. [Results by format](docs/support.md)

### Added in v1.0.4 · CUDA exact mode

| Model · 모델 | GGUF | Verification · 검증 |
|:--|:--|:--|
| Gemma 2 2B | Q4_K_M · Q8_0 | V100 · 26 layers · 실파일 26층 · CPU ✓ · Chat ✓ |
| Gemma 2 9B | Q4_K_M · Q8_0 | V100 · 42 layers · 실파일 42층 · CPU ✓ · Chat ✓ |
| Gemma 2 27B | Q4_K_M · Q8_0 | Header only · 머리만 |

[Verification log](문서/모델지원작업.md) · All four 2B and 9B files passed generation and repeated chat checks. Execution on 27B remains unverified.

### Added in v1.0.3 · CUDA exact mode

We tested all 64 layers and repeated chat with a 1,024-token context for each file. The engine skips the extra prediction layer in MTP files.

| Model · 모델 | GGUF | Embedding → output · 입력 → 출력 | CUDA |
|:--|:--|:--|:--|
| [Saluki 27B · Base](https://huggingface.co/LoyalAI/Underdog-Saluki-27B-1.0/tree/d258ed882da9a5105cc9dfce55af15b6cb63ae62) | IQ2-mix | IQ1_M → IQ3_S | V100 16GB |
| [Saluki 27B · MTP](https://huggingface.co/Kujirachan/Underdog-Saluki-27B-1.0-MTP-GGUF/tree/5d92db9b7aa466a7c8f55e26dac2e366c36e8e5b) | IQ2-mix | IQ1_M → IQ3_S | V100 16GB |
| [Saluki 27B · MTP Abliterated](https://huggingface.co/Kujirachan/Underdog-Saluki-27B-1.0-MTP-Abliterated-GGUF/tree/c1d826d73831efcb819d9d64c625f0fab56ae8fc) | IQ2-mix | IQ1_M → IQ3_S | V100 16GB |

### Added in v1.0.2 · CUDA exact mode

All three files mix IQ3_S, IQ3_XXS, IQ4_XS, Q6_K and Q8_0 projections. We tested all 32 layers and repeated chat for each file on a V100.

| Model · 모델 | Embedding · 입력 | Output · 출력 | CUDA |
|:--|:--|:--|:--|
| [Ingot-I Affine 9B](https://huggingface.co/dendriteholdings/Ingot-I-Affine-9B/tree/c025f0e55faaaa2ffbae1ecb5f446c8adc75b1a8) | IQ3_XXS | IQ3_XXS | V100 |
| [Ingot-II Affine 9B](https://huggingface.co/dendriteholdings/Ingot-II-Affine-9B/tree/ca21ba1a1bef4dd4a9fa189b1f95bc1911dc8814) | Q2_K | IQ4_XS | V100 |
| [Ingot-III Affine 9B](https://huggingface.co/dendriteholdings/Ingot-III-Affine-9B/tree/14d5bd5f01a53cd22ee80c9c3b775549e939ad90) | IQ3_XXS | IQ3_XXS | V100 |

### Added in v1.0.1 · CUDA exact mode

We tested the following files individually. **4L** marks tests on four-layer synthetic files. All other rows use full files. Check the GGUF header in the app before downloading because files with the same label can use different tensor formats.

| Model · 모델 | GGUF | CUDA |
|:--|:--|:--|
| EXAONE 4.0 1.2B | LGAI-EXAONE BF16 · Q8_0 · Q4_K_M · Q5_K_M · Q6_K · IQ4_XS | V100 |
| EXAONE 4.0 32B | LGAI-EXAONE Q8_0 · Q4_K_M · Q5_K_M · Q6_K · IQ4_XS | H100 |
| Phi-3 Mini 4K Instruct | Microsoft q4 · F16 | V100 |
| Phi-3 Mini 4K Instruct | bartowski Q8_0 · Q4_K_M · IQ4_XS · IQ4_NL · Q3_K_M · IQ3_M · IQ3_S | V100 |
| Phi-3 Mini 4K Instruct | bartowski IQ3_XS⁸ · IQ3_XXS⁸ · Q2_K⁸ · IQ2_M⁸ · IQ2_S⁸ · IQ2_XS⁸ · IQ2_XXS⁸ | V100 |
| Phi-3.5 Mini Instruct | bartowski Q8_0 · Q4_K_M · Q5_K_M · Q6_K · IQ4_XS⁸ | V100 |
| Phi-4 Mini Instruct | Unsloth BF16 · Q8_0 · Q4_K_M · Q5_K_M · Q6_K | V100 |
| Phi-4 Mini Instruct | bartowski Q4_0 · Q4_1 · Q4_K_S · Q4_K_L · Q5_K_S · Q5_K_L · Q6_K_L | V100 |
| Phi-4 Mini Instruct | bartowski Q2_K · Q2_K_L · Q3_K_S · Q3_K_M · Q3_K_L · Q3_K_XL | V100 |
| Phi-4 Mini Instruct | bartowski IQ4_XS · IQ4_NL · IQ3_M · IQ3_XS · IQ3_XXS · IQ2_M | V100 |
| Phi-4 14B | bartowski Q4_K_M · Q4_K_L · Q5_K_L · Q6_K_L · Q4_0 · Q4_1 · Q3_K_M · Q3_K_XL · Q2_K · Q2_K_L | V100 |
| Phi-4 14B | bartowski IQ4_XS · IQ4_NL · IQ3_M · IQ3_XS · IQ2_XS · IQ2_M · IQ2_S | V100 |
| Phi-4 14B | bartowski F16 | H100 |
| Gemma 4 E2B | Q8_0 · BF16 · Google QAT Q4_0 | V100 |
| Gemma 4 E4B | Q8_0 | V100 |
| Gemma 4 E4B | BF16 | H100 |
| Gemma 4 12B | Google QAT Q4_0 · Unsloth Q4_0 (6 × Q4_1 down) | V100 |
| Gemma 4 12B `humanizer` | Q4_K_M · Q6_K | V100 |
| Gemma 4 26B-A4B | Google QAT Q4_0 · Unsloth UD-IQ4_NL | V100 |
| Gemma 4 26B-A4B | Q8_0 · Unsloth MXFP4_MOE | H100 |
| Gemma 4 26B-A4B | BF16³ | H100 |
| Gemma 3 270M / 1B | Q4_K_M · Q5_K_M · Q6_K | V100 |
| Gemma 3 270M | IQ4_XS + IQ4_NL + Q5_1 | V100 |
| Qwen2.5 0.5B Instruct | Q4_0 · Q4_K_M · Q5_K_M | V100 |
| Qwen2.5 0.5B Instruct | Q2_K · Q3_K_M⁴ | V100 |
| Qwen3 0.6B / Qwen2.5 1.5B Instruct / Llama 3.2 1B Instruct | Q4_0 · Q4_1 down · Q6_K output | V100 |
| Qwen3 0.6B / Qwen2.5 1.5B Instruct / Llama 3.2 1B Instruct | Q2_K⁵ · Q3_K_M · IQ3_M | V100 |
| Qwen3 0.6B / Qwen2.5 0.5B · 1.5B Instruct | IQ3_XS⁶ · IQ2_M | V100 |
| Qwen3 0.6B / Llama 3.2 1B Instruct | IQ4_NL | V100 |
| Qwen3 0.6B | IQ3_XXS · UD-IQ3_XXS · UD-IQ2_M | V100 |
| Qwen3 0.6B | UD-Q2_K_XL · UD-Q3_K_XL | V100 |
| Llama 3.2 1B Instruct | UD-IQ2_M · UD-IQ2_XXS⁷ | V100 |
| Qwen3-30B-A3B / Qwen3-Coder-30B-A3B-Instruct | Q4_K_M | H100 |
| Qwen3-30B-A3B | IQ4_XS · Q5_K_M · Q6_K · Q8_0 | H100 |
| Qwen3.5 0.8B | bartowski Q4_K_L · Q5_K_L | V100 |
| Qwen3.5 2B | bartowski Q4_K_L | V100 |
| Qwen3.5-35B-A3B / Qwen3.6-35B-A3B | bartowski Q4_K_L · Q5_K_L · Q6_K_L | H100 |
| Qwen3.5-35B-A3B / Qwen3.6-35B-A3B | Unsloth UD-Q4_K_XL · UD-Q5_K_XL · UD-Q6_K_XL | H100 |
| Qwen3.5-35B-A3B / Qwen3.6-35B-A3B | Unsloth UD-Q3_K_XL · UD-Q2_K_XL · UD-IQ2_M · UD-IQ2_XXS | H100 |
| Qwen3.5-35B-A3B / Qwen3.6-35B-A3B | Unsloth UD-IQ4_NL · UD-IQ3_S · UD-IQ3_XXS | H100 |
| Qwen3.5-35B-A3B | Unsloth Q3_K_S · Q3_K_M | H100 |
| Qwen3.6-35B-A3B | bartowski Q4_K_M · IQ4_XS | H100 |
| Qwen3.6-35B-A3B | Unsloth UD-Q5_K_M · UD-Q6_K · UD-Q8_K_XL | H100 |
| Qwen3.6-35B-A3B | Unsloth UD-IQ4_XS · MXFP4_MOE | H100 |
| Qwen3.6-35B-A3B | Unsloth UD-IQ4_NL_XL | H100 |
| Qwen3.6-35B-A3B | Unsloth UD-Q3_K_S · UD-Q3_K_M · UD-IQ1_M | H100 |
| Qwen3.6-35B-A3B | HauhauCS Q5_K_P · Q6_K_P · Q8_K_P | H100 |
| Qwen3.8-27B | HauhauCS Q4_K_P · Q5_K_P · Q6_K_P · Q8_K_P | H100 |
| `qwen35` / `qwen35moe` | Q8_0 output · Q8_0 tied embeddings | V100 · **4L** |
| `qwen35` / `qwen35moe` | QKV · Q8_0 + Q4_K / Q6_K | V100 · **4L** |
| `qwen35` | IQ4_XS gate + Q5_K up | V100 · **4L** |

- **³** Merge the two BF16 shards into one GGUF before loading.
- **⁴** These two Qwen2.5 0.5B files mix IQ4_NL with other formats. The Q2_K file uses Q3_K down projections and contains no Q2_K tensors.
- **⁵** These three models use Q2_K layers. We also verified a Qwen3 0.6B file with Q2_K embeddings and a separate Q6_K output head.
- **⁶** The Qwen2.5 0.5B IQ3_XS file mixes IQ4_NL, Q5_0 and IQ3_S. The other two use IQ3_XXS tensors.
- **⁷** Qwen3 0.6B UD-IQ2_XXS repeated its response on all three prompts. We do not recommend it for chat. Llama 3.2 1B Instruct passed the chat test with the same format.
- **⁸** On Phi-3 Mini 4K, IQ3_XS · IQ3_XXS · IQ2_M each hit the 128-token limit on one of three prompts. Q2_K · IQ2_S · IQ2_XS each hit it twice. IQ2_XXS reached the limit on all three. Phi-3.5 Mini IQ4_XS reached the same limit on the greeting. These files remain available for manual use and are excluded from automatic recommendations.

**Chat validation pending**　The Unsloth UD-IQ1_S and UD-IQ1_M files for Qwen3 0.6B and Llama 3.2 1B Instruct ran through all layers but hit the 128-token limit on all three prompts. The app excludes these four files from automatic recommendations.

[File compatibility and VRAM](docs/support.md)　·　[Model validation log (Korean)](문서/모델지원작업.md)
