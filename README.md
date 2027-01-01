<div align="center">

<img src="docs/img/logo.png" width="88" alt="GeulPU">

# GeulPU

**Run language models on your own GPU and reproduce results bit for bit.**

Chat with GGUF models or use the OpenAI-compatible API.<br>Record a run, branch from any token and compare models or quantizations in the debugger.

[![Release](https://img.shields.io/github/v/release/wwoosshh/GeulPUv2?label=release&color=10b981)](https://github.com/wwoosshh/GeulPUv2/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/wwoosshh/GeulPUv2/ci.yml?branch=main&label=CI)](https://github.com/wwoosshh/GeulPUv2/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-39474e)](LICENSE)

[Download](https://github.com/wwoosshh/GeulPUv2/releases/latest)　·　[Release notes](CHANGELOG.md)　·　[한국어](README.ko.md)

<!-- geulpu-doc v1.0.0+dev 2027-01-01 v0.5.0 2026-10-18 ad299a95166799f1 -->
<p align="center"><sub>Doc version <b>v1.0.0+dev</b> · 2027-01-01 · <a href="docs/versions.md">Version index</a></sub></p>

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

Choose a GGUF format at the intersection of your model and GPU. This table describes **release v1.0.0**. Vulkan memory figures refer to shared memory per workgroup.

| Model | CUDA | Vulkan ≥ 48 KB | Vulkan 32 KB ¹ |
|:--|:--|:--|:--|
| Qwen2.5 · Coder | Q8_0 · Q4_0 · K · IQ4_XS · FP | Q8_0 · Q4_0 · K · FP | Q8_0 · Q4_0 · K |
| Qwen3 | Q8_0 · Q4_0 · K · IQ4_XS · FP | Q8_0 · Q4_0 · K · FP | Q8_0 · Q4_0 · K |
| Llama 3.1 / 3.2 · Mistral 7B v0.3 | Q8_0 · Q4_0 · K · IQ4_XS · FP | Q8_0 · Q4_0 · K · FP | Q8_0 · Q4_0 · K |
| Qwen3.5 / 3.8 | Q8_0 · K · IQ4_XS · FP | — | — |
| Qwen3.5 / 3.6 MoE | Q8_0 · K · IQ4_XS · FP | — | — |
| Qwen4-35B-A3B | K | — | — |
| Gemma 3 · 270M / 1B | Q8_0 | — | — |
| Gemma 3 · 4B / 12B / 27B | Q8_0 · K | — | — |
| Gemma 4 · 12B / 31B | Q8_0 · K | — | — |
| Gemma 4 · E2B / E4B / 26B-A4B | K | — | — |
| GLM-4.7-Flash · Kanana-2-30B-A3B | K | — | — |
| Inkling-2-Mini | Q8_0 · Q4_K_M ² | — | — |

- DeepSeek-R1-Distill-Qwen and A.X 4.0 Light use the Qwen2.5 row. DeepSeek-R1-Distill-Llama, HyperCLOVAX-SEED, MiniCPM5, Mi:dm 2.0 and Kanana 1.5 use the Llama row.
- **K** covers Q4_K_M, Q5_K_M and Q6_K. **FP** covers F16, BF16 and F32. **—** means unsupported.
- **¹** Vulkan with 32 KB requires a head size of 128 and RoPE over the whole head.
- **²** Inkling 2 takes Q8_0 or Q4_K_M with Q8_0 attention, embeddings and output.
- **Development build**　Gemma 3 270M and 1B have also been tested with Q4_K_M, Q5_K_M and Q6_K on CUDA. The app checks tensor types before download because GGUF labels alone can be ambiguous.

[File compatibility and VRAM](docs/support.md)　·　[Model validation log (Korean)](문서/모델지원작업.md)
