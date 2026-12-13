<div align="center">

<img src="docs/img/logo.png" width="112" alt="GeulPU logo">

# GeulPU

**Run language models on your own GPU — and get the same bits every time.**

A local LLM engine with a debugger: record a run, replay it bit for bit,<br>
branch from any token, and compare models and quantizations request by request.

[![Release](https://img.shields.io/github/v/release/wwoosshh/GeulPUv2?label=release&color=10b981)](https://github.com/wwoosshh/GeulPUv2/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/geulpu?label=pypi&color=10b981)](https://pypi.org/project/geulpu/)
[![Quick check](https://img.shields.io/github/actions/workflow/status/wwoosshh/GeulPUv2/ci.yml?branch=main&label=quick%20check)](https://github.com/wwoosshh/GeulPUv2/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23548056.svg)](https://doi.org/10.5281/zenodo.23548056)
![Windows x64 | Linux x86-64](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Linux%20x86--64-555)
![CUDA | Vulkan](https://img.shields.io/badge/GPU-CUDA%20%7C%20Vulkan-555)

[Install](#install) · [Features](#features) · [Debugger](#debugger) · [Benchmarks](#benchmarks) · [Docs](#documentation) ·
[Contributing](CONTRIBUTING.md) · [한국어](README.ko.md)

</div>

<p align="center">
  <img src="docs/img/readme/debugger.png" alt="The GeulPU debugger: a recorded run of 50 requests replayed — every request and branch is bit-identical" width="100%">
</p>

GeulPU runs GGUF models — Qwen3.6-35B-A3B (MoE), Qwen3.5, Qwen3, Qwen2.5, DeepSeek-R1-Distill, Llama 3, Mistral, Gemma 4, from 0.24.0 Gemma 3, GLM-4.7-Flash and Kanana-2, and from 1.0.0 Qwen4-35B-A3B and Inkling-2-Mini
([which models](#supported-models-and-hardware)) — on your own NVIDIA or AMD graphics card, with a chat
screen in the browser and an OpenAI-compatible API. Its arithmetic is fixed by a written **precision contract**, so every result is
bit-identical to a CPU reference implementation: the same request gives the same tokens and logits whatever the batch, the slot, the
prompt cache or speculative decoding — and, in exact mode, whatever the GPU.

That turns a local model into something you can **debug**. Record an agent session or a test set, replay it exactly, change one thing —
a token, a tool result, the quantization — and see the effect of that one change and nothing else.

## Features

- **Same bits, every time.** Batching, slots, the prompt cache and speculative decoding never change the output. In exact mode NVIDIA
  (CUDA) and AMD or other GPUs (Vulkan) agree too: 82,673 decoding steps of DeepSeek-R1-Distill-Qwen-7B were identical on three NVIDIA
  generations and a Radeon RX 9060 XT.
- **Debugger for local models.** Record runs, replay them bit for bit, find low-margin steps, branch from any token or edited request,
  and compare two runs request by request — from the app or from scripts.
- **Check llama.cpp runs.** Record a run of an unmodified llama-server — or just keep the conversation log — and let GeulPU recompute
  it with kernels that follow llama.cpp's CUDA arithmetic instruction by instruction, comparing tokens and log-probabilities bit for bit,
  on CUDA or Vulkan (runs made on an RTX 4070 Ti so far; from 0.22.0 — [docs/llama-replay.md](docs/llama-replay.md)).
- **Model evaluation for GGUF files.** Make a GGUF from a Hugging Face folder, check the conversion against the original files and the
  original (transformers) model, compare versions with a reference model and grade their answers (built-in GSM8K and MMLU-Pro sets),
  count what a fine-tune learned and forgot against the model before fine-tuning, and measure which matrix groups to keep at a higher
  precision — every result reproducible bit for bit (from 0.17.0; the [model evaluation guide](docs/model-evaluation-guide.md) walks
  through one round).
- **Research as experiments.** A study's question, criteria, plan, run records and results live in one experiment folder. For every
  run: each token's probability, rank, top candidates, entropy and margin, and the logit lens at every layer (the Jacobian lens with a J
  file fitted on the original model); branch from any step, compare two runs, and hand a run to another PC as one reproduction file that
  it checks bit for bit. Every screen feature is also a `GeulPU <command>`, so people and AI agents work on the same experiments with
  the same operations (from 0.23.0 — [user guide §3–6](docs/user-guide.md#3-experiments--question-plan-runs-and-results-in-one-folder),
  [CLI guide for agents](docs/cli.md)).
- **Fast where it matters.** With the default settings, prompts and generation are faster than llama.cpp at every length measured
  (0.76–0.97× its time on Qwen2.5-7B, down to 0.48× deep into a Llama-3.1-8B session); speculative decoding that is 3.5–4× faster on
  editing tasks *and* bit-identical; a prompt cache on the SSD that restores a coding agent's 15k-token prompt in
  0.3 s after a restart.
- **Works with your tools.** OpenAI-compatible, Anthropic Messages and OpenAI Responses APIs with tool calling for coding agents
  (tested with Qwen Code, OpenCode, Cline, Claude Code and Codex — the console's AI session starts them with the loaded model),
  log-probabilities, echo scoring and tokenization endpoints, and lm-evaluation-harness support.
- **Small and self-contained.** A download of about 1.5 MB that runs on the graphics driver alone — no CUDA toolkit, Python or
  PyTorch. The engine, GPU kernels, server and app are written in [글(geul)](https://github.com/wwoosshh/geul-lang), a programming
  language with Korean keywords, and built by its own compiler.

## Install

Windows 10 or 11 (64-bit) with an NVIDIA RTX 30-series or newer card (CUDA — from 0.24.1 also NVIDIA cards with compute capability 7.x
such as the Tesla V100), or another GPU with Vulkan 1.3 such as an AMD Radeon;
from 0.13.0 also Linux x86-64 (glibc 2.34 or later) with an NVIDIA card. Small models need 6 GB of graphics memory; 7B and 8B models
need 8 GB (Q4_K_M) or 12 GB (Q8_0).

**With Python** — one command ([PyPI](https://pypi.org/project/geulpu/)):

```powershell
pipx install geulpu   # or: uv tool install geulpu · pip install geulpu
geulpu                # opens http://127.0.0.1:44544 in your browser
geulpu --hf Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf   # or: download one GGUF from Hugging Face and load it
```

**Without Python** — download `GeulPU-<version>-windows-x64.zip` from the
[latest release](https://github.com/wwoosshh/GeulPUv2/releases/latest), extract it and run `GeulPU.exe`. The executable is not
code-signed: if Windows shows *Windows protected your PC*, choose **More info → Run anyway** (installing with `pipx` or `uv` avoids
this prompt). Release files are built from this repository by GitHub Actions, with their SHA-256 sums attached.

**On Linux** — `pipx install geulpu` works the same way; without Python, extract `GeulPU-<version>-linux-x64.tar.gz` and run
`./GeulPU`. The app prints its address instead of opening a browser (on a remote machine, forward the port first:
`ssh -L 44544:127.0.0.1:44544 <host>`). Downloads inside the app use the system's `curl`; from 0.22.0 the package also carries the Vulkan path, not yet
confirmed on a real Linux GPU ([On Linux](docs/user-guide.md#on-linux)).

Then open **Models → Find models**, download a file marked *Recommended for this PC*, and start chatting. The first message builds
kernels for your GPU (once per version, 10 seconds to a few minutes). The [user guide](docs/user-guide.md) walks through every screen.

## Use it from code

While a model is loaded, `http://127.0.0.1:44544/v1` is an OpenAI-compatible endpoint (any API key, any model name):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:44544/v1", api_key="geulpu")
r = client.chat.completions.create(
    model="geulpu",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
    seed=7, logprobs=True, top_logprobs=5,
    extra_body={"geulpu": {"logit_hash": True}},   # a 64-bit hash of every step's logits
)
print(r.choices[0].message.content)
```

Send the same request again — on this PC or another one with the same model file and computation mode — and you get the same tokens,
log-probabilities and logit hashes. The [API section of the user guide](docs/user-guide.md#use-it-from-other-programs-openai-compatible-api)
covers coding agents, scoring, tokenization and lm-evaluation-harness.

## Debugger

The debugger works on **runs** — an agent session or a test set — instead of single answers. Turn on recording, use your agent or
script against the API as usual, then work on the run from the app's **Debugger** screen or from
[`도구/debugger.py`](도구/debugger.py) (Python standard library only):

```bash
# Record an agent session, then replay and inspect it
python 도구/debugger.py record-start agent-session    # every /v1 request now goes into a run log
#   ... run your agent against http://127.0.0.1:44544/v1 ...
python 도구/debugger.py record-stop
python 도구/debugger.py replay agent-session          # send everything again and compare bit for bit
python 도구/debugger.py breakpoints agent-session     # low-margin steps, low-probability samples, tool calls
python 도구/debugger.py branch agent-session --request 3 --step 17   # continue from another token

# Run a test set on two quantizations and compare them request by request
python 도구/debugger.py run-set tests.jsonl q4km
python 도구/debugger.py load <id of the Q8_0 file>
python 도구/debugger.py run-set tests.jsonl q8
python 도구/debugger.py compare q4km q8
```

<p>
  <img src="docs/img/readme/observe.png" alt="Observing one request: every token with its probability, a low-margin step (determine 44.7 % vs check 43.7 %) and its top-10 alternatives" width="49%" align="top">
  <img src="docs/img/readme/compare.png" alt="Comparing two runs of the same requests: where Q4_K_M and Q8_0 first diverge, and the per-token log-probability difference" width="49%" align="top">
</p>

A run log is one JSONL file. Export it, import it on another PC and replay it there, or check it without a GPU against the precision
contract's CPU reference with [`도구/repro_check.py`](도구/repro_check.py). The [debugger guide](docs/debugger-guide.md) follows one test
set through every step.

## Benchmarks

**Determinism.** What changes the output, measured with the same GGUF files:

| Change | GeulPU | llama.cpp |
|---|---|---|
| 1 vs 8 concurrent requests — lm-evaluation-harness, gsm8k (100 items) | identical | 41 of 100 generations changed (b11643) |
| Speculative decoding on vs off | identical tokens and logits (17 requests × right, wrong and half-wrong drafts) | 2 of 8 greedy answers changed (b11721, `ngram-simple`) |
| Prompt cache restored from disk vs recomputed — 54 agent requests | identical (1,728 steps) | — |
| Another GPU — RTX 3080 Ti · 4070 Ti · 5070 · Radeon RX 9060 XT · Tesla V100 (exact mode) | identical (82,673 steps) | — |

llama.cpp does not aim for batch-invariant output; the comparison shows what changes when there is no such contract.

**Speed** — GeulPU's time divided by llama.cpp's (latest official release at the time of measurement — b11827 —, same GGUF, the faster
of its f16 and q8_0 KV caches; lower is better). RTX 4070 Ti (12 GB), Qwen2.5-7B-Instruct Q4_K_M, default settings (fast mode with the
8-bit KV cache and fast attention):

| Workload | GeulPU ÷ llama.cpp |
|---|---|
| Decoding (generation) at a depth of 8k / 32k / 64k tokens | 0.97 / 0.89 / 0.82× |
| Prompt of 512 / 2,048 / 8,192 / 32,768 / 65,536 tokens | 0.83 / 0.87 / 0.90 / 0.95 / 0.92× |
| 1,024 new tokens into a session 8k / 32k / 64k tokens deep | 0.90 / 0.92 / 0.76× |
| A recorded coding-agent session replayed (54 requests, Qwen Code), adjusted time¹ | 0.59× of llama.cpp's fastest setting (a 0.5B draft model) |

¹ The recorded requests are sent again, and since each engine answers with a different length, the time is adjusted to the same
generated length: prompt processing + 16,088 tokens × the time per generated token. It is not the end-to-end time of the task with
the agent's tool runs.

Exact mode keeps the contract's two-digit activations and costs 1.19–1.40× llama.cpp's time on prompts up to 8k tokens (1.74× at 32k).
With speculative decoding (on by default), editing code generates 329–356 tokens/s — 3.5× the speed without it and 1.2–1.5× llama.cpp's
fastest speculative setting — with bit-identical output. Every measurement, with the method and the raw numbers, is in the [user guide](docs/user-guide.md#what-is-different).

From 1.0.0, fast mode for 16-bit (BF16) files multiplies on BF16 tensor cores on NVIDIA GPUs of compute capability 8.0 or higher. On an
H100 NVL MIG slice, Qwen3-8B BF16 runs 1.3–2.6× as fast as vLLM's batch-invariant mode up to 32 concurrent requests, and is still slower
than vLLM's default mode (0.56–0.90× — [문서/vLLM비교.md](문서/vLLM비교.md), Korean).

## Supported models and hardware

GeulPU takes a single GGUF file (merge split files with llama.cpp's `llama-gguf-split --merge`). By architecture (GGUF's
`general.architecture`):

| Architecture | Models | Weight formats | GPUs · computation modes |
|---|---|---|---|
| `qwen2` | Qwen2.5-Instruct · Qwen2.5-Coder · DeepSeek-R1-Distill-Qwen (0.5B and larger) · A.X 4.0 Light (from 0.24.0) | Q8_0 · Q4_0 · Q4_K_M · Q5_K_M · Q6_K · IQ4_XS (CUDA) · F16 · BF16 · F32 | CUDA · Vulkan, Exact · Fast |
| `qwen3` | Qwen3 0.6B · 1.7B · 4B · 8B (14B checked on a synthetic model; 32B loads the same way as 0.6B · 4B) | same | same |
| `llama` | Llama 3.1 · 3.2 Instruct (3B · 8B) · Mistral 7B Instruct v0.3 · DeepSeek-R1-Distill-Llama · HyperCLOVAX-SEED · MiniCPM5 · Mi:dm 2.0 · Kanana 1.5 (the last two from 0.24.0) | same | same |
| `qwen35` | Qwen3.5 0.8B · 4B · 9B, Qwen3.8-27B (from 0.13.0 — the ggml-org and lmstudio Q4_K_M files) | Q8_0 · Q4_K_M · Q5_K_M · Q6_K, from 0.16.0 also IQ4_XS · F16 · BF16 · F32 (files may mix them from matrix to matrix) | CUDA, Exact · Fast (Fast from 0.13.0) |
| `qwen35moe` | Qwen3.6-35B-A3B (MoE — experts that do not fit in graphics memory stay in RAM) | Q4_K_M (experts Q4_K · Q5_K · Q6_K or Q8_0), from 0.16.0 also IQ4_XS and 16-bit matrices | CUDA, Exact |
| `gemma4` | Gemma 4 12B (from 0.13.0) · E2B · E4B · 26B-A4B (MoE) · 31B (from 0.24.0) | files whose matrices are all k-quants (Q4_K_M, …) or all Q8_0 (E2B · E4B · 26B-A4B: k-quant files only) | CUDA, Exact |
| `gemma3` | Gemma 3 270M · 1B · 4B · 12B · 27B (from 0.24.0 — text only) | k-quants (Q4_K_M, …) or Q8_0 (270M · 1B: Q8_0 files only) | CUDA, Exact |
| `deepseek2` | GLM-4.7-Flash · Kanana-2-30B-A3B (from 0.24.0 — MLA attention + MoE, experts that do not fit in graphics memory stay in RAM) | k-quants (Q4_K_M, …; per-head matrices also Q8_0 · Q5_0) | CUDA, Exact |
| `qwen4exp` | Qwen4-35B-A3B (from 1.0.0 — MoE, sparse attention for contexts beyond 2,048 tokens, experts that do not fit in graphics memory stay in RAM) | k-quants (Q4_K_M, …) | CUDA, Exact |
| `inkling2_loop` | Inkling-2-Mini (from 1.0.0 — layer looping + MoE; not in the app's model list yet) | Q8_0 · Q4_K_M (attention, embedding and output matrices Q8_0) | CUDA, Exact |

Files GeulPU has run itself (**Verified by GeulPU** in the app — download them there and they are ready), by graphics memory:

| Graphics memory | Files |
|---|---|
| 4 GB | Qwen3-0.6B Q8_0 · Qwen3.5-0.8B Q8_0 · Gemma-3-270M-it Q8_0 · Gemma-3-1B-it Q8_0 (from 0.24.0) · HyperCLOVAX-SEED-Text-Instruct-1.5B Q4_K_M · MiniCPM5-2B Q4_K_M |
| 6 GB | Qwen3-1.7B Q8_0 · Qwen2.5-1.5B-Instruct Q8_0 · Qwen3-4B Q4_K_M · Qwen3.5-4B Q4_K_M · Gemma-3-4B-it Q4_K_M · Gemma-4-E2B-it Q4_K_M (from 0.24.0) · Llama-3.2-3B-Instruct Q8_0 · Qwen2.5-3B-Instruct Q8_0 |
| 8 GB | Qwen3-8B Q4_K_M · Qwen3.5-9B Q4_K_M · Qwen2.5-7B-Instruct Q4_K_M · DeepSeek-R1-Distill-Qwen-7B Q4_K_M · DeepSeek-R1-Distill-Llama-8B Q4_K_M · Llama-3.1-8B-Instruct Q4_K_M · Mistral-7B-Instruct-v0.3 Q4_K_M · A.X-4.0-Light Q4_K_M · kanana-1.5-8b-instruct Q4_K_M · Gemma-4-E4B-it Q4_K_M (from 0.24.0) · Qwen3-4B Q8_0 |
| 12 GB | Qwen3-8B Q8_0 · Qwen2.5-7B-Instruct Q8_0 · Qwen2.5-Coder-7B-Instruct Q8_0 · DeepSeek-R1-Distill-Qwen-7B Q8_0 · Llama-3.1-8B-Instruct Q8_0 · Mistral-7B-Instruct-v0.3 Q8_0 · Gemma-4-12B-it Q4_K_M (from 0.13.0) · Midm-2.0-Base-Instruct Q4_K_M · Gemma-3-12B-it Q4_K_M (from 0.24.0) · Qwen3.6-35B-A3B Q4_K_M (plus about 10.5 GB of RAM) · GLM-4.7-Flash Q4_K_M (from 0.24.0, plus about 10 GB of RAM) · Kanana-2-30B-A3B Q4_K_M (from 0.24.0, plus about 11 GB of RAM) · Gemma-4-26B-A4B-it Q4_K_M (from 0.24.0, plus about 10 GB of RAM) |
| 16 GB or more | Qwen2.5-14B-Instruct Q4_K_M · Qwen2.5-Coder-14B-Instruct Q4_K_M · DeepSeek-R1-Distill-Qwen-14B Q4_K_M |
| 24 GB or more | Gemma-3-27B-it Q4_K_M · Gemma-4-31B-it Q4_K_M (from 0.24.0 — checked on a remote H100 server; they do not fit on the 12 GB development PC) · Qwen4-35B-A3B Q4_K_M (from 1.0.0 — the 14 GB n-gram embedding table stays in graphics memory, experts that do not fit go to RAM; checked on a remote H100 server) |

Head sizes 64 · 96 · 128 are accepted, including models that apply RoPE to only part of each head. Fine-tunes of these models run too —
the server runs each model file's own chat template with a jinja interpreter that matches transformers byte for byte. Qwen2.5 (7B and
larger) and Qwen3 take up to 131,072 tokens of context with YaRN. Files whose metadata already asks for RoPE scaling
(`rope.scaling.type` — community "128K" GGUFs and the like) are refused in every architecture; for Qwen2.5 · Qwen3, the same model's
file without it reaches 131,072 tokens through this YaRN. GPUs: NVIDIA RTX 30-series and newer on CUDA, and from 0.24.1 cards with compute capability 7.x
(Tesla V100 · T4, RTX 20, GTX 16) on CUDA with replacement instructions; other GPUs with Vulkan 1.3
(verified on an AMD Radeon RX 9060 XT — on GPUs with 32 KB of shared memory, such as AMD's Windows driver, F16 · BF16 · F32 files
don't run yet). Fast mode for BF16 files multiplies on BF16 tensor cores on NVIDIA GPUs of compute capability 8.0 or higher (from
1.0.0); its output is the same within a GPU family (Ampere · Ada, and Hopper · Blackwell). Qwen3.5, Qwen3.6 MoE, Gemma 4, Gemma 3, the
deepseek2 models, Qwen4 and Inkling 2 run on CUDA only for now. Releases are built for Windows x64 and Linux
x86-64 (Linux: CUDA — tested under WSL2 and on native Linux — and Vulkan, checked on a Tesla V100 with 0.24.0). Not yet: other architectures (Phi, GLM-4.5 · 4.6 · 4.7 · 5.x — only GLM-4.7-Flash runs, …), other
mixture-of-experts models (Mixtral, Qwen3-30B-A3B, DeepSeek-V3, …), image input, Q2_K · Q3_K · IQ formats other than IQ4_XS (which runs on CUDA),
macOS ([details — sizes, licenses, GPUs](docs/user-guide.md#supported-models); every environment, architecture, format and model file in
one set of tables: [docs/support.md](docs/support.md)). The app's **Find models** browses the GGUF models on Hugging
Face, shows only those GeulPU runs (the others on request, with the reason) and marks for each file whether it fits your graphics memory.

## How it works

```mermaid
flowchart LR
    B["Browser · your programs<br/>127.0.0.1:44544"] -- "UI · /api · /v1" --> M["GeulPU.exe<br/>manager"]
    M -- "first use of a model" --> G["kernel generator<br/>PTX · SPIR-V backends"]
    G -- "kernels for this GPU" --> K[("module folder")]
    M -- "starts · forwards /v1" --> S["inference server<br/>CUDA · Vulkan"]
    K --> S
    S -- "nvcuda.dll · vulkan-1.dll" --> GPU[("GPU")]
```

The first time a model is used, the kernel generator writes GPU kernels in 글(geul) for that model's shape and format, and the 글(geul)
compiler's backends turn them into PTX (NVIDIA) or SPIR-V (Vulkan). The inference server runs them through the graphics driver
directly. Activations are block integers, sums are exact on integer tensor cores and every rounding point is written down in the
[contract](계약/contract.md) — which is why the GPU can match a CPU reference bit for bit.

## Documentation

| | English | 한국어 |
|---|---|---|
| User guide — install, models, chat, settings, API, troubleshooting | [docs/user-guide.md](docs/user-guide.md) | [사용안내.md](사용안내.md) |
| What GeulPU runs — environments, architectures, formats, model files | [docs/support.md](docs/support.md) | [지원범위.md](지원범위.md) |
| Debugger guide | [docs/debugger-guide.md](docs/debugger-guide.md) | [디버거안내.md](디버거안내.md) |
| Research guide | [docs/research-guide.md](docs/research-guide.md) | [연구자안내.md](연구자안내.md) |
| Model evaluation guide — make, check and improve GGUF files | [docs/model-evaluation-guide.md](docs/model-evaluation-guide.md) | [모델평가안내.md](모델평가안내.md) |
| llama.cpp replay check — record formats, what is verified | [docs/llama-replay.md](docs/llama-replay.md) | [라마재현.md](문서/라마재현.md) |
| Precision contract | [계약/contract.md](계약/contract.md) | [계약/계약.md](계약/계약.md) |
| Development — build from source, layout, checks | [docs/development.md](docs/development.md) | [문서/개발.md](문서/개발.md) |
| Changelog · versioning | [CHANGELOG.md](CHANGELOG.md) · [docs/versioning.md](docs/versioning.md) | [바뀐것.md](문서/바뀐것.md) · [버전규칙.md](문서/버전규칙.md) |
| Glossary — Korean names in the code | [docs/glossary.md](docs/glossary.md) | [용어.md](문서/용어.md) |

## Repository layout

The folder names are Korean because the code is written in 글(geul):

| Folder | Contents |
|---|---|
| [`엔진/`](엔진/) engine | GGUF reader, tokenizers, kernel selection, sampling and log-probabilities, the inference server, GPU backends (CUDA · Vulkan) |
| [`커널/`](커널/) kernels | The kernel generator — writes a kernel module per model architecture, shape, weight format and device |
| [`앱/`](앱/) app | `GeulPU.exe` (the manager), the web UI, the model catalog and release packaging |
| [`계약/`](계약/) contract | The precision contract and its CPU reference implementation (`정수계약.py`) |
| [`도구/`](도구/) tools | `debugger.py` and `repro_check.py` |
| [`시험/`](시험/) tests | The quick check run by CI, bit-comparison tests against the CPU reference, server regression tests |
| [`재기/`](재기/) benchmarks | Speed and quality measurement scripts |
| [`교차검증/`](교차검증/) cross-check | The reproducibility reference (outputs and build hashes) |
| [`문서/`](문서/) · [`docs/`](docs/) | Documents in Korean · in English |

## Where GeulPU is going

GeulPU aims to be the place where local models are tested and debugged: you fine-tune or quantize a model, convert it to GGUF, and run
it in an engine where every result can be reproduced, inspected and compared — on your own PC, and on anyone else's. Determinism is the
foundation. When the same input always gives the same bits, every difference has a cause you can find.

The work ahead follows from that:

- **Longer contexts for agents.** A coding agent's instructions alone are 10–15k tokens, and its prompts keep growing as it works. The
  aim is 100k tokens and more on a consumer GPU, with results that stay bit-exact.
- **From training to testing.** Connecting the debugger to PyTorch and Hugging Face checkpoints, so that a GGUF file can be compared
  token by token with the model it was converted from.
- **Wider coverage.** More model families, weight formats and GPUs — each one checked bit for bit against the CPU reference before it is
  supported.

What each release added is in the [changelog](CHANGELOG.md).

GeulPU grew out of a research program — 40 stages, each with its criteria fixed before measuring and every kernel variant compared bit
for bit before it was timed. That record, a research log and a paper draft are in the
[GeulPU research repository](https://github.com/wwoosshh/GeulPU). Its motto still holds: *it loses only what is written down — and it
shows what losing less costs.*

## Contributing

Bug reports, reproducibility reports, hardware results and pull requests are welcome, in English or Korean — see
[CONTRIBUTING.md](CONTRIBUTING.md). Versions follow the [versioning rules](docs/versioning.md): MAJOR for incompatible changes, MINOR
for features, PATCH for fixes. Security problems: [SECURITY.md](SECURITY.md). What the app sends over the network and keeps on
disk: [PRIVACY.md](PRIVACY.md).

## Citation

If you use GeulPU in research, please cite it — GitHub's **Cite this repository** button reads [CITATION.cff](CITATION.cff).
Every release is archived on Zenodo: [10.5281/zenodo.23548056](https://doi.org/10.5281/zenodo.23548056) stands for all versions,
and the Zenodo page lists the DOI of each version.

## License

GeulPU is released under the [MIT License](LICENSE). Models have their own licenses (Apache 2.0, MIT, Meta's Llama community
licenses, …), shown in the app's model details.
