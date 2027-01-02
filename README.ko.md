<div align="center">

<img src="docs/img/logo.png" width="88" alt="GeulPU">

# GeulPU

**내 GPU에서 언어 모델을 실행하고, 같은 결과를 비트 단위로 재현합니다.**

GGUF 모델로 대화하거나 OpenAI 호환 API를 사용하세요.<br>디버거에서 실행을 기록하고, 원하는 토큰에서 분기해 모델과 양자화를 비교할 수 있습니다.

[![Release](https://img.shields.io/github/v/release/wwoosshh/GeulPUv2?label=release&color=10b981)](https://github.com/wwoosshh/GeulPUv2/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/wwoosshh/GeulPUv2/ci.yml?branch=main&label=CI)](https://github.com/wwoosshh/GeulPUv2/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-39474e)](LICENSE)

[최신 버전 받기](https://github.com/wwoosshh/GeulPUv2/releases/latest)　·　[변경 이력](문서/바뀐것.md)　·　[English](README.md)

<!-- geulpu-doc v1.0.10 2027-01-02 v0.7.0 2026-10-20 b6ea1a2231d3921e -->
<p align="center"><sub>문서 기준 <b>v1.0.10</b> · 2027-01-02 · <a href="docs/versions.md">버전 현황</a></sub></p>

</div>

## 문서 안내

<p align="center">
  <a href="사용안내.md"><img src="docs/img/readme/start-ko.svg" width="264" alt="처음 시작하기 · 설치부터 첫 대화까지"></a>
  <a href="지원범위.md"><img src="docs/img/readme/models-ko.svg" width="264" alt="모델 지원 범위 · GPU · 양자화 · 메모리"></a>
  <a href="디버거안내.md"><img src="docs/img/readme/debug-ko.svg" width="264" alt="디버거 · 기록 · 재생 · 분기"></a>
  <a href="모델평가안내.md"><img src="docs/img/readme/evaluate-ko.svg" width="264" alt="모델 평가 · GGUF 변환 · 검증 · 비교"></a>
  <a href="연구자안내.md"><img src="docs/img/readme/research-ko.svg" width="264" alt="연구와 실험 · 실험 설계 · 관측 · 재현"></a>
  <a href="문서/개발.md"><img src="docs/img/readme/build-ko.svg" width="264" alt="개발과 기여 · 빌드 · 테스트 · 구조 추가"></a>
</p>

<p align="center">
  <a href="문서/파이썬API.md">Python API</a>　·　<a href="문서/명령줄.md">CLI</a>　·　<a href="문서/라마재현.md">llama.cpp 재현</a>　·　<a href="문서/용어.md">용어</a>　·　<a href="docs/versions.md">전체 문서와 버전</a>
</p>

<details>
<summary>프로젝트 정보와 참여 방법</summary>

[기여 안내](CONTRIBUTING.md) · [보안](SECURITY.md) · [개인정보](PRIVACY.md) · [MIT 라이선스](LICENSE) · [인용](CITATION.cff) · [PyPI](https://pypi.org/project/geulpu/) · [버전 규칙](문서/버전규칙.md)

<a id="프로젝트의-방향"></a>
이 프로젝트는 로컬 모델의 한 가지 조건을 바꿨을 때 어느 토큰에서 결과가 갈리는지 추적할 수 있는 개발 환경을 만듭니다. [연구 기록](https://github.com/wwoosshh/GeulPU)과 [실험 목록](experiments/README.ko.md)을 참고하세요.

</details>

## 실행 방식이 바뀌어도 결과가 같은 이유

혼자 보낸 질문을 이번에는 다른 일곱 명과 동시에 보냈다고 해 보세요. 두 후보의 점수가 아주 가깝다면 작은 반올림 차이로도 다음 단어가 바뀌고, 그 뒤의 문장까지 달라질 수 있습니다.

GeulPU의 **불변성**은 함께 처리하는 요청이 달라져도 계산 결과를 그대로 유지하는 성질입니다. 정밀 모드에서는 정수로 곱의 합을 정확히 구하고, 소수점 연산의 순서와 반올림 규칙을 고정합니다. 그래서 같은 모델 파일과 입력 토큰, 설정으로 실행하면 지원 GPU나 배치 크기가 달라져도 다음 토큰의 점수인 **로짓**이 비트까지 같습니다.

![같은 요청을 단독으로 실행하거나 다른 7개와 함께 실행한 두 경로에서 같은 토큰과 로그 확률을 얻은 시험](docs/img/readme/invariance-ko.svg)

[공개 재현 시험](문서/같은비트.md)에서 Qwen2.5-7B-Instruct Q4_K_M으로 160토큰을 생성했습니다. 단독 5회와 8개 동시 요청 5회 모두 기준 실행과 토큰 및 로그 확률이 일치했습니다. 이 결과는 GeulPU 0.15.0과 RTX 4070 Ti에서 측정했습니다.

**직접 확인하기**　모델을 불러온 뒤 저장소 루트에서 아래 명령을 실행하세요.

```sh
python 도구/same_bits.py --url http://127.0.0.1:44544/v1 --label GeulPU --strict
```

무작위 샘플링은 시드도 같아야 합니다. 모델 파일이나 양자화를 바꾸면 점수가 달라질 수 있습니다. BF16 텐서 코어를 쓰는 빠른 모드에서는 GPU 계열에 따라 결과가 달라집니다. 장치 간 비교에는 **정밀 모드**를 선택하세요.

[정밀도 계약](계약/계약.md)　·　[프롬프트 캐시 시험](문서/프롬프트캐시재현성.md)　·　[다른 PC에서 재현하기](repro-kit/README.ko.md)

## 내 환경에서 실행할 수 있는 모델

**Windows 10·11 x64**와 **Linux x86-64**(glibc 2.34 이상)에서 GPU로 실행합니다. NVIDIA는 CUDA를, AMD·Intel 등은 Vulkan 1.3을 사용합니다. V100 등 계산 능력 7.x에서는 CUDA 대체 명령을 쓸 수 있습니다. macOS와 CPU 단독 추론은 지원하지 않습니다.

아래 표는 **v1.0.10 배포판** 기준입니다. 모델과 GPU가 만나는 칸에서 받을 GGUF 형식을 찾으세요. Vulkan 열의 KB는 GPU의 작업 그룹당 공유 메모리입니다.

| 모델 | CUDA | Vulkan ≥ 48 KB | Vulkan 32 KB ¹ |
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

- DeepSeek-R1-Distill-Qwen과 A.X 4.0 Light는 Qwen2.5 행을, DeepSeek-R1-Distill-Llama·HyperCLOVAX-SEED·MiniCPM5·Mi:dm 2.0·Kanana 1.5는 Llama 행을 참고하세요.
- **↓** 크기와 원본마다 지원 형식이 다릅니다. 아래 표에서 정확한 조합을 확인하세요.
- **K**는 Q4_K_M · Q5_K_M · Q6_K 계열, **FP**는 F16 · BF16 · F32입니다. **—**는 미지원입니다.
- **¹** Vulkan 32 KB에서는 헤드 크기가 128이고 헤드 전체에 RoPE를 적용하는 모델만 됩니다.
- **²** Inkling 2는 Q8_0 또는 어텐션·임베딩·출력이 Q8_0인 Q4_K_M을 받습니다.

### v1.0.10 · Spark-X 4B

CUDA 정밀 모드에서 36층 생성과 반복 대화를 확인했습니다.

| XHToken GGUF | CUDA · V100 16 GB | Vulkan |
|:--|:--|:--|
| Spark-X2.5 4B | Q4_K_M | — |
| Spark-X2.6 4B | Q4_K_M | — |

[파일별 검증과 제약](지원범위.md)

### v1.0.9 · LiquidAI LFM2.5-8B-A1B

CUDA 정밀 모드에서 두 원본의 24층 생성과 반복 대화를 확인했습니다.

| LFM2.5-8B-A1B | CUDA · V100 16 GB | Vulkan |
|:--|:--|:--|
| Q4_K_M | ✓ | — |
| Q8_0 | ✓ | — |

[파일별 검증과 제약](지원범위.md)

### v1.0.8 · GPT-OSS 20B

| GPT-OSS 20B | CUDA · V100 16 GB | Vulkan |
|:--|:--|:--|
| ggml-org MXFP4 | ✓ | — |
| Unsloth Q8_0 | ✓ | — |
| Unsloth Q4_K_M | ✓ | — |

세 파일 모두 CUDA 정밀 모드에서 24층 생성과 대화, 스트리밍을 확인했습니다.

[파일별 검증과 제약](지원범위.md)을 확인하세요.

### v1.0.7 · LiquidAI LFM3 1.7B

V100 16GB의 CUDA 정밀 모드에서 Q4_K_M과 Q8_0 원본으로 대화했습니다.
Q4_K_M은 생각을 끄면 일부 산술 질문에 오답을 냈습니다. [파일별 검증과 제약](지원범위.md)을 확인하세요.

### v1.0.6 추가 지원 · CUDA 정밀 모드

IBM Granite 3.3 Instruct 원본 4개를 V100 16GB에서 검증했습니다.

| IBM Granite 3.3 | Q4_K_M | Q8_0 |
|:--|--:|--:|
| Instruct 2B | 1.44 GiB | 2.51 GiB |
| Instruct 8B | 4.60 GiB | 8.09 GiB |

표는 GGUF 파일 크기입니다. 각 파일의 40층을 모두 실행해 CPU 참조와 로짓이 비트 단위로 일치했고, 세 질문에 두 번씩 같은 답을 얻었습니다.

### v1.0.5 추가 지원 · CUDA 정밀 모드

| Model · 모델 | GGUF | Verification · 검증 |
|:--|:--|:--|
| LFM2 350M | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2 700M | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2 1.2B | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2.5 350M | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2.5 1.2B Instruct · LiquidAI | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2.5 1.2B Instruct · bartowski | Q4_K_M · Q8_0 | V100 · 16 layers · 실파일 16층 · CPU ✓ |
| LFM2.5 2.6B | Q4_K_M · Q8_0 | V100 · 30 layers · 실파일 30층 · CPU ✓ |

[검증 기록](문서/모델지원작업.md) · 14개 파일에서 생성과 반복 대화를 확인했습니다. 일부 파일에서는 덧셈 오답도 반복됐습니다. [형식별 답](지원범위.md)

### v1.0.4 추가 지원 · CUDA 정밀 모드

| Model · 모델 | GGUF | Verification · 검증 |
|:--|:--|:--|
| Gemma 2 2B | Q4_K_M · Q8_0 | V100 · 26 layers · 실파일 26층 · CPU ✓ · Chat ✓ |
| Gemma 2 9B | Q4_K_M · Q8_0 | V100 · 42 layers · 실파일 42층 · CPU ✓ · Chat ✓ |
| Gemma 2 27B | Q4_K_M · Q8_0 | Header only · 머리만 |

[검증 기록](문서/모델지원작업.md) · 2B와 9B 네 파일에서 생성과 반복 대화를 확인했습니다. 27B는 실행을 검증하지 않았습니다.

### v1.0.3 추가 지원 · CUDA 정밀 모드

문맥 1,024토큰에서 각 파일의 64층 생성과 반복 대화를 확인했습니다. MTP 파일의 마지막 예측층은 건너뜁니다.

| Model · 모델 | GGUF | Embedding → output · 입력 → 출력 | CUDA |
|:--|:--|:--|:--|
| [Saluki 27B · Base](https://huggingface.co/LoyalAI/Underdog-Saluki-27B-1.0/tree/d258ed882da9a5105cc9dfce55af15b6cb63ae62) | IQ2-mix | IQ1_M → IQ3_S | V100 16GB |
| [Saluki 27B · MTP](https://huggingface.co/Kujirachan/Underdog-Saluki-27B-1.0-MTP-GGUF/tree/5d92db9b7aa466a7c8f55e26dac2e366c36e8e5b) | IQ2-mix | IQ1_M → IQ3_S | V100 16GB |
| [Saluki 27B · MTP Abliterated](https://huggingface.co/Kujirachan/Underdog-Saluki-27B-1.0-MTP-Abliterated-GGUF/tree/c1d826d73831efcb819d9d64c625f0fab56ae8fc) | IQ2-mix | IQ1_M → IQ3_S | V100 16GB |

### v1.0.2 추가 지원 · CUDA 정밀 모드

세 파일의 본체에는 IQ3_S · IQ3_XXS · IQ4_XS · Q6_K · Q8_0이 섞여 있습니다. 각 파일의 32개 층과 반복 대화를 V100에서 검증했습니다.

| Model · 모델 | Embedding · 입력 | Output · 출력 | CUDA |
|:--|:--|:--|:--|
| [Ingot-I Affine 9B](https://huggingface.co/dendriteholdings/Ingot-I-Affine-9B/tree/c025f0e55faaaa2ffbae1ecb5f446c8adc75b1a8) | IQ3_XXS | IQ3_XXS | V100 |
| [Ingot-II Affine 9B](https://huggingface.co/dendriteholdings/Ingot-II-Affine-9B/tree/ca21ba1a1bef4dd4a9fa189b1f95bc1911dc8814) | Q2_K | IQ4_XS | V100 |
| [Ingot-III Affine 9B](https://huggingface.co/dendriteholdings/Ingot-III-Affine-9B/tree/14d5bd5f01a53cd22ee80c9c3b775549e939ad90) | IQ3_XXS | IQ3_XXS | V100 |

### v1.0.1 추가 지원 · CUDA 정밀 모드

아래 조합은 원본별로 검증했습니다. **4L**은 4층 합성 파일로 시험했고 나머지는 전체 실파일로 확인했습니다. 같은 이름의 GGUF도 행렬 형식이 다를 수 있으므로 받기 전에 앱에서 파일 머리를 확인하세요.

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

- **³** BF16 원본 두 조각을 하나의 GGUF로 합친 뒤 불러옵니다.
- **⁴** Qwen2.5 0.5B의 두 파일은 IQ4_NL과 다른 형식을 섞어 씁니다. Q2_K 파일의 down은 Q3_K이며 실제 Q2_K 행렬은 없습니다.
- **⁵** 이 세 모델의 Q2_K 파일은 실제 Q2_K 층을 사용합니다. Qwen3 0.6B는 Q2_K 입력과 별도 Q6_K 출력을 쓰는 파일도 검증했습니다.
- **⁶** IQ3_XS 중 Qwen2.5 0.5B는 IQ4_NL · Q5_0 · IQ3_S를 섞고 다른 두 파일은 IQ3_XXS 행렬을 씁니다.
- **⁷** Qwen3 0.6B의 UD-IQ2_XXS는 세 질문 모두에서 답변이 반복돼 대화 권장 목록에서 제외했습니다. Llama 3.2 1B Instruct의 같은 형식은 대화 검사를 통과했습니다.
- **⁸** Phi-3 Mini 4K에서 IQ3_XS · IQ3_XXS · IQ2_M은 세 질문 중 한 개, Q2_K · IQ2_S · IQ2_XS는 두 개, IQ2_XXS는 세 개 모두 128토큰 상한에 걸렸습니다. Phi-3.5 Mini IQ4_XS는 인사에 답할 때 같은 상한에 걸렸습니다. 이 파일들은 직접 선택해 실행할 수 있지만 앱에서 자동 추천하지 않습니다.

**대화 검증 보류**　Qwen3 0.6B와 Llama 3.2 1B Instruct의 Unsloth UD-IQ1_S · UD-IQ1_M은 전 층을 실행했지만 세 질문 모두 128토큰 안에 답을 마치지 못했습니다. 앱은 시험한 네 원본을 자동 추천에서 제외합니다.

[파일별 지원 조건과 VRAM](지원범위.md)　·　[모델별 검증 기록](문서/모델지원작업.md)
