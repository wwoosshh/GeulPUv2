<div align="center">

<img src="docs/img/logo.png" width="88" alt="GeulPU">

# GeulPU

**내 GPU에서 언어 모델을 실행하고, 같은 결과를 비트 단위로 재현합니다.**

GGUF 모델로 대화하거나 OpenAI 호환 API를 사용하세요.<br>디버거에서 실행을 기록하고, 원하는 토큰에서 분기해 모델과 양자화를 비교할 수 있습니다.

[![Release](https://img.shields.io/github/v/release/wwoosshh/GeulPUv2?label=release&color=10b981)](https://github.com/wwoosshh/GeulPUv2/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/wwoosshh/GeulPUv2/ci.yml?branch=main&label=CI)](https://github.com/wwoosshh/GeulPUv2/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-39474e)](LICENSE)

[최신 버전 받기](https://github.com/wwoosshh/GeulPUv2/releases/latest)　·　[변경 이력](문서/바뀐것.md)　·　[English](README.md)

<!-- geulpu-doc v1.0.0+dev 2027-01-01 v0.7.0 2026-10-20 261e30c02b5d8578 -->
<p align="center"><sub>문서 기준 <b>v1.0.0+dev</b> · 2027-01-01 · <a href="docs/versions.md">버전 현황</a></sub></p>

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

아래 표는 **v1.0.0 배포판** 기준입니다. 모델과 GPU가 만나는 칸에서 받을 GGUF 형식을 찾으세요. Vulkan 열의 KB는 GPU의 작업 그룹당 공유 메모리입니다.

| 모델 | CUDA | Vulkan ≥ 48 KB | Vulkan 32 KB ¹ |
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

- DeepSeek-R1-Distill-Qwen과 A.X 4.0 Light는 Qwen2.5 행을, DeepSeek-R1-Distill-Llama·HyperCLOVAX-SEED·MiniCPM5·Mi:dm 2.0·Kanana 1.5는 Llama 행을 참고하세요.
- **K**는 Q4_K_M · Q5_K_M · Q6_K 계열, **FP**는 F16 · BF16 · F32입니다. **—**는 미지원입니다.
- **¹** Vulkan 32 KB에서는 헤드 크기가 128이고 헤드 전체에 RoPE를 적용하는 모델만 됩니다.
- **²** Inkling 2는 Q8_0 또는 어텐션·임베딩·출력이 Q8_0인 Q4_K_M을 받습니다.
- **개발판 추가**　Gemma 3 270M·1B의 Q4_K_M · Q5_K_M · Q6_K를 CUDA에서 검증했습니다. 같은 이름의 GGUF도 행렬 형식이 다를 수 있으므로 받기 전에 앱에서 확인하세요.

[파일별 지원 조건과 VRAM](지원범위.md)　·　[모델별 검증 기록](문서/모델지원작업.md)
