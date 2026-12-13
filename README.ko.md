<div align="center">

<img src="docs/img/logo.png" width="112" alt="GeulPU 로고">

# GeulPU

**내 PC의 GPU로 언어 모델을 돌리고, 언제나 같은 비트를 얻습니다.**

디버거가 든 로컬 LLM 엔진 — 실행을 기록하고 비트까지 재생하고,<br>
어느 토큰에서든 분기하고, 모델 · 양자화를 요청마다 비교합니다.

[![Release](https://img.shields.io/github/v/release/wwoosshh/GeulPUv2?label=release&color=10b981)](https://github.com/wwoosshh/GeulPUv2/releases/latest)
[![PyPI](https://img.shields.io/pypi/v/geulpu?label=pypi&color=10b981)](https://pypi.org/project/geulpu/)
[![Quick check](https://img.shields.io/github/actions/workflow/status/wwoosshh/GeulPUv2/ci.yml?branch=main&label=quick%20check)](https://github.com/wwoosshh/GeulPUv2/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23548056.svg)](https://doi.org/10.5281/zenodo.23548056)
![Windows x64 | Linux x86-64](https://img.shields.io/badge/platform-Windows%20x64%20%7C%20Linux%20x86--64-555)
![CUDA | Vulkan](https://img.shields.io/badge/GPU-CUDA%20%7C%20Vulkan-555)

[설치](#설치) · [기능](#기능) · [디버거](#디버거) · [벤치마크](#벤치마크) · [문서](#문서) · [기여](CONTRIBUTING.md) ·
[English](README.md)

</div>

<p align="center">
  <img src="docs/img/readme/debugger-ko.png" alt="GeulPU 디버거 — 기록한 요청 50개의 실행을 재생: 요청과 분기가 모두 비트까지 같음" width="100%">
</p>

GeulPU는 Qwen3.6-35B-A3B(MoE) · Qwen3.5 · Qwen3 · Qwen2.5 · DeepSeek-R1-Distill · Llama 3 · Mistral · Gemma 4, 0.24.0 부터 Gemma 3 · GLM-4.7-Flash · Kanana-2, 1.0.0 부터 Qwen4-35B-A3B · Inkling-2-Mini 같은 GGUF 모델을 내 PC의 NVIDIA · AMD 그래픽카드에서 돌립니다([돌릴 수 있는 모델](#지원하는-모델과-하드웨어)).
채팅 화면은 브라우저에 열리고, 다른 프로그램은 OpenAI 호환 API로 씁니다. 계산은 **정밀도 계약**(precision contract)이라는 문서로
정해져 있어 모든 결과가 CPU 참조 구현과 비트까지 같습니다 — 같은 요청이면 배치 · 슬롯 · 프롬프트 캐시 · 추측 디코딩과 상관없이,
정밀 모드에서는 GPU가 달라도 같은 토큰과 로짓이 나옵니다.

그래서 로컬 모델을 **디버깅**할 수 있습니다. 에이전트 세션이나 테스트 세트를 기록하고, 그대로 재생하고, 하나만 바꿔서 — 토큰 하나,
도구 결과 하나, 양자화 — 그 하나의 효과만 봅니다.

## 기능

- **언제나 같은 비트.** 배치 · 슬롯 · 프롬프트 캐시 · 추측 디코딩이 출력을 바꾸지 않습니다. 정밀 모드에서는 NVIDIA(CUDA)와 AMD 등
  다른 GPU(Vulkan)도 같습니다 — DeepSeek-R1-Distill-Qwen-7B의 디코딩 82,673 스텝이 NVIDIA 세 세대와 Radeon RX 9060 XT에서 모두
  같았습니다.
- **로컬 모델을 위한 디버거.** 실행을 기록하고, 비트까지 재생하고, 마진이 작은 스텝을 찾고, 어느 토큰이나 고친 요청에서 분기하고,
  두 실행을 요청마다 비교합니다 — 앱 화면에서도, 스크립트에서도.
- **llama.cpp 실행의 검증.** 고치지 않은 llama-server 의 실행을 기록하거나 대화 기록만 두면, GeulPU 가 llama.cpp 의 CUDA 셈을 명령 단위로
  따르는 커널로 다시 셈해 토큰과 로그 확률을 비트까지 견줍니다 — CUDA 로도 Vulkan 으로도(지금은 RTX 4070 Ti 에서 돈 실행; 0.22.0 부터 —
  [docs/llama-replay.md](docs/llama-replay.md) · [사용 안내 11절](사용안내.md#11-llamacpp-재현-검증--llama-server-의-실행을-geulpu-가-비트까지-다시-계산하기)).
- **GGUF 파일을 위한 모델 평가.** Hugging Face 폴더에서 GGUF 를 만들고, 변환을 원래 파일 · 원래 모델(transformers)과 견주고, 버전을 기준
  모델과 비교하고 답을 채점하고(내장 GSM8K · MMLU-Pro), 미세조정 전 모델 대비 배운 것 · 잊은 것을 세고, 어느 행렬 무리를 높은 정밀도로
  둘지 잽니다 — 모든 결과는 다시 재도 비트까지 같습니다(0.17.0 부터 — [모델 평가 안내서](모델평가안내.md)가 한 바퀴를 따라갑니다).
- **연구를 실험으로.** 질문 · 판정 기준 · 계획 · 실행 기록 · 결과가 실험 폴더 하나에 남습니다. 실행마다 토큰의 확률 · 순위 · 상위 후보 ·
  엔트로피 · 마진과 층마다의 logit lens(원본 모델에서 맞춘 J 파일이 있으면 Jacobian lens)를 보고, 어느 스텝에서나 분기하고, 두 실행을
  비교하고, 재현 파일 하나로 다른 PC 에서 비트까지 확인받습니다. 화면의 기능은 모두 `GeulPU <명령>` 으로도 되어, 사람과 AI 에이전트가 같은
  실험을 같은 기능으로 다룹니다(0.23.0 부터 — [사용 안내 3 ~ 6절](사용안내.md#3-실험--질문--계획--실행--결과를-한-폴더에) ·
  [AI 를 위한 CLI 안내](docs/cli.md)).
- **필요한 곳에서 빠름.** 기본 설정으로 잰 모든 길이에서 프롬프트와 생성이 llama.cpp보다 빠릅니다(Qwen2.5-7B에서 llama.cpp 시간의
  0.76 ~ 0.97배, Llama-3.1-8B의 긴 세션은 0.48배까지). 추측 디코딩은 고쳐 쓰는
  작업에서 3.5 ~ 4배 빠르면서 출력이 비트까지 같고, SSD의 프롬프트 캐시는 앱을 다시 켠 뒤에도 코딩 에이전트의 15k 토큰 프롬프트를
  0.3초에 복원합니다.
- **쓰던 도구와 함께.** 코딩 에이전트를 위한 도구 호출(Qwen Code · OpenCode · Cline · Claude Code · Codex로 시험 — 명령 창의 AI 세션이
  불러 둔 모델로 띄웁니다), 로그확률 · echo
  스코어링 · 토큰화 엔드포인트, lm-evaluation-harness를 지원하는 OpenAI 호환 API와 Anthropic Messages · OpenAI Responses API.
- **작고, 따로 설치할 것이 없음.** 내려받는 크기는 약 1.5 MB이고, CUDA 툴킷 · Python · PyTorch 없이 그래픽 드라이버만으로 돕니다. 엔진 · GPU
  커널 · 서버 · 앱 모두 한국어 프로그래밍 언어 [글(geul)](https://github.com/wwoosshh/geul-lang)로 썼고, 글(geul)의 자체 컴파일러로
  빌드합니다.

## 설치

Windows 10 · 11(64비트)과 NVIDIA RTX 30 시리즈 이상(CUDA — 0.24.1부터는 Tesla V100 같은 계산 능력 7.x 의 NVIDIA 카드도),
또는 Vulkan 1.3을 지원하는 다른 GPU(AMD Radeon 등)가 필요합니다. 0.13.0부터는
Linux x86-64(glibc 2.34 이상)와 NVIDIA 카드에서도 돕니다. 그래픽 메모리는 작은 모델이 6 GB, 7B · 8B 모델이 8 GB(Q4_K_M) · 12 GB(Q8_0)부터입니다.

**파이썬이 있다면** — 명령 한 줄([PyPI](https://pypi.org/project/geulpu/)):

```powershell
pipx install geulpu   # 또는 uv tool install geulpu · pip install geulpu
geulpu                # 브라우저에 http://127.0.0.1:44544 가 열립니다
geulpu --hf Qwen/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf   # 또는 Hugging Face 의 GGUF 하나를 받아 바로 불러오기
```

**파이썬 없이** — [최신 릴리스](https://github.com/wwoosshh/GeulPUv2/releases/latest)에서 `GeulPU-<버전>-windows-x64.zip`을 받아
풀고 `GeulPU.exe`를 실행합니다. 코드 서명을 하지 않은 실행 파일이라 *Windows의 PC 보호* 창이 뜨면 **추가 정보 → 실행**을 누릅니다
(`pipx` · `uv`로 설치하면 이 창이 뜨지 않습니다). 릴리스 파일은 GitHub Actions가 이 저장소의 소스로 빌드하고, SHA-256 값을 함께 올립니다.

**Linux** — `pipx install geulpu`도 똑같이 되고, 파이썬 없이는 `GeulPU-<버전>-linux-x64.tar.gz`를 풀어 `./GeulPU`를 실행합니다. 앱은
브라우저를 띄우지 않고 주소를 알립니다(원격 서버면 먼저 포트를 넘깁니다: `ssh -L 44544:127.0.0.1:44544 <서버>`). 앱 안의 모델 받기는
시스템의 `curl`로 합니다; 0.22.0 부터 꾸러미에 Vulkan 길도 들어 있지만 실제 Linux GPU 에서는 아직 확인하지 못했습니다([Linux에서](사용안내.md#linux에서)).

그다음 **모델 → 모델 찾기**에서 *이 PC에 추천* 표시가 붙은 파일을 받아 채팅을 시작합니다. 첫 메시지 때 이 GPU에 맞는 커널을 만듭니다
(버전마다 한 번, 10초 ~ 몇 분). 화면마다의 자세한 안내는 [사용 안내](사용안내.md)에 있습니다.

## 코드에서 쓰기

모델이 올라가 있으면 `http://127.0.0.1:44544/v1`이 OpenAI 호환 엔드포인트입니다(API 키 · 모델 이름은 아무것이나):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:44544/v1", api_key="geulpu")
r = client.chat.completions.create(
    model="geulpu",
    messages=[{"role": "user", "content": "하늘은 왜 파란가요?"}],
    seed=7, logprobs=True, top_logprobs=5,
    extra_body={"geulpu": {"logit_hash": True}},   # 스텝마다 로짓의 64비트 해시
)
print(r.choices[0].message.content)
```

같은 요청을 다시 보내면 — 이 PC든, 같은 모델 파일 · 계산 방식의 다른 PC든 — 같은 토큰 · 로그확률 · 로짓 해시가 나옵니다. 코딩
에이전트 연결 · 점수 매기기 · 토큰화 · lm-evaluation-harness는 [사용 안내의 API 절](사용안내.md#다른-프로그램에서-쓰기-openai-호환-api)에
있습니다.

## 디버거

디버거는 답 하나가 아니라 **실행**(run) — 에이전트 세션이나 테스트 세트 — 을 다룹니다. 기록을 켜고 에이전트나 스크립트를 평소처럼 API에
붙여 쓴 뒤, 앱의 **디버거** 화면이나 [`도구/debugger.py`](도구/debugger.py)(파이썬 표준 라이브러리만)로 그 실행을 다룹니다:

```bash
# 에이전트 세션을 기록하고 재생 · 살펴보기
python 도구/debugger.py record-start agent-session    # 이제 /v1 요청이 모두 실행 로그에 남습니다
#   ... 에이전트를 http://127.0.0.1:44544/v1 에 붙여 씁니다 ...
python 도구/debugger.py record-stop
python 도구/debugger.py replay agent-session          # 모두 다시 보내 비트까지 비교
python 도구/debugger.py breakpoints agent-session     # 마진이 작은 스텝 · 저확률 샘플 · 도구 호출
python 도구/debugger.py branch agent-session --request 3 --step 17   # 다른 토큰에서 이어 생성

# 테스트 세트를 두 양자화로 돌려 요청마다 비교
python 도구/debugger.py run-set tests.jsonl q4km
python 도구/debugger.py load <Q8_0 파일의 id>
python 도구/debugger.py run-set tests.jsonl q8
python 도구/debugger.py compare q4km q8
```

<p>
  <img src="docs/img/readme/observe-ko.png" alt="요청 하나 들여다보기 — 토큰마다의 확률, 마진이 작은 스텝(reset 49.5 % ↔ revert 49.4 %)과 대안 상위 10" width="49%" align="top">
  <img src="docs/img/readme/compare-ko.png" alt="두 실행의 비교 — 처음 갈라진 스텝과 Q4_K_M · Q8_0의 토큰마다 로그확률 차" width="49%" align="top">
</p>

실행 로그는 JSONL 파일 하나입니다. 내보내서 다른 PC에서 불러와 재생하거나, [`도구/repro_check.py`](도구/repro_check.py)로 GPU 없이
정밀도 계약의 CPU 참조와 대조합니다. [디버거 안내서](디버거안내.md)가 테스트 세트 하나로 모든 단계를 따라갑니다.

## 벤치마크

**결정성** — 같은 GGUF 파일로, 무엇이 출력을 바꾸는가:

| 바꾼 것 | GeulPU | llama.cpp |
|---|---|---|
| 동시 요청 1 ↔ 8 — lm-evaluation-harness, gsm8k(100문항) | 같음 | 생성 100개 중 41개가 바뀜(b11643) |
| 추측 디코딩 켬 ↔ 끔 | 토큰 · 로짓이 같음(요청 17개 × 맞는 · 틀린 · 반쯤 틀린 초안) | 탐욕 답 8개 중 2개가 바뀜(b11721, `ngram-simple`) |
| 디스크의 프롬프트 캐시에서 복원 ↔ 다시 계산 — 에이전트 요청 54개 | 같음(1,728 스텝) | — |
| 다른 GPU — RTX 3080 Ti · 4070 Ti · 5070 · Radeon RX 9060 XT · Tesla V100(정밀 모드) | 같음(82,673 스텝) | — |

llama.cpp는 배치와 상관없이 같은 출력을 목표로 하지 않습니다. 이 비교는 그런 계약이 없을 때 무엇이 바뀌는지를 보입니다.

**속도** — GeulPU의 시간 ÷ llama.cpp의 시간(잴 때의 최신 공식 릴리스 — b11827 —, 같은 GGUF, llama.cpp의 f16 · q8_0 KV 캐시 가운데
빠른 쪽 — 작을수록 빠름). RTX 4070 Ti(12 GB), Qwen2.5-7B-Instruct Q4_K_M, 기본 설정(빠른 모드에 KV 캐시 8비트 · 빠른 어텐션):

| 작업 | GeulPU ÷ llama.cpp |
|---|---|
| 깊이 8k / 32k / 64k 토큰에서 디코딩(생성) | 0.97 / 0.89 / 0.82배 |
| 프롬프트 512 / 2,048 / 8,192 / 32,768 / 65,536 토큰 | 0.83 / 0.87 / 0.90 / 0.95 / 0.92배 |
| 깊이 8k / 32k / 64k 토큰의 세션에 새 입력 1,024 토큰 | 0.90 / 0.92 / 0.76배 |
| 기록한 코딩 에이전트 세션의 재생(요청 54 개, Qwen Code), 맞춘 시간¹ | llama.cpp의 가장 빠른 설정(0.5B 초안 모델)의 0.59배 |

¹ 기록한 요청을 다시 보내 잰 것으로, 엔진마다 답의 길이가 달라 생성 길이를 맞춰 환산했습니다: 프롬프트 처리 + 생성 토큰 16,088 개 ×
토큰당 생성 시간. 에이전트의 도구 실행까지 포함한 실제 과제 완료 시간은 아닙니다.

정밀 모드는 계약의 두 자리 활성값을 그대로 써서 8k 토큰까지의 프롬프트가 llama.cpp의 1.19 ~ 1.40배 시간입니다(32k에서 1.74배).
추측 디코딩(기본 켬)으로 코드 고치기는 초당 329 ~ 356 토큰 — 추측 없을 때의 3.5배, llama.cpp의 가장 빠른 추측 설정의 1.2 ~ 1.5배 —
이고 출력은 비트까지 같습니다. 모든 측정의 방법과 수치는 [사용 안내](사용안내.md#무엇이-다른가)에 있습니다.

16비트(BF16) 파일의 빠른 모드는 1.0.0 부터 계산 능력 8.0 이상 NVIDIA GPU 에서 BF16 텐서 코어로 셉니다. H100 NVL 의 MIG 조각에서 Qwen3-8B BF16 은
동시 요청 32 개까지 vLLM 의 결정 모드(배치 불변)보다 1.3 ~ 2.6 배 빠르고, vLLM 의 기본 모드에는 아직 못 미칩니다(0.56 ~ 0.90 배 —
[vLLM비교.md](문서/vLLM비교.md)).

## 지원하는 모델과 하드웨어

GGUF 파일 하나를 받습니다(여러 조각이면 llama.cpp 의 `llama-gguf-split --merge` 로 합쳐서). 구조(GGUF 의 `general.architecture`)마다:

| 구조 | 모델 | 가중치 형식 | GPU · 계산 방식 |
|---|---|---|---|
| `qwen2` | Qwen2.5-Instruct · Qwen2.5-Coder · DeepSeek-R1-Distill-Qwen(0.5B 이상) · A.X 4.0 Light(0.24.0 부터) | Q8_0 · Q4_0 · Q4_K_M · Q5_K_M · Q6_K · IQ4_XS(CUDA) · F16 · BF16 · F32 | CUDA · Vulkan, 정밀 · 빠름 |
| `qwen3` | Qwen3 0.6B · 1.7B · 4B · 8B(14B는 합성 모델로 모양 확인, 32B는 0.6B · 4B와 같은 길로 불러옴) | 같음 | 같음 |
| `llama` | Llama 3.1 · 3.2 Instruct(3B · 8B) · Mistral 7B Instruct v0.3 · DeepSeek-R1-Distill-Llama · HyperCLOVAX-SEED · MiniCPM5 · Mi:dm 2.0 · Kanana 1.5(뒤의 둘은 0.24.0 부터) | 같음 | 같음 |
| `qwen35` | Qwen3.5 0.8B · 4B · 9B, Qwen3.8-27B(0.13.0 부터 — ggml-org · lmstudio 의 Q4_K_M) | Q8_0 · Q4_K_M · Q5_K_M · Q6_K, 0.16.0 부터 IQ4_XS · F16 · BF16 · F32 도(행렬마다 섞인 파일도) | CUDA, 정밀 · 빠름(빠름은 0.13.0 부터) |
| `qwen35moe` | Qwen3.6-35B-A3B(MoE — 그래픽 메모리에 들지 않는 전문가는 RAM 에) | Q4_K_M(전문가 Q4_K · Q5_K · Q6_K 또는 Q8_0), 0.16.0 부터 IQ4_XS · 16비트 행렬도 | CUDA, 정밀 |
| `gemma4` | Gemma 4 12B(0.13.0 부터) · E2B · E4B · 26B-A4B(MoE) · 31B(0.24.0 부터) | 행렬이 모두 k-양자화(Q4_K_M 등)이거나 모두 Q8_0 인 파일(E2B · E4B · 26B-A4B 는 k-양자화 파일만) | CUDA, 정밀 |
| `gemma3` | Gemma 3 270M · 1B · 4B · 12B · 27B(0.24.0 부터 — 텍스트만) | k-양자화(Q4_K_M 등) 또는 Q8_0(270M · 1B 는 Q8_0 파일만) | CUDA, 정밀 |
| `deepseek2` | GLM-4.7-Flash · Kanana-2-30B-A3B(0.24.0 부터 — MLA 어텐션 + MoE, 그래픽 메모리에 들지 않는 전문가는 RAM 에) | k-양자화(Q4_K_M 등 — 헤드마다의 행렬은 Q8_0 · Q5_0 도) | CUDA, 정밀 |
| `qwen4exp` | Qwen4-35B-A3B(1.0.0 부터 — MoE, 2,048 토큰보다 긴 문맥은 희소 어텐션, 그래픽 메모리에 들지 않는 전문가는 RAM 에) | k-양자화(Q4_K_M 등) | CUDA, 정밀 |
| `inkling2_loop` | Inkling-2-Mini(1.0.0 부터 — 층 반복 + MoE, 앱의 모델 목록에는 아직 없음) | Q8_0 · Q4_K_M(어텐션 · 임베딩 · 출력 행렬은 Q8_0) | CUDA, 정밀 |

GeulPU 가 직접 돌려 본 파일(앱의 **GeulPU 확인됨** — 앱에서 받으면 바로 씁니다)을 그래픽 메모리로 나누면:

| 그래픽 메모리 | 파일 |
|---|---|
| 4 GB | Qwen3-0.6B Q8_0 · Qwen3.5-0.8B Q8_0 · Gemma-3-270M-it Q8_0 · Gemma-3-1B-it Q8_0(0.24.0 부터) · HyperCLOVAX-SEED-Text-Instruct-1.5B Q4_K_M · MiniCPM5-2B Q4_K_M |
| 6 GB | Qwen3-1.7B Q8_0 · Qwen2.5-1.5B-Instruct Q8_0 · Qwen3-4B Q4_K_M · Qwen3.5-4B Q4_K_M · Gemma-3-4B-it Q4_K_M · Gemma-4-E2B-it Q4_K_M(0.24.0 부터) · Llama-3.2-3B-Instruct Q8_0 · Qwen2.5-3B-Instruct Q8_0 |
| 8 GB | Qwen3-8B Q4_K_M · Qwen3.5-9B Q4_K_M · Qwen2.5-7B-Instruct Q4_K_M · DeepSeek-R1-Distill-Qwen-7B Q4_K_M · DeepSeek-R1-Distill-Llama-8B Q4_K_M · Llama-3.1-8B-Instruct Q4_K_M · Mistral-7B-Instruct-v0.3 Q4_K_M · A.X-4.0-Light Q4_K_M · kanana-1.5-8b-instruct Q4_K_M · Gemma-4-E4B-it Q4_K_M(0.24.0 부터) · Qwen3-4B Q8_0 |
| 12 GB | Qwen3-8B Q8_0 · Qwen2.5-7B-Instruct Q8_0 · Qwen2.5-Coder-7B-Instruct Q8_0 · DeepSeek-R1-Distill-Qwen-7B Q8_0 · Llama-3.1-8B-Instruct Q8_0 · Mistral-7B-Instruct-v0.3 Q8_0 · Gemma-4-12B-it Q4_K_M(0.13.0 부터) · Midm-2.0-Base-Instruct Q4_K_M · Gemma-3-12B-it Q4_K_M(0.24.0 부터) · Qwen3.6-35B-A3B Q4_K_M(RAM 약 10.5 GB 더) · GLM-4.7-Flash Q4_K_M(0.24.0 부터, RAM 약 10 GB 더) · Kanana-2-30B-A3B Q4_K_M(0.24.0 부터, RAM 약 11 GB 더) · Gemma-4-26B-A4B-it Q4_K_M(0.24.0 부터, RAM 약 10 GB 더) |
| 16 GB 이상 | Qwen2.5-14B-Instruct Q4_K_M · Qwen2.5-Coder-14B-Instruct Q4_K_M · DeepSeek-R1-Distill-Qwen-14B Q4_K_M |
| 24 GB 이상 | Gemma-3-27B-it Q4_K_M · Gemma-4-31B-it Q4_K_M(0.24.0 부터 — 개발 PC 의 12 GB 에 들지 않아 원격 H100 서버에서 확인) · Qwen4-35B-A3B Q4_K_M(1.0.0 부터 — n-gram 임베딩 표 14 GB 는 그래픽 메모리에, 들지 않는 전문가는 RAM 에 · 원격 H100 서버에서 확인) |

헤드 크기 64 · 96 · 128 을 받고, RoPE 를 헤드의 일부에만 거는 모델도 받습니다. 미세조정 모델도 돕니다 — 서버가 모델 파일의 채팅 템플릿을
그대로 실행합니다(transformers와 바이트까지 같은 jinja 해석기). Qwen2.5(7B 이상) · Qwen3는 YaRN으로 문맥 131,072 토큰까지 받습니다.
메타데이터에 RoPE 늘이기가 이미 든 파일(`rope.scaling.type` — 커뮤니티의 "128K" GGUF 등)은 어느 구조든 받지 않습니다 —
Qwen2.5 · Qwen3 는 같은 모델의 늘이기 없는 파일이 이 YaRN 으로 131,072 토큰까지 갑니다. GPU: NVIDIA RTX 30 시리즈 이상은 CUDA, 0.24.1부터는
계산 능력 7.x 의 카드(Tesla V100 · T4, RTX 20, GTX 16)도 대체 명령의 CUDA, 그 밖의 Vulkan 1.3 GPU(AMD Radeon RX 9060 XT에서 확인 — AMD의 Windows 드라이버처럼 공유 메모리가 32 KB인 GPU에서는 F16 · BF16 · F32 파일이 아직 돌지 않음). BF16 파일의 빠른 모드는 계산 능력 8.0 이상 NVIDIA GPU 에서 BF16 텐서 코어로 세어(1.0.0 부터), 출력이 GPU 계열(Ampere · Ada 와 Hopper · Blackwell) 안에서 같습니다. Qwen3.5 · Qwen3.6 MoE · Gemma 4 · Gemma 3 · deepseek2 · Qwen4 · Inkling 2 모델은 아직 CUDA 에서만 돕니다. 릴리스는 Windows x64 · Linux
x86-64용입니다(Linux는 CUDA — WSL2와 실제 Linux에서 시험 — 와 Vulkan — 0.24.0 을 Tesla V100 에서 확인). 아직 안 되는 것: 다른 구조(Phi · GLM-4.5 · 4.6 · 4.7 · 5.x 등 — GLM 은 GLM-4.7-Flash 만), 다른 MoE
모델(Mixtral · Qwen3-30B-A3B · DeepSeek-V3 등), 이미지 입력, Q2_K · Q3_K · IQ4_XS 밖의 IQ 형식(IQ4_XS 는 CUDA 에서), macOS
([자세히 — 크기 · 라이선스 · GPU 마다](사용안내.md#지원하는-모델), 환경 · 구조 · 형식 · 모델 파일마다 한 벌의 표: [지원범위.md](지원범위.md)). 앱의 **모델 찾기**는 Hugging Face 의 GGUF 모델 가운데 GeulPU 에서 실행되는
것을 보이고(실행 안 되는 것은 켜면 까닭과 함께), 파일마다 이 PC 의 그래픽 메모리에 맞는지 알려 줍니다.

## 동작 방식

```mermaid
flowchart LR
    B["브라우저 · 내 프로그램<br/>127.0.0.1:44544"] -- "화면 · /api · /v1" --> M["GeulPU.exe<br/>관리자"]
    M -- "모델을 처음 쓸 때" --> G["커널 생성기<br/>PTX · SPIR-V 백엔드"]
    G -- "이 GPU용 커널" --> K[("모듈 폴더")]
    M -- "시작 · /v1 전달" --> S["추론 서버<br/>CUDA · Vulkan"]
    K --> S
    S -- "nvcuda.dll · vulkan-1.dll" --> GPU[("GPU")]
```

모델을 처음 쓸 때 커널 생성기가 그 모델의 모양과 형식에 맞는 GPU 커널을 글(geul)로 쓰고, 글(geul) 컴파일러의 백엔드가 그것을
PTX(NVIDIA)나 SPIR-V(Vulkan)로 바꿉니다. 추론 서버는 그 커널을 그래픽 드라이버로 바로 돌립니다. 활성값은 블록 정수이고, 합은 정수
텐서 코어에서 정확히 더하고, 반올림하는 자리는 모두 [계약](계약/계약.md)에 적혀 있습니다 — 그래서 GPU가 CPU 참조와 비트까지 같을
수 있습니다.

## 문서

| | 한국어 | English |
|---|---|---|
| 사용 안내 — 설치 · 모델 · 채팅 · 설정 · API · 문제 해결 | [사용안내.md](사용안내.md) | [docs/user-guide.md](docs/user-guide.md) |
| 지원 범위 — 환경 · 구조 · 형식 · 모델 파일 | [지원범위.md](지원범위.md) | [docs/support.md](docs/support.md) |
| 디버거 안내서 | [디버거안내.md](디버거안내.md) | [docs/debugger-guide.md](docs/debugger-guide.md) |
| 연구자 안내서 | [연구자안내.md](연구자안내.md) | [docs/research-guide.md](docs/research-guide.md) |
| 모델 평가 안내서 — GGUF 만들기 · 확인 · 고치기 | [모델평가안내.md](모델평가안내.md) | [docs/model-evaluation-guide.md](docs/model-evaluation-guide.md) |
| 정밀도 계약 | [계약/계약.md](계약/계약.md) | [계약/contract.md](계약/contract.md) |
| 개발 — 소스에서 빌드 · 구조 · 점검 | [문서/개발.md](문서/개발.md) | [docs/development.md](docs/development.md) |
| 바뀐 것 · 버전 규칙 | [바뀐것.md](문서/바뀐것.md) · [버전규칙.md](문서/버전규칙.md) | [CHANGELOG.md](CHANGELOG.md) · [docs/versioning.md](docs/versioning.md) |
| 용어 | [용어.md](문서/용어.md) | [docs/glossary.md](docs/glossary.md) |

## 저장소 구조

| 폴더 | 내용 |
|---|---|
| [`엔진/`](엔진/) | GGUF 읽기 · 토크나이저 · 커널 선택 · 샘플링과 로그확률 · 추론 서버 · GPU 백엔드(CUDA · Vulkan) |
| [`커널/`](커널/) | 커널 생성기 — 모델 구조 · 모양 · 가중치 형식 · 장치마다 커널 모듈을 씁니다 |
| [`앱/`](앱/) | `GeulPU.exe`(관리자) · 웹 화면 · 모델 목록 · 릴리스 패키징 |
| [`계약/`](계약/) | 정밀도 계약과 그 CPU 참조 구현(`정수계약.py`) |
| [`도구/`](도구/) | `debugger.py` · `repro_check.py` |
| [`시험/`](시험/) | CI가 돌리는 빠른 점검 · CPU 참조와의 비트 대조 시험 · 서버 회귀 시험 |
| [`재기/`](재기/) | 속도 · 품질 측정 스크립트 |
| [`교차검증/`](교차검증/) | 재현성 기준(출력 · 빌드 해시) |
| [`문서/`](문서/) · [`docs/`](docs/) | 한국어 문서 · 영어 문서 |

## 프로젝트의 방향

GeulPU가 되려는 것은 로컬 모델을 시험하고 디버깅하는 곳입니다. 모델을 미세조정하거나 양자화해 GGUF로 바꾸고, 모든 결과를 다시 만들고
들여다보고 비교할 수 있는 엔진에서 돌립니다 — 내 PC에서도, 다른 사람의 PC에서도. 바탕은 결정성입니다. 같은 입력이 늘 같은 비트를
낸다면, 달라진 곳에는 늘 찾을 수 있는 까닭이 있습니다.

앞으로의 일도 여기서 나옵니다.

- **에이전트를 위한 긴 문맥.** 코딩 에이전트는 지시문만 1만 ~ 1만 5천 토큰이고, 일할수록 프롬프트가 늘어납니다. 결과가 비트까지
  같은 채로, 개인 PC의 GPU에서 10만 토큰 이상을 목표로 합니다.
- **학습에서 시험까지.** 디버거를 PyTorch · Hugging Face 체크포인트와 이어, GGUF 파일을 그것을 만든 원래 모델과 토큰마다 비교할 수
  있게 합니다.
- **더 넓은 지원.** 더 많은 모델 계열 · 가중치 형식 · GPU — 하나하나 CPU 참조와 비트까지 대조한 뒤에 지원합니다.

릴리스마다 더해진 것은 [바뀐 것](문서/바뀐것.md)에 있습니다.

GeulPU는 연구에서 나왔습니다 — 40단계에 걸쳐 단계마다 측정 전에 판정 기준을 정하고, 모든 커널 변형을 시간을 재기 전에 비트까지
대조했습니다. 그 기록과 연구 기록 · 논문 초안은 [GeulPU 연구 저장소](https://github.com/wwoosshh/GeulPU)에 있습니다. 그때의 표어는
지금도 그대로입니다: *적힌 대로만 잃는다. 덜 잃는 데 드는 계산은 숨기지 않는다.*

## 기여

버그 · 재현성 문제 · 하드웨어 결과 보고와 풀 리퀘스트를 한국어 · 영어 모두 환영합니다 — [CONTRIBUTING.md](CONTRIBUTING.md)(영어).
버전은 [버전 규칙](문서/버전규칙.md)을 따릅니다: 호환되지 않는 변경은 MAJOR, 기능 추가는 MINOR, 버그 수정은 PATCH. 보안 문제는
[SECURITY.md](SECURITY.md). 앱이 망으로 보내는 것과 디스크에 남기는 것은 [PRIVACY.md](PRIVACY.md).

## 인용

연구에 GeulPU를 쓰셨다면 인용해 주세요 — GitHub의 **Cite this repository** 단추가 [CITATION.cff](CITATION.cff)를 읽습니다.
릴리스는 모두 Zenodo에 보관됩니다: [10.5281/zenodo.23548056](https://doi.org/10.5281/zenodo.23548056)은 모든 버전을 가리키고, 버전마다의
DOI는 Zenodo 페이지에 있습니다.

## 라이선스

GeulPU는 [MIT 라이선스](LICENSE)입니다. 모델은 저마다의 라이선스(Apache 2.0 · MIT · Meta의 Llama 커뮤니티 라이선스 등)가 있고, 앱의 모델
자세히 보기에 나옵니다.
