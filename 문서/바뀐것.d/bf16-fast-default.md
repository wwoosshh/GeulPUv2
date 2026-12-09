갈래: 바꿈

- **BF16 파일은 계산 능력 8.0 이상 NVIDIA GPU 에서 빠른 모드가 기본이고, 빠른 모드는 BF16 텐서 코어로 곱합니다(계약 1.4).** 활성값을
  BF16 으로 바꿔 파일의 BF16 가중치와 텐서 코어로 곱합니다 — 정밀 모드와의 차이(KL)가 llama.cpp 와 같은 급이고(Qwen3-8B · Qwen2.5-7B ·
  Llama-3.1-8B, 판정 B″), H100 에서 전의 빠른 모드보다 프롬프트 처리가 1.4 ~ 1.7 배, 생성이 1.2 배 빠릅니다([BF16행렬곱.md](../BF16행렬곱.md)). 설정에
  '계산 방식 — BF16 파일'이 새로 있고(기본 빠름, 파이썬 API 의 `precision_bf16`), 계산 방식 칩 · 디버거 · 재현 파일에 `BF16` 과 GPU
  계열이 보입니다. 이 빠른 모드의 출력 비트는 GPU 계열(Ampere · Ada 와 Hopper · Blackwell)마다 다르고 같은 계열 안에서는 같습니다.
  F16 · F32 파일, 계산 능력 7.x(V100 등) · Vulkan 장치, 양자화 파일은 전과 같습니다. 전 판의 빠른 모드로 센 BF16 파일의 기록은 계산 능력
  8.0 이상 GPU 에서 같은 비트로 다시 셀 수 없습니다(디버거 · 재현 검사가 그 차이를 알립니다).

---

- **BF16 files default to fast mode on NVIDIA GPUs of compute capability 8.0 and higher, and fast mode multiplies on BF16 tensor
  cores (contract 1.4).** Activations are rounded to BF16 and multiplied with the file's BF16 weights on tensor cores — the KL
  against exact mode is at llama.cpp's level (Qwen3-8B · Qwen2.5-7B · Llama-3.1-8B, criterion B″), and on an H100 prompt processing
  is 1.4–1.7× and generation 1.2× faster than the previous fast mode ([BF16행렬곱.md](../BF16행렬곱.md)). Settings have a new "Computation mode — BF16
  files" (fast by default; `precision_bf16` in the Python API), and the mode chip, the debugger and repro files show `BF16` with the
  GPU family. This fast mode's output bits differ between GPU families (Ampere · Ada and Hopper · Blackwell) and match within one.
  F16 · F32 files, compute capability 7.x (V100 and others), Vulkan devices and quantized files are unchanged. Records of BF16 files
  made in the previous fast mode cannot be recomputed bit for bit on GPUs of compute capability 8.0 and higher (the debugger and the
  repro check say so).
