갈래: 바꿈

- **BF16 파일의 빠른 모드는 어텐션도 텐서 코어로 셉니다(계약 2.3 — 헤드 128 · RoPE 128 의 모델, 계산 능력 8.0 이상 NVIDIA GPU).** 키 · 값을
  F16 으로 캐시에 두고 점수와 가중합을 F16 텐서 코어 곱 · fp32 누적으로 셉니다 — 정밀 모드와의 차이(KL)가 전의 빠른 모드와 같은 급이고
  llama.cpp 와 같은 급입니다(Qwen3-8B · Qwen2.5-7B · Llama-3.1-8B, 판정 B″ — 긴 창에서는 llama.cpp 의 0.41 ~ 0.46 배). H100 에서 전의 빠른
  모드보다 프롬프트 8,192 토큰이 1.54 배, 2,048 토큰이 1.22 배, 동시 64 요청이 1.05 ~ 1.09 배 빠르고, 생성은 같습니다
  ([텐서코어어텐션.md](../텐서코어어텐션.md)). 이 빠른 모드의 출력 비트가 전과 다릅니다(GPU 계열 안에서는 같다). 같은 모델의 문맥 저장소는 전의
  것을 쓰지 않습니다(계약 이름에 `F16A`). 정밀 모드, 8비트 KV, 양자화 파일, 헤드가 128 이 아닌 모델, 계산 능력 7.x · Vulkan 장치는 전과
  같습니다.

---

- **Fast mode for BF16 files now computes attention on tensor cores too (contract 2.3 — models with head size 128 and RoPE over 128,
  NVIDIA GPUs of compute capability 8.0 and higher).** Keys and values are cached in F16 and scores and weighted sums use F16
  tensor-core products with float32 accumulation — the KL against exact mode is at the previous fast mode's level and at
  llama.cpp's (Qwen3-8B · Qwen2.5-7B · Llama-3.1-8B, criterion B″ — 0.41–0.46× llama.cpp's in the long window). On an H100,
  8,192-token prompts are 1.54× faster than the previous fast mode, 2,048-token prompts 1.22×, 64 concurrent requests 1.05–1.09×,
  and generation is unchanged ([텐서코어어텐션.md](../텐서코어어텐션.md)). This fast mode's output bits differ from before (they still match
  within one GPU family). The context store does not reuse the previous chunks for the same model (the contract name carries
  `F16A`). Exact mode, 8-bit KV, quantized files, models whose head size is not 128, and compute capability 7.x · Vulkan devices are
  unchanged.
