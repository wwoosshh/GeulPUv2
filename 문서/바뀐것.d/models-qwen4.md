갈래: 더함

- **엔진이 Qwen4(`qwen4exp` — Qwen4-35B-A3B)를 받습니다(첫 단계).** 하이퍼커넥션(잔차 흐름 넷) · n-gram 임베딩 · σ 게이트 GDN 의 판과 구조를
  더했습니다. 정밀 모드 · CUDA 만, k-양자화 파일(Q4_K_M 등)입니다. 합성 파일과 실제 파일(H100)에서 계약의 CPU 참조와 비트까지 같음을
  확인했고, 앱의 모델 목록은 다음 단계입니다.

---

- **The engine accepts Qwen4 (`qwen4exp` — Qwen4-35B-A3B), first step.** Kernels and a structure for hyper-connections (four residual
  streams), the n-gram embedding and the σ-gated GDN output. Exact mode, CUDA only, k-quant files (Q4_K_M and similar). Bit-equal to the
  contract's CPU reference on a synthetic file and on the real file (H100); the app's model list comes next.
