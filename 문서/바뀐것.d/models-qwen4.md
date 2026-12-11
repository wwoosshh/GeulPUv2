갈래: 더함

- **엔진이 Qwen4(`qwen4exp` — Qwen4-35B-A3B)를 받습니다(첫 단계).** 하이퍼커넥션(잔차 흐름 넷) · n-gram 임베딩 · σ 게이트 GDN 의 판과 구조를
  더했습니다. 처음에는 문맥 2,048 토큰까지(희소 어텐션 QSA 는 이 길이까지 모든 키를 보므로 같은 계산), 정밀 모드 · CUDA 만, k-양자화
  파일(Q4_K_M 등)입니다. 합성 파일에서 계약의 CPU 참조와 비트까지 같음을 확인했고, 실제 파일의 확인과 앱의 모델 목록은 다음 단계입니다.

---

- **The engine accepts Qwen4 (`qwen4exp` — Qwen4-35B-A3B), first step.** Kernels and a structure for hyper-connections (four residual
  streams), the n-gram embedding and the σ-gated GDN output. For now: context up to 2,048 tokens (QSA sparse attention reads every key up to
  that length, so the computation is the same), exact mode, CUDA only, k-quant files (Q4_K_M and similar). Bit-equal to the contract's CPU
  reference on a synthetic file; the real-file check and the app's model list come next.
