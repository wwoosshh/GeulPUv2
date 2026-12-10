갈래: 바꿈

- **H100 에서 BF16 파일의 빠른 모드가 프롬프트의 선형층을 약 10 % 빨리 셉니다.** Hopper 의 `wgmma` 행렬곱 판이 결과를 쓰는 마지막 단계의
  메모리 읽기(치우침 · 잔차)를 몰아서 냅니다 — 전에는 읽기마다 앞의 쓰기를 기다렸습니다. 셈과 그 차례는 같아 출력 비트는 그대로입니다.
  H100(MIG 조각)에서 Qwen3-8B 의 선형층 넷이 행 512 에서 1.058 → 0.953 ms, 행 2,048 에서 3.294 → 2.976 ms 입니다 — 자세한 것은
  [BF16행렬곱.md](../BF16행렬곱.md) 의 '선형층 진단'.

---

- **Faster prompt linear layers for BF16 files in fast mode on the H100 (about 10 %).** The Hopper `wgmma` matrix-multiplication
  kernel now issues the memory reads of its final write-out step (bias and residual) together; before, each read waited for the
  previous write. The operations and their order are unchanged, so the output bits stay the same. On an H100 (MIG slice), the four
  Qwen3-8B linear layers take 0.953 ms instead of 1.058 ms at 512 rows and 2.976 ms instead of 3.294 ms at 2,048 rows — details
  under '선형층 진단' in [BF16행렬곱.md](../BF16행렬곱.md).
