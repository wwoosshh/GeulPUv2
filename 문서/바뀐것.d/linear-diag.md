갈래: 바꿈

- **H100 에서 BF16 파일의 빠른 모드가 프롬프트의 선형층을 약 10 % 빨리 셉니다.** Hopper 의 `wgmma` 행렬곱 판이 결과를 쓰는 마지막 단계의
  메모리 읽기(치우침 · 잔차)를 몰아서 냅니다 — 전에는 읽기마다 앞의 쓰기를 기다렸습니다. 셈과 그 차례는 같아 출력 비트는 그대로입니다.
  H100(MIG 조각)에서 Qwen3-8B 의 선형층 넷이 행 512 에서 1.058 → 0.953 ms, 행 2,048 에서 3.294 → 2.976 ms 입니다 — 자세한 것은
  [BF16행렬곱.md](../BF16행렬곱.md) 의 '선형층 진단'.
- **H100(계산 능력 9.0)에서 BF16 빠른 모드는 프롬프트를 1,024 토큰씩 나눠 셉니다(전에는 512).** 앱이 이 모듈로 서버를 띄울 때 `--덩이 1024`
  를 넘깁니다. 출력 비트는 나누는 크기와 상관없이 같습니다. H100(MIG 조각)에서 Qwen3-8B 의 한 요청 프롬프트가 8,192 토큰 8,051 → 9,083
  토큰/초, 2,048 토큰 10,457 → 12,271 토큰/초, 동시 64 요청(프롬프트 1,000 + 답 200)이 1,036 → 1,177 토큰/초가 됩니다. 긴 프롬프트가 들어오는
  동안 다른 요청의 생성은 그만큼 더 기다립니다. 그 밖의 GPU 와 모드는 전과 같습니다 — [대용량처리.md](../대용량처리.md) 의 '청크'.

---

- **Faster prompt linear layers for BF16 files in fast mode on the H100 (about 10 %).** The Hopper `wgmma` matrix-multiplication
  kernel now issues the memory reads of its final write-out step (bias and residual) together; before, each read waited for the
  previous write. The operations and their order are unchanged, so the output bits stay the same. On an H100 (MIG slice), the four
  Qwen3-8B linear layers take 0.953 ms instead of 1.058 ms at 512 rows and 2.976 ms instead of 3.294 ms at 2,048 rows — details
  under '선형층 진단' in [BF16행렬곱.md](../BF16행렬곱.md).
- **On the H100 (compute capability 9.0), BF16 fast mode processes prompts in chunks of 1,024 tokens (was 512).** The app passes
  `--chunk 1024` when it starts the server with this module. The output bits do not depend on the chunk size. On an H100 (MIG
  slice), a single Qwen3-8B request went from 8,051 to 9,083 tokens/s for an 8,192-token prompt and from 10,457 to 12,271 for 2,048
  tokens, and 64 concurrent requests (1,000-token prompt + 200 new tokens) from 1,036 to 1,177 tokens/s. While a long prompt is
  processed, other requests wait longer between generated tokens. Other GPUs and modes are unchanged — see '청크' in
  [대용량처리.md](../대용량처리.md).
