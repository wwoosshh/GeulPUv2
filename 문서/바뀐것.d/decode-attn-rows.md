갈래: 바꿈

- **H100 같은 계산 능력 9.0 이상 GPU 에서 동시 요청이 많을 때 생성이 더 빨라졌습니다.** 생성 걸음의 어텐션 커널을, 한 걸음에 같이 셈하는
  요청이 2 개 이상이면 SM 에 블록을 더 올리는 판으로 고릅니다. 두 판은 같은 셈이라 출력 비트는 같습니다. H100(MIG 조각)에서 Qwen3-8B
  BF16 빠른 모드의 동시 64 요청(프롬프트 512 + 답 256)이 1,236 → 1,275 토큰/초, 동시 32 가 1,034 → 1,060 토큰/초(vLLM 결정 모드 982)가
  됐고, 요청이 적을 때는 전과 같습니다. 그 밖의 GPU 는 재지 않아 전과 같습니다 — 자세한 것은 [문서/대용량처리.md](../대용량처리.md) 의
  '어텐션 커널을 행 수로 고르기'.

---

- **Faster generation with many concurrent requests on GPUs of compute capability 9.0 and higher, such as the H100.** When a
  decode step computes 2 or more requests, its attention kernel now runs in a form that fits more blocks per SM. Both forms
  compute the same operations, so the output bits are unchanged. On an H100 (MIG slice), Qwen3-8B BF16 in fast mode went from 1,236
  to 1,275 tokens/s at 64 concurrent requests (512-token prompt + 256 new tokens) and from 1,034 to 1,060 at 32 (vLLM batch-invariant
  982); with few requests it is unchanged. Other GPUs were not measured and keep the previous kernel — details in "어텐션 커널을 행
  수로 고르기" of [문서/대용량처리.md](../대용량처리.md).
