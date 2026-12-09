갈래: 바꿈

- **동시 요청이 많을 때 생성이 더 빨라졌습니다(16비트 KV 의 빠른 모드 — BF16 등).** 생성 걸음의 어텐션 커널이 질의 머리의 수(Qwen3-8B 넷)보다
  많은 텐서곱 행(16 개)의 빈 몫을 더는 셈하지 않습니다. 쓰는 행의 셈은 그대로라 출력 비트는 같습니다. H100(MIG 조각)에서 Qwen3-8B BF16 빠른
  모드의 어텐션 커널이 0.72 배가 되어, 요청 64 개를 한 걸음에 셈하는 생성 걸음이 깊이 640 에서 28.2 → 25.4 ms, 깊이 2,048 에서 47.1 → 39.1 ms
  가 됐습니다. 8비트 KV 의 빠른 모드(Q4_K_M 등의 기본)는 그대로이고, 다른 GPU 도 같은 커널을 쓰지만 재지 않았습니다 — 자세한 것은
  [문서/대용량처리.md](../대용량처리.md) 의 '빈 행 건너뛰기'.

---

- **Faster generation with many concurrent requests in fast mode with 16-bit KV (BF16 and others).** The decode-step attention
  kernel no longer computes the empty share of its 16 tensor-core rows beyond the query heads per KV head (four for Qwen3-8B).
  Real rows are computed exactly as before, so the output bits are unchanged. On an H100 (MIG slice), Qwen3-8B BF16 in fast mode
  got a 0.72x attention kernel; a decode step that computes 64 requests went from 28.2 to 25.4 ms at depth 640 and from 47.1 to
  39.1 ms at depth 2,048. Fast mode with 8-bit KV (the default for Q4_K_M and similar) is unchanged; other GPUs use the same
  kernel but were not measured — details in "빈 행 건너뛰기" of [문서/대용량처리.md](../대용량처리.md).
