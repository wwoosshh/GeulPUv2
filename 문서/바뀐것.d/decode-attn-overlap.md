갈래: 바꿈

- **동시 요청이 많을 때 생성이 더 빨라졌습니다(16비트 KV 의 빠른 모드 — BF16 등).** 생성 걸음의 어텐션 커널이 키와 값을 따로 기다리고,
  요청이 여덟 개 이상이면(계산 능력 9 이상 GPU) 블록 하나가 키 조각 여럿을 돌며 다음 조각을 셈과 겹쳐 올립니다. 조각마다의 셈은 그대로라
  출력 비트는 같습니다. H100(MIG 조각)에서 Qwen3-8B BF16 빠른 모드의 어텐션 커널이 요청 64 개에서 0.67 ~ 0.68 배가 되어, 생성 걸음이 깊이
  640 에서 25.4 → 22.9 ms, 깊이 2,048 에서 39.0 → 32.4 ms 가 됐습니다. 8비트 KV 의 빠른 모드는 그대로이고, 계산 능력 9 미만 GPU 는 키 · 값을
  따로 기다리는 것만 바뀌었습니다(재지 않았습니다) — 자세한 것은 [문서/대용량처리.md](../대용량처리.md) 의 '조각 겹치기'.

---

- **Faster generation with many concurrent requests in fast mode with 16-bit KV (BF16 and others).** The decode-step attention
  kernel now waits for keys and values separately, and with eight or more requests (GPUs of compute capability 9 and up) one block
  loops over several key tiles and loads the next tile while computing the current one. Each tile is computed exactly as before,
  so the output bits are unchanged. On an H100 (MIG slice), Qwen3-8B BF16 in fast mode got a 0.67–0.68x attention kernel with 64
  requests; the decode step went from 25.4 to 22.9 ms at depth 640 and from 39.0 to 32.4 ms at depth 2,048. Fast mode with 8-bit
  KV is unchanged; on GPUs below compute capability 9 only the separate key/value wait changes (not measured) — details in
  "조각 겹치기" of [문서/대용량처리.md](../대용량처리.md).
