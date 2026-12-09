갈래: 바꿈

- **동시 요청이 많을 때 생성이 빨라졌습니다.** 생성 걸음의 어텐션 끝에서 조각 결과를 합치는 커널을, 요청이 많고 문맥이 짧은 걸음에서는
  스레드가 적은 판으로 고릅니다. 두 판은 같은 셈을 같은 차례로 해서 출력 비트는 같습니다. H100(MIG 조각)에서 Qwen3-8B BF16 빠른 모드의
  동시 32 요청(프롬프트 512 + 답 256)이 955 → 1,033 토큰/초(vLLM 결정 모드 982), 동시 64 가 1,126 → 1,236 토큰/초로 늘었고, 요청이
  적을 때는 전과 같습니다 — 자세한 것은 [문서/대용량처리.md](../대용량처리.md) 의 '2단계 앞'.

---

- **Faster generation with many concurrent requests.** At the end of decode-step attention, the kernel that merges the partial
  results now runs in its smaller-block form when a step has many requests and short contexts. Both forms compute the same
  operations in the same order, so the output bits are unchanged. On an H100 (MIG slice), Qwen3-8B BF16 in fast mode went from 955
  to 1,033 tokens/s at 32 concurrent requests (512-token prompt + 256 new tokens; vLLM batch-invariant 982) and from 1,126 to 1,236
  at 64; with few requests it is unchanged — details in "2단계 앞" of [문서/대용량처리.md](../대용량처리.md).
