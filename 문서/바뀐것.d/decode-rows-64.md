갈래: 더함

- **서버가 동시 요청을 64 개까지 받습니다(Qwen2.5 · Qwen3 · Llama · Mistral).** `--슬롯`(`--slots`)을 64 까지 줄 수 있고(다른 구조는
  8 까지, `--덩이` 보다 많을 수 없습니다), 생성 스텝 하나가 요청 64 개를 함께 계산합니다. H100(MIG 조각)에서 Qwen3-8B 16비트 · 빠른 모드의
  2,000 요청(프롬프트 1,000 + 답 200)이 27.0 분(동시 8)에서 14.8 분(동시 64)으로 줄었습니다. 슬롯 8 이하는 메모리 · 속도가 전과 같고,
  출력 비트는 함께 도는 요청의 수와 상관없이 같습니다 — 자세한 것은 [문서/대용량처리.md](../대용량처리.md) 의 1단계.

---

- **The server takes up to 64 concurrent requests (Qwen2.5 · Qwen3 · Llama · Mistral).** `--slots` now goes up to 64 (other
  structures stay at 8, and it may not exceed `--chunk`), and one decode step computes up to 64 requests together. On an H100 (MIG
  slice), 2,000 requests (1,000-token prompt + 200 new tokens) with Qwen3-8B 16-bit weights in fast mode went from 27.0 min (8
  concurrent) to 14.8 min (64 concurrent). Up to 8 slots, memory and speed are unchanged, and the output bits do not depend on how many
  requests run together — details in stage 1 of [문서/대용량처리.md](../대용량처리.md).
