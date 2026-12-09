갈래: 바꿈

- **H100(계산 능력 9.0)에서 BF16 파일의 빠른 모드가 프롬프트를 더 빨리 셉니다.** 프롬프트의 행렬곱에 Hopper 의 `wgmma` 명령을 쓰는 판을
  더했고, 엔진이 재서 빠를 때만 고릅니다. 어느 판이든 같은 셈이라 출력 비트는 같습니다. 앱은 H100 에서 BF16 파일을 처음 불러올 때 이 판이 든
  모듈(이름에 `_sm90a`)을 따로 만듭니다. H100(MIG 조각)에서 Qwen3-8B BF16 빠른 모드의 한 요청 프롬프트가 512 토큰 6,715 → 9,311 토큰/초,
  2,048 토큰 5,961 → 7,996 토큰/초, 동시 64 요청(프롬프트 512 + 답 256)이 1,273 → 1,436 토큰/초가 됐고, 생성 속도는 전과 같습니다. 그 밖의
  GPU 는 전과 같습니다 — 자세한 것은 [문서/BF16행렬곱.md](../BF16행렬곱.md) 의 B3.

---

- **Faster prompts for BF16 files in fast mode on the H100 (compute capability 9.0).** Prompt matrix multiplications gained a
  kernel that uses Hopper's `wgmma` instruction; the engine measures it and uses it only where it is faster. All kernels compute
  the same operations, so the output bits are unchanged. On the H100 the app builds a separate module with this kernel (its
  name contains `_sm90a`) the first time it loads a BF16 file. On an H100 (MIG slice), Qwen3-8B BF16 in fast mode went from 6,715
  to 9,311 tokens/s for a 512-token prompt, from 5,961 to 7,996 for 2,048 tokens, and from 1,273 to 1,436 tokens/s at 64
  concurrent requests (512-token prompt + 256 new tokens); generation speed is unchanged. Other GPUs are unchanged — details in
  B3 of [문서/BF16행렬곱.md](../BF16행렬곱.md).
