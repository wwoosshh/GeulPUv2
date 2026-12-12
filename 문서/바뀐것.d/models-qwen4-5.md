갈래: 더함

- **앱의 모델 목록에 Qwen4-35B-A3B(Q4_K_M, 36.1 GB)를 넣었습니다.** H100 에서 리눅스 앱(화면 없이 API 로)으로 실행 · 채팅 · 도구 호출을
  확인했고, 전문가 일부를 RAM 에 두어도 출력이 같습니다. 아직 CUDA · 정밀 모드만이고, n-gram 임베딩 표를 그래픽 메모리에 두어 24 GB GPU 를 권합니다. 같은 확인에서 찾은 결함 —
  서버가 256 토큰을 넘는 프롬프트에서 오류로 끝나던 것(판을 재는 버퍼가 작았다) — 도 고쳤습니다.

---

- **Qwen4-35B-A3B (Q4_K_M, 36.1 GB) is in the app's model list.** Running, chat and tool calls were checked on an H100 through the Linux
  app (headless, over the API), and the output is the same with part of the experts in RAM. CUDA and Exact mode only for now; the n-gram embedding table stays in graphics memory, so a 24 GB GPU is
  recommended. The same check found and fixed a defect: the server exited with an error on prompts longer than 256 tokens (the
  plan-measuring buffers were too small).
