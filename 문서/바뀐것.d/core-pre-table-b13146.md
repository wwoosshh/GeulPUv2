갈래: 바꿈

- **토크나이저의 사전 처리 표를 llama.cpp b13146 에 맞췄습니다.** 사전 처리 이름(`tokenizer.ggml.pre`) 둘을 새로 알아봅니다 — `qwen4`(Qwen4 —
  Qwen3.5 의 나누기에 ignore_merges)와 `raon`. `raon` 은 llama.cpp 가 손으로 짠 나누기를 쓰는데 엔진에는 그 길이 없어 일반 정규식 엔진으로
  나눕니다(llama.cpp 와 같은지는 시험하지 않았습니다). 이미 있던 이름 101 개의 나누기 규칙은 그대로라 지금 모델의 토큰은 바뀌지 않습니다.

---

- **The pre-tokenizer table now follows llama.cpp b13146.** Two pre-tokenizer names (`tokenizer.ggml.pre`) are new — `qwen4` (Qwen4: the
  Qwen3.5 split with ignore_merges) and `raon`. llama.cpp splits `raon` with a hand-written routine the engine does not have, so the engine's
  general regex engine splits it (not tested against llama.cpp). The rules of the 101 existing names are unchanged, so current models get the
  same tokens.
