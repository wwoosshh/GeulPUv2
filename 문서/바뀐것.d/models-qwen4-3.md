갈래: 더함

- **Qwen4 의 희소 어텐션(QSA)을 더해 2,048 토큰보다 긴 문맥을 받습니다.** 전체 어텐션 층마다 인덱서가 토큰 4 개씩의 블록에 점수를 매겨
  질의마다 상위 블록 512 개(토큰 2,048)와 덜 찬 마지막 블록만 봅니다. 고르기 · 고른 블록만 보는 어텐션이 계약의 CPU 참조와 비트까지
  같습니다(합성 파일, 실제 파일의 앞 4 층으로 2,300 토큰). 속도는 아직 다듬지 않았습니다.

---

- **Qwen4's sparse attention (QSA): contexts longer than 2,048 tokens.** In every full-attention layer an indexer scores blocks of four
  tokens, and each query reads only its top 512 blocks (2,048 tokens) plus the unfinished last block. Block selection and the attention
  over the chosen blocks are bit-equal to the contract's CPU reference (synthetic file; the real file's first 4 layers on 2,300 tokens).
  Speed is not tuned yet.
