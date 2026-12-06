갈래: 고침

- **글 안에 NUL 문자(U+0000)가 든 요청을 받습니다.** 전에는 요청 JSON 의 `\u0000` 을 400 오류로 거절했습니다 — PDF 에서 뽑은 글에는
  이 글자가 흔해, 논문 500편을 읽는 호출 2,210 개 가운데 19 개가 거절됐습니다. 이제 NUL 은 llama.cpp · Hugging Face 토크나이저와 같은
  토큰이 되고(바이트 BPE 는 바이트 글자 하나, SentencePiece · Gemma 4 는 `<0x00>`), 채팅 틀의 `tojson` 과 응답에서는 `\u0000` 으로
  씁니다. NUL 이 없는 요청의 토큰은 그대로입니다.

---

- **Requests whose text contains a NUL character (U+0000) are accepted.** A `\u0000` in the request JSON used to be refused with
  HTTP 400 — text extracted from PDFs often has it, and 19 of 2,210 calls that read 500 papers were refused. NUL now becomes the same
  token as in llama.cpp and the Hugging Face tokenizers (one byte character for byte-level BPE, `<0x00>` for SentencePiece and
  Gemma 4), and the chat template's `tojson` and the responses write it as `\u0000`. Requests without NUL get the same tokens as before.
