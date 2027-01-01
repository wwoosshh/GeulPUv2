갈래: 더함

- **Gemma 3 270M · 1B의 혼합 양자화**를 CUDA에서 불러와 대화할 수 있습니다. 두 크기 모두 Q4_K_M · Q5_K_M · Q6_K 파일로 확인했습니다. 앱은 받기 전에 행렬별 형식을 검사합니다.

---

- **Mixed quantization for Gemma 3 270M and 1B on CUDA.** We verified chat with Q4_K_M, Q5_K_M and Q6_K at both sizes. The app checks tensor types before downloading the full file.
