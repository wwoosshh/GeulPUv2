갈래: 더함

- **Ingot-II Affine 9B**의 혼합 GGUF를 CUDA 정밀 모드에서 실행할 수 있습니다. V100에서 32층 생성과 반복 대화를 확인하고 로짓 5,959,680개를 CPU 참조와 대조했습니다.

---

- **Ingot-II Affine 9B.** CUDA exact mode runs this mixed GGUF. We tested all 32 layers and repeated chat on a V100. All 5,959,680 logits matched the CPU reference bit for bit.
