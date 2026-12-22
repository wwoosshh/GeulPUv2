# NPU 분담이 CPU보다 빨라지지 않는 이유와 다음 실험

2026-12-23. `research/npu-baseline`(f0f6009)의 원자료와 코드를 읽고, CPU 부분을 다른 PC(Intel Core i7-14700K, NPU 없음)에서 다시 측정한 기록이다. NPU는 새로 측정하지 않았다.

## 결론

1. **NPU를 거의 쓰지 못하고 있다.** 정수 행렬곱 구간의 실제 속도는 0.014 TOPS다. 같은 프로세서(Ryzen AI 7 350)로 측정한 논문은 INT8 입력 · INT32 출력 행렬곱에서 최대 25.31 TOPS를 보고했다 [1].
2. **비교 대상인 CPU 경로도 CPU를 거의 쓰지 못하고 있다.** 같은 비트를 내는 벡터 코드로 바꾸면 256행 FFN 층 하나가 152 ms에서 2.3 ms로, 438 ms에서 2.7 ms로 줄어든다.
3. **정수 계산은 NPU, FP32 누산은 CPU가 맡는 지금 분담으로는 고친 CPU보다 의미 있게 빨라질 수 없다.** NPU가 0초에 끝난다고 가정해도, 남은 누산 시간이 층 전체를 CPU로 계산하는 시간과 비슷하다. 이 PC에서 가장 유리한 조건에서도 24% 단축이 한계였다.
4. **NPU로 이득을 보려면 FP32 누산까지 NPU 안에서 끝내야 한다.** 그 속도를 코어 하나에서 먼저 측정하는 것이 다음 실험이다(4절).

부분합 압축, 전송량 축소, 제출 용량 조정은 4절의 결과가 나올 때까지 멈추는 편이 낫다. 셋 다 3번의 한계 안에 있다.

노트북에서 할 일은 순서대로 셋이다.

1. 고친 CPU 코드를 빌드해 같은 층을 다시 측정한다(6절). 이 시간이 NPU가 넘어야 할 기준이 된다.
2. AMD의 행렬곱 예제를 그대로 실행해 노트북 NPU의 실제 속도를 확인한다(1절). 코드를 새로 쓰지 않아도 된다.
3. 코어 하나에서 FP32 누산 속도를 측정하고, 계속할지 판정한다(4절).

여기서 FP32 누산은 깊이 32 블록마다 부분합에 스케일을 곱하고 더해 반올림하는 단계다. 기존 문서에서 "CPU 후처리"라고 부른 것과 같다.

## 1. NPU 구간의 실제 속도

FFN up(256행, 출력 3,072, 깊이 1,024)의 정수 곱셈-덧셈은 활성값의 8비트 자리 둘을 합쳐 16.1억 번이다. [`transfer-diagnostic.json`](next_stage/results/transfer-diagnostic.json)의 비압축 경로에서 실행 대기 시간의 중앙값은 228.7 ms이므로, 초당 70억 번이다. 곱셈과 덧셈을 따로 세면 0.014 TOPS로, 논문 값의 약 1,800분의 1이다.

코드에서 확인한 이유는 다음과 같다.

- **행렬 명령을 쓰지 않는다.** [`generated.cc`](gl_aie/generated.cc)의 `dot_loaded`는 32개를 곱한 뒤 `reduce_add`로 하나로 더한다. AMD가 공개한 커널 `matmul_vectorized_8x8x8_i8_i32`는 8×8 블록 둘을 한 명령으로 곱한다(곱셈 512개). 고정해 둔 MLIR-AIE 버전(1631e1b)에도 들어 있다 [2].
- **코어 32개 가운데 4개만 쓴다.**
- 코어 하나만 봐도 느리다. [`multiworker.json`](next_stage/results/multiworker.json)에서 코어 1개의 결과는 초당 15억 번으로, 최대 클록 1.8 GHz 기준 사이클당 곱셈이 1개가 되지 않는다. 논문은 같은 세대의 코어 하나에서 사이클당 384개를 보고했다.

이 부분은 정확한 정수 합이라 더하는 순서를 바꿔도 값이 같다. 깊이 32마다 부분합을 따로 내는 것만 지키면 계약의 비트는 바뀌지 않는다.

노트북 NPU의 실제 속도는 AMD의 `whole_array` 예제로 바로 확인할 수 있다 [3]. MLIR-AIE의 `programming_examples/basic/matrix_multiplication/whole_array`에서 실행하면 컴파일, 실행, 결과 검증을 한 번에 하고 속도를 출력한다. 아래 크기는 예제의 배수 조건에 맞춘 것이며, 이 문서를 쓴 PC에는 NPU가 없어 실행해 보지 못했다.

```powershell
python whole_array.py --dev npu2 --dtype_in i8 --dtype_out i32 --n-aie-cols 8 -M 2048 -K 2048 -N 2048 -m 64 -k 64 -n 32
```

다만 25 TOPS를 이 계약의 목표로 잡으면 안 된다. 논문의 행렬곱은 깊이 전체를 더해 값 하나를 내지만, 이 계약은 깊이 32마다 하나를 내므로 출력이 32~96배 많다.

## 2. CPU 경로의 실제 속도

기존 CPU 경로가 느린 이유는 두 가지다.

- [`post.c`](next_stage/post.c)는 FMA를 FP64 곱셈과 오차 보정으로 에뮬레이션하고 값을 하나씩 처리한다. CPU의 FMA 명령은 같은 계산을 반올림 한 번으로 한다. FTZ와 DAZ를 켜면 규칙 R과도 같다. `geul_fma`와 133,825,904번 비교해 불일치가 없었다.
- [`cpu_linear.py`](next_stage/cpu_linear.py)는 출력을 1,024열씩 나눠 스레드에 맡긴다. 출력이 1,024열인 `ffn_down`과 `attn_output`은 스레드를 4개로 설정해도 하나로 실행된다.

[`cpu_layer.c`](next_stage/cpu_layer.c)는 같은 계약을 벡터 명령으로 다시 작성한 것이다. 정수 합과 FP32 누산을 한 반복문에서 처리해 부분합을 메모리에 쓰지 않는다. 블록 순서와 블록마다 한 번인 반올림은 그대로다.

층 하나의 시간이다. Intel Core i7-14700K, 스레드 4개, 7회 중앙값(ms)이며 측정한 모든 출력이 계약 참조와 비트까지 같다.

| 연산 | 행 | 기존 CPU | 고친 CPU | 누산만, 기존 코드 | 누산만, 고친 코드 |
|---|---:|---:|---:|---:|---:|
| ffn_up | 16 | 9.4 | 0.30 | 5.7 | 0.29 |
| ffn_up | 64 | 37.6 | 0.77 | 22.7 | 0.77 |
| ffn_up | 256 | 152 | 2.3 | 89.6 | 2.6 |
| ffn_down | 16 | 27.6 | 0.36 | 5.9 | 0.29 |
| ffn_down | 64 | 110 | 0.86 | 23.3 | 0.65 |
| ffn_down | 256 | 438 | 2.7 | 89.4 | 2.4 |

요청 전체의 첫 출력까지 시간이다. `compare_systems.py`와 같은 입력을 썼고, 로짓 해시는 노트북에서 기록한 `system-cpu-*.json`과 모두 같다.

| 입력 토큰 | 기존 CPU | 고친 CPU | 그중 선형층 (기존 → 고침) | 고친 뒤 어텐션과 나머지 |
|---:|---:|---:|---:|---:|
| 16 | 3.3초 | 1.4초 | 2.1초 → 0.06초 | 1.3초 |
| 64 | 13.5초 | 5.5초 | 8.4초 → 0.11초 | 5.4초 |
| 256 | 69.0초 | 33.3초 | 34.9초 → 0.34초 | 32.9초 |

고친 뒤에는 선형층이 거의 사라지고 NumPy 참조 코드인 어텐션과 나머지가 시간을 차지한다.

## 3. 지금 분담의 한계

2절 표의 "누산만, 고친 코드"는 NPU가 정수 계산을 0초에 끝내고 부분합이 이미 메모리에 있다고 가정한 시간이다. 256행에서 이 값은 2.6 ms와 2.4 ms이고, 고친 CPU가 층 전체를 계산하는 시간은 2.3 ms와 2.7 ms다. 두 값의 차이가 이 분담으로 얻을 수 있는 최대 이득이다. 표의 여섯 조건 가운데 가장 큰 것이 ffn_down 64행의 24%이고, ffn_up에서는 거의 없다.

부분합이 크기 때문이다. 256행 FFN 층 하나의 부분합은 96 MiB인데 가중치는 3 MiB다. CPU가 부분합을 읽어 누산하는 시간은 가중치에서 직접 계산하는 시간과 비슷하다. 내보내는 비용도 있다. 논문이 측정한 NPU와 DRAM 사이의 대역폭은 약 50 GB/s이므로 [1], 96 MiB를 내보내는 데만 약 2 ms가 든다. INT24 압축으로 78 MiB까지 줄여도 결론은 같다.

## 4. 다음 실험: 코어 하나에서 FP32 누산 속도 측정

3절의 한계를 넘을 수 있는지 판정하는 실험이다. 전체 선형층을 만들기 전에 이것부터 측정한다.

**계산.** 블록마다 `u = RN(T) · 2^(E − 13)`, `y = RN(u · d + y)`를 순서대로 한다. T는 INT32 부분합, d는 GGUF의 FP16 스케일(유효 11비트), y는 FP32다. RN은 가까운 쪽, 같으면 짝수로 하는 반올림이다. `u · d`는 유효 35비트 이하라서 64비트 정수로 정확하게 표현된다.

**구현 방향(제안이며 아직 구현하지 않았다).** 벡터 MAC은 256개 중 84개가 달랐으므로 정수 명령으로 에뮬레이션한다. y를 정수 가수와 지수로 나눈 채 모든 블록을 처리하고 처음과 끝에서만 FP32로 바꾸면 변환을 줄일 수 있다. 결과가 2⁻¹²⁶ 근처인 경우는 플래그로 표시해 그 타일만 CPU로 다시 계산하면 규칙 R의 경계를 NPU에서 처리하지 않아도 된다.

**판정 기준.** 한 코어가 누산 한 번에 쓸 수 있는 사이클은 다음과 같다.

```
사이클 = 고친 CPU의 층 시간 × 코어 수 × 클록 ÷ (행 × 출력 × 깊이 / 32)
```

이 PC의 값을 넣으면 2.3 ms × 32 × 1.8 GHz ÷ 25.2 M = 약 5.3사이클이다. 512비트 벡터로 16개를 한꺼번에 처리하면 벡터 하나에 약 85사이클이다. 실제 기준은 노트북에서 측정한 CPU 시간으로 다시 계산해야 한다. 이 값은 누산만으로 CPU와 같아지는 지점이다. 정수 곱셈과 데이터 이동이 더해지므로 이득을 보려면 훨씬 작아야 한다.

| 측정 결과 | 다음 단계 |
|---|---|
| 기준의 절반 이하 | 이득이 날 수 있다. 5절로 간다 |
| 절반과 기준 사이 | 속도 이득은 거의 없다. 전력이 목적일 때만 계속한다 |
| 기준 초과 | 지금 계약으로는 NPU 이득이 없다. 출력 비트가 달라지는 NPU 전용 계약을 둘지 따로 정한다 |

비트 검증에는 [`check_cpu_layer.py`](next_stage/check_cpu_layer.py)의 `rule`이 만드는 네 종류(임의 비트, 상쇄, 2⁻¹²⁶ 근처, 반올림 중간값)의 입력을 쓸 수 있다.

## 5. 기준을 통과하면

- `matmul_vectorized_8x8x8_i8_i32`는 행과 열이 16의 배수, 깊이가 8의 배수여야 한다. 활성값 8행 × 자리 2 = 16행, 깊이 32, 출력 32열이면 조건에 맞고, 한 번 호출한 결과가 그대로 계약의 부분합이다.
- 입력은 8×8 블록 배치여야 한다. AMD의 `whole_array` 예제는 이 변환을 DMA로 처리하며, 열을 8로 두면 코어 32개를 쓴다 [3].
- 누산까지 끝낸 FP32 출력만 CPU로 보낸다. 256행 FFN up이면 96 MiB가 아니라 3 MiB다.

## 6. 고친 코드를 쓰는 방법

새 파일만 추가했고 기존 파일은 바꾸지 않았다.

| 파일 | 내용 |
|---|---|
| [`cpu_layer.c`](next_stage/cpu_layer.c) | 벡터 명령으로 작성한 선형층과 누산 |
| [`cpu_layer.py`](next_stage/cpu_layer.py) | `CpuLayer`(`CpuLinear` 대신), `VectorPost`(`ParallelPost` 대신) |
| [`check_cpu_layer.py`](next_stage/check_cpu_layer.py) | 비트와 시간 확인 |
| [`cpu_layer.ps1`](next_stage/cpu_layer.ps1) | 빌드와 실행 |

노트북에서 먼저 실행할 명령이다. 저장소 루트에서 실행하며, `post.dll`과 `cpu_dot.dll`이 이미 빌드되어 있어야 한다.

```powershell
& ./재기/npu/next_stage/cpu_layer.ps1 -Mode build
& ./재기/npu/next_stage/cpu_layer.ps1 -Mode all -Npu -Lengths '16,64,256'
```

결과는 `next_stage/results/cpu-layer-<CPU 이름>.json`에 저장된다. 비트가 하나라도 다르면 중단한다.

호출 방식은 기존 클래스와 같다.

```python
linear = CpuLayer(4)
npu = JoinedPrefill(AdaptiveOutputViewDevice(), finalizer=VectorPost(4), finalizer_executor=ThreadPoolExecutor(1))
```

`CpuLayer`는 가중치를 처음 한 번만 다시 배치하고 그 배열을 읽기 전용으로 바꾼다. 나중에 제자리에서 고치면 이전 값을 조용히 쓰지 않고 오류가 난다.

이 코드를 넣으면 NPU 경로는 조금만 빨라지고 CPU 경로는 크게 빨라져서, NPU가 지금보다 훨씬 뒤처져 보일 것이다. 그것이 실제 차이다.

## 7. 비교할 때 주의할 점

- **요청 전체가 아니라 층 하나의 시간으로 비교한다.** 256토큰에서 CPU만 쓴 기록([`phase-bench.json`](next_stage/results/phase-bench.json)) 126.0초 가운데 52.3초는 선형층이 아닌 NumPy 참조 코드다.
- **스레드 수를 같게 둔다.** 기존 경로처럼 출력 폭에 따라 실제 스레드 수가 달라지지 않는지 확인한다.
- **결과와 소스를 맞춘다.** 저장된 결과가 기록한 소스 해시 가운데 `cached_qwen.py`, `diagnose_transfer.py`, `joined_prefill.py`, `planned_linear.py`, `reuse_device.py`, `runtime.py`, `trace_model.py`는 올라온 파일과 다르다. 최종 비교표도 다른 버전의 `joined_prefill.py`로 측정했다.

## 8. 확인하지 못한 것

- 노트북에서의 시간. 위 수치는 모두 Intel Core i7-14700K의 것이다.
- MSVC 빌드. 이 PC에서는 Clang(`zig cc` 0.16.0)으로 빌드했다. 노트북 CPU의 명령 지원 여부는 실행할 때 검사하고, 없으면 오류를 낸다.
- NPU 실행. `-Npu` 경로는 NPU 자리를 CPU 계산으로 대신해 비트와 코드 흐름만 확인했다.
- 다른 모델과 양자화 형식, 한 행씩 생성할 때의 시간, 전력.

## 출처

1. Taka 외, *Striking the Balance: GEMM Performance Optimization Across Generations of Ryzen AI NPUs*, [arXiv:2512.13282](https://arxiv.org/abs/2512.13282). XDNA2 측정에 Ryzen AI 7 350을 사용했다.
2. AMD MLIR-AIE, [`aie_kernels/linalg/mm_aie2p.h`](https://github.com/Xilinx/mlir-aie/blob/1631e1b04cb22dfe3fb99eb910d6b679863a948c/aie_kernels/linalg/mm_aie2p.h).
3. AMD MLIR-AIE, [`matrix_multiplication/whole_array`](https://github.com/Xilinx/mlir-aie/tree/1631e1b04cb22dfe3fb99eb910d6b679863a948c/programming_examples/basic/matrix_multiplication/whole_array).
