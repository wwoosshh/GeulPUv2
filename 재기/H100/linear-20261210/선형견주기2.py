#!/usr/bin/env python3
"""선형층 진단 둘째 재기(ld2 — GeulPUv2 문서/BF16행렬곱.md '선형층 진단')의 견줄 것: vLLM 결정 모드가 서버에서 실제로 쓰는 선형층 길과
split-K 를 끈 cuBLAS.

ld1 의 선형견주기.py 는 F.linear 를 불러 vLLM 의 길을 지나지 않았다 — vLLM 0.32.0 의 결정 모드는 Hopper 에서 aten 의 mm 을 바꾸지 않고
(환경 변수로 cuBLAS 의 split-K 만 끈다), vLLM 의 선형층(UnquantizedLinearMethod.apply)이 linear_batch_invariant → Triton 의
matmul_persistent 를 바로 부른다. 이 스크립트는 새 프로세스에서 torch 로 무엇을 셈하기 전에 결정 모드를 켜고(작업 스크립트가
VLLM_BATCH_INVARIANT=1 을 넣는다)
  vLLM 결정 모드(실제 길) — linear_batch_invariant(x, w), w 는 vLLM 의 가중치처럼 [N, K] 연속. 모양마다 고른 설정(_get_matmul_config)도 적는다
  cuBLAS(split-K 끔) — 같은 프로세스의 F.linear(결정 모드가 넣은 CUBLAS_WORKSPACE_CONFIG · CUBLASLT_WORKSPACE_SIZE 로)
를 Qwen3-8B 의 선형층 넷 × 행 512 · 1,024 · 2,048 · 8,192 로 잰다. bf16 입력 · bf16 출력. CUDA 이벤트 — 데우기 둘 뒤 다섯 번의 중앙값,
한 번씩(ld1 과 같은 방법 — 띄우는 CPU 시간이 들 수 있다)과 20 번 이어 띄운 것 ÷ 20(큐가 차 커널의 시간만) 둘 다. 돈 커널의 이름은
torch.profiler.

  vllm-venv/bin/python 선형견주기2.py <출력.json>
"""
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

선형층 = [("qkv", 6144, 4096), ("o", 4096, 4096), ("gate+up", 24576, 4096), ("down", 4096, 12288)]
행들 = (512, 1024, 2048, 8192)
층수, 토큰 = 36, 8192
기본설정 = {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}   # matmul_persistent 의 bf16


def 재기(fn, n=1):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) / 1e3 / n)
    return sorted(ts)[2]


def 커널이름(fn):
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            fn()
            torch.cuda.synchronize()
        return sorted({e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA})
    except Exception as e:      # noqa: BLE001 — 기록만 한다
        return [f"(못 읽음: {type(e).__name__}: {str(e)[:160]})"]


def 판재기(판, 결과, x, ws, 만들기, 설정=None):
    for M in 행들:
        합, 합20 = 0.0, 0.0
        for (모양, N, K), w in zip(선형층, ws):
            a = x[: M * K].view(M, K)
            fn = 만들기(a, w)
            t = 재기(fn)
            t20 = 재기(fn, 20)
            합 += t
            합20 += t20
            일 = 2 * M * N * K
            커널 = 커널이름(fn)
            줄 = {"판": 판, "행": M, "모양": 모양, "열": N, "깊이": K, "초": t, "TFLOPS": 일 / t / 1e12,
                 "초(이어 20)": t20, "TFLOPS(이어 20)": 일 / t20 / 1e12, "커널": 커널}
            if 설정 is not None:
                줄["설정"] = 설정(M, N, K)
            결과["재기"].append(줄)
            print(f"{판} 행 {M} {모양}: {t * 1e3:.4f} ms · {일 / t / 1e12:.1f} TFLOPS · 이어 20: {t20 * 1e3:.4f} ms · "
                  f"{일 / t20 / 1e12:.1f} TFLOPS · {' | '.join(커널)[:160]}" + (f" · {줄['설정']}" if 설정 is not None else ""), flush=True)
        층일 = 2 * M * sum(N * K for _, N, K in 선형층)
        결과["재기"].append({"판": 판, "행": M, "층 하나 초": 합, "층 하나 TFLOPS": 층일 / 합 / 1e12, "프롬프트 8,192 초": 합 * 층수 * 토큰 / M,
                           "층 하나 초(이어 20)": 합20, "층 하나 TFLOPS(이어 20)": 층일 / 합20 / 1e12,
                           "프롬프트 8,192 초(이어 20)": 합20 * 층수 * 토큰 / M})
        print(f"{판} 행 {M}: 층 하나 {합 * 1e3:.4f} ms · {층일 / 합 / 1e12:.1f} TFLOPS · 프롬프트 8,192 의 선형층 {합 * 층수 * 토큰 / M:.3f} 초 · "
              f"이어 20: {합20 * 1e3:.4f} ms · {층일 / 합20 / 1e12:.1f} TFLOPS · {합20 * 층수 * 토큰 / M:.3f} 초", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    출력 = sys.argv[1]
    if os.environ.get("VLLM_BATCH_INVARIANT") != "1":
        sys.exit("VLLM_BATCH_INVARIANT=1 로 띄운다(작업 스크립트)")
    t0 = time.time()
    import vllm
    import vllm.model_executor.determinism.batch_invariant as bi
    from vllm.model_executor.determinism.batch_invariant_configs import _get_matmul_config
    bi.init_batch_invariance()                  # torch 로 무엇을 셈하기 전에 — cuBLAS 의 환경 변수가 처음 쓸 때 읽힌다
    p = torch.cuda.get_device_properties(0)
    결과 = {"장치": p.name, "SM 수": p.multi_processor_count, "torch": torch.__version__, "CUDA(torch)": torch.version.cuda,
          "vllm": vllm.__version__, "불러오기 초": round(time.time() - t0, 1),
          "환경": {k: os.environ.get(k) for k in ("VLLM_BATCH_INVARIANT", "CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE")},
          "재기": []}
    print(f"{p.name} · SM {p.multi_processor_count} · torch {torch.__version__} · vllm {vllm.__version__} · 환경 {결과['환경']}", flush=True)
    g = torch.Generator(device="cuda").manual_seed(1606)
    nx = max(M * K for M in 행들 for _, _, K in 선형층)
    x = torch.randn(nx, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    ws = [(torch.randn(N, K, generator=g, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16) for _, N, K in 선형층]
    torch.cuda.synchronize()

    t0 = time.time()
    try:
        판재기("vLLM 결정 모드(실제 길)", 결과, x, ws, lambda a, w: (lambda: bi.linear_batch_invariant(a, w)),
             lambda M, N, K: _get_matmul_config(M, N, K, torch.bfloat16, dict(기본설정)))
    except Exception as e:      # noqa: BLE001 — 기록하고 다음으로
        결과["vLLM 오류"] = f"{type(e).__name__}: {str(e)[:400]}"
        print("vLLM 오류:", 결과["vLLM 오류"], flush=True)
    print(f"vLLM 결정 모드 끝 · {time.time() - t0:.1f} 초", flush=True)
    t0 = time.time()
    판재기("cuBLAS(split-K 끔)", 결과, x, ws, lambda a, w: (lambda: F.linear(a, w)))
    print(f"cuBLAS(split-K 끔) 끝 · {time.time() - t0:.1f} 초", flush=True)
    with open(출력, "w", encoding="utf-8", newline="\n") as f:
        json.dump(결과, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("선형견주기2 끝", flush=True)


if __name__ == "__main__":
    main()
