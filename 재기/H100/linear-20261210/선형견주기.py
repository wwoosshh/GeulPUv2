#!/usr/bin/env python3
"""선형층 진단(GeulPUv2 문서/BF16행렬곱.md '선형층 진단')의 L2 — 같은 H100 슬라이스에서 Qwen3-8B 의 선형층 넷(qkv 6,144 × 4,096 ·
o 4,096 × 4,096 · gate+up 24,576 × 4,096 · down 4,096 × 12,288)을 행 512 · 1,024 · 2,048 · 8,192 로:
  cuBLAS — torch 의 F.linear(결정 모드 없이),
  vLLM 결정 모드 — VLLM_BATCH_INVARIANT 가 켜는 행렬곱(vllm-venv 의 batch_invariant 모듈이 aten 의 mm 을 바꾼 Triton 판)을 같은 F.linear 로.
bf16 입력 · bf16 출력(vLLM 의 활성값). CUDA 이벤트 — 데우기 둘 뒤 다섯 번의 중앙값(시험/판BF16.py 와 같다). 모양마다 돈 커널의 이름
(torch.profiler — 못 읽으면 그 까닭). vLLM 이 프롬프트를 몇 토큰씩 나누는지(max_num_batched_tokens 의 기본값)를 정하는 소스 줄과 장치 메모리.
cuBLAS 를 먼저 잰다 — 결정 모드를 켜면 같은 프로세스의 mm 이 바뀐다.

  vllm-venv/bin/python 선형견주기.py <출력.json>
"""
import inspect
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

선형층 = [("qkv", 6144, 4096), ("o", 4096, 4096), ("gate+up", 24576, 4096), ("down", 4096, 12288)]
행들 = (512, 1024, 2048, 8192)
층수, 토큰 = 36, 8192


def 재기(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1) / 1e3)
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


def 판재기(판, 결과, x, ws):
    for M in 행들:
        합 = 0.0
        for (모양, N, K), w in zip(선형층, ws):
            a = x[: M * K].view(M, K)
            fn = (lambda a=a, w=w: F.linear(a, w))
            t = 재기(fn)
            합 += t
            일 = 2 * M * N * K
            커널 = 커널이름(fn)
            결과["재기"].append({"판": 판, "행": M, "모양": 모양, "열": N, "깊이": K, "초": t, "TFLOPS": 일 / t / 1e12, "커널": 커널})
            print(f"{판} 행 {M} {모양}: {t * 1e3:.4f} ms · {일 / t / 1e12:.1f} TFLOPS · {' | '.join(커널)[:220]}", flush=True)
        층일 = 2 * M * sum(N * K for _, N, K in 선형층)
        결과["재기"].append({"판": 판, "행": M, "층 하나 초": 합, "층 하나 TFLOPS": 층일 / 합 / 1e12, "프롬프트 8,192 초": 합 * 층수 * 토큰 / M})
        print(f"{판} 행 {M}: 층 하나 {합 * 1e3:.4f} ms · {층일 / 합 / 1e12:.1f} TFLOPS · 프롬프트 8,192 토큰의 선형층 "
              f"{합 * 층수 * 토큰 / M:.3f} 초", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    출력 = sys.argv[1]
    p = torch.cuda.get_device_properties(0)
    결과 = {"장치": p.name, "SM 수": p.multi_processor_count, "장치 메모리 바이트": p.total_memory, "torch": torch.__version__,
          "CUDA(torch)": torch.version.cuda, "재기": []}
    print(f"{p.name} · SM {p.multi_processor_count} · 메모리 {p.total_memory / 2**30:.1f} GiB · torch {torch.__version__} · CUDA {torch.version.cuda}",
          flush=True)
    g = torch.Generator(device="cuda").manual_seed(1606)
    nx = max(M * K for M in 행들 for _, _, K in 선형층)
    x = torch.randn(nx, generator=g, device="cuda", dtype=torch.float32).to(torch.bfloat16)
    ws = [(torch.randn(N, K, generator=g, device="cuda", dtype=torch.float32) * 0.02).to(torch.bfloat16) for _, N, K in 선형층]
    torch.cuda.synchronize()

    t0 = time.time()
    판재기("cuBLAS", 결과, x, ws)
    print(f"cuBLAS 끝 · {time.time() - t0:.1f} 초", flush=True)

    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    t0 = time.time()
    try:
        import vllm
        결과["vllm"] = vllm.__version__
        try:
            import vllm.model_executor.determinism.batch_invariant as bi
        except ImportError:
            import vllm.model_executor.layers.batch_invariant as bi
        결과["vLLM 모듈"] = bi.__name__
        결과["vLLM 모듈의 이름들"] = sorted(n for n in dir(bi) if not n.startswith("_"))
        켠것 = None
        for n in ("init_batch_invariance", "enable_batch_invariant_mode"):
            f = getattr(bi, n, None)
            if f is None:
                continue
            필수 = [q for q in inspect.signature(f).parameters.values() if q.default is inspect.Parameter.empty
                  and q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD)]
            if 필수:
                결과.setdefault("건너뛴 함수", []).append(f"{n}{inspect.signature(f)}")
                continue
            f()
            켠것 = n
            break
        결과["켠 함수"] = 켠것
        print(f"vllm {vllm.__version__} · {bi.__name__} · 켠 함수 {켠것} · 불러오기 {time.time() - t0:.1f} 초", flush=True)
        if 켠것 is None:
            raise RuntimeError("결정 모드를 켜는 함수를 찾지 못했다: " + ", ".join(결과.get("건너뛴 함수", [])))
        판재기("vLLM 결정 모드", 결과, x, ws)
    except Exception as e:      # noqa: BLE001 — 기록하고 끝낸다
        결과["vLLM 오류"] = f"{type(e).__name__}: {str(e)[:400]}"
        print("vLLM 오류:", 결과["vLLM 오류"], flush=True)
    try:
        import vllm.engine.arg_utils as au
        src = inspect.getsource(au)
        i = src.find("default_max_num_batched_tokens")
        결과["청크 기본값 소스"] = src[max(0, i - 2000): i + 3000] if i >= 0 else None
        for 줄 in (결과["청크 기본값 소스"] or "").splitlines():
            if "max_num_batched_tokens" in 줄 or "GiB" in 줄 or "device_memory" in 줄 or "UsageContext" in 줄:
                print("  소스:", 줄.strip()[:200], flush=True)
    except Exception as e:      # noqa: BLE001
        결과["청크 기본값 소스"] = f"(못 읽음: {type(e).__name__}: {e})"
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("선형견주기 끝", flush=True)


if __name__ == "__main__":
    main()
