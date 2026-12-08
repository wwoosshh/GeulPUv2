#!/usr/bin/env python3
"""GeulPUv2 BF16 행렬곱 B2-1 — 계약 1.4(BF16 텐서 코어)의 타일 판(커널생성 … W16 … --빠른 --BF16 — 커널/생성BF16.gl)을 CPU 참조
(계약/정수계약.행렬곱BF16)와 비트까지, 그리고 Qwen3-8B 의 선형층 모양에서 판마다의 속도(문서/BF16행렬곱.md 'B2-1 — 판단 기준').

  python3 시험/판BF16.py <ptx> <출력.json> [--계열 H|A] [--비트만] [--속도만]

<ptx>: 커널생성 qwen3큰 W16 4096 32 8 12288 151936 <출력.gl> --빠른 --BF16 의 모듈. 시험할 타일 판만 떼어 불러 JIT 시간을 던다.
계열: 장치의 MMA 계열(계약 1.4 의 3) — 기본은 장치의 계산 능력에서(9.x 이상 H, 8.x A).
비트: 판 11 × 끝손질 "" · _잔차, 모양(행 · 열 · 깊이) (1, 1000, 4096) · (7, 4096, 12288) · (100, 1000, 4096) · (512, 1000, 4096) — 활성값 · 가중치는
  무작위 bf16(지수 ±40 · 0 · −0 · 비정규수), 치우침 · 잔차는 무작위 fp32. 참값은 _잔차 면 더(잔차, 행렬곱BF16(…)).
속도: Qwen3-8B 의 선형층 넷(qkv 6,144 × 4,096 · o 4,096 × 4,096 _잔차 · gate+up 24,576 × 4,096 · down 4,096 × 12,288 _잔차)을 행 512 · 2,048 로,
  판마다 CUDA 이벤트(데우기 둘 뒤 다섯 번의 중앙값). 모양마다 가장 빠른 판, 층 하나의 일 ÷ 그 시간들의 합.
마지막 줄 "비트 … · 모두 0: True|False".
"""
import ctypes
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "계약"))
sys.path.insert(0, HERE)
import 쿠다드라이버 as G          # noqa: E402
import 시험장치               # noqa: E402
import 정수계약 as C        # noqa: E402

f32 = np.float32
u64, i64 = G.c_u64, G.c_i64
# 판 표(생성타일.gl 의 판표준비 — 이름 · WM · WN · MT · NT). BF16 의 블록은 행 16 · MT · WM × 실제 열 8 · NT · WN
판들 = [("정수타일선형", 2, 2, 2, 8), ("정수좁은타일선형", 2, 2, 2, 4), ("정수작은타일선형", 2, 2, 1, 4), ("정수아주작은타일선형", 2, 2, 1, 2),
       ("정수넓은타일선형", 2, 4, 2, 8), ("정수긴타일선형", 1, 4, 2, 8), ("정수긴4타일선형", 1, 4, 2, 8), ("정수긴2타일선형", 1, 4, 2, 8),
       ("정수깊은타일선형", 1, 4, 4, 4), ("정수깊은넓은타일선형", 2, 2, 4, 4), ("정수세판타일선형", 2, 2, 2, 8)]


def 떼기(ptx, 이름들):
    """PTX 모듈의 머리(첫 진입 함수 앞)와 고른 커널의 진입 함수만(시험/SASS_WSL.py 의 떼기 와 같은 꼴)."""
    글 = ptx.decode("ascii")
    조각 = re.split(r"(?m)^(?=\.visible \.entry )", 글)
    기호들 = {"_G" + n.encode("utf-8").hex() for n in 이름들}
    고른 = [f for f in 조각[1:] if re.match(r"\.visible \.entry (\S+)\(", f).group(1) in 기호들]
    assert len(고른) == len(기호들), (len(고른), len(기호들))
    return (조각[0] + "".join(고른)).encode("ascii")


def bf16무작위(r, 모양, 넓이=40):
    """bf16 비트 — 지수 127 ± 넓이, 0 · −0 6 %, 비정규수 6 %."""
    n = int(np.prod(모양))
    부호 = r.integers(0, 2, n).astype(np.uint32) << 15
    v = 부호 | ((127 + r.integers(-넓이, 넓이 + 1, n)).astype(np.uint32) << 7) | r.integers(0, 128, n).astype(np.uint32)
    k = r.random(n)
    v = np.where(k < 0.06, 부호, v)
    v = np.where((k >= 0.06) & (k < 0.12), 부호 | r.integers(1, 128, n).astype(np.uint32), v)
    return v.astype(np.uint16).reshape(모양)


def 다른칸(a, b):
    return int(np.count_nonzero(np.asarray(a, f32).view(np.int32) != np.asarray(b, f32).view(np.int32)))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ptx, 출력 = sys.argv[1:3]
    비트만, 속도만 = "--비트만" in sys.argv, "--속도만" in sys.argv
    dr = 시험장치.드라이버()
    cu = dr.cu
    d = ctypes.c_int()
    dr.확인(cu.cuCtxGetDevice(ctypes.byref(d)))
    cc = ctypes.c_int()
    dr.확인(cu.cuDeviceGetAttribute(ctypes.byref(cc), 75, d))
    계열 = sys.argv[sys.argv.index("--계열") + 1] if "--계열" in sys.argv else ("H" if cc.value >= 9 else "A")
    이름들 = [판 + 끝 + "_W16" for 판, *_ in 판들 for 끝 in ("", "_잔차")]
    t0 = time.time()
    mod = dr.모듈(떼기(open(ptx, "rb").read(), 이름들))
    결과 = {"계산 능력 주": cc.value, "계열": 계열, "모듈 불러오기 초": round(time.time() - t0, 1), "비트": [], "속도": []}
    print(f"계산 능력 {cc.value}.x · 계열 {계열} · 모듈 {결과['모듈 불러오기 초']} 초", flush=True)
    fn = {}

    def 띄우기(이름, grid, block, params):
        if 이름 not in fn:
            fn[이름] = dr.함수(mod, 이름)
        ps = [u64(p) if 참조 else i64(p) for 참조, p in params]
        args = (ctypes.c_void_p * len(ps))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in ps])
        rr = cu.cuLaunchKernel(fn[이름], grid[0], grid[1], 1, block, 1, 1, 0, None, args, None)
        assert rr == 0, (이름, rr)

    def up(a):
        a = np.ascontiguousarray(a)
        p = dr.할당(a.nbytes)
        dr.올리기(p, a)
        return p

    def 메모리놓기():
        """이 시험이 잡은 메모리만 돌려준다(dr.놓기 는 모듈까지 내린다)."""
        dr.맞추기()
        for p in dr.할당들:
            dr.확인(cu.cuMemFree_v2(u64(p)))
        dr.할당들 = []

    def 띄움(판, 끝, M, N, K, p자, p값, p치, p출):
        _, WM, WN, MT, NT = next(x for x in 판들 if x[0] == 판)
        BM, BN, T = 16 * MT * WM, 8 * NT * WN, 32 * WM * WN
        grid = ((M + BM - 1) // BM, (N + BN - 1) // BN)
        앞 = [(1, p자), (1, p자), (1, p값), (1, p값), (1, p치)]          # 정보 · 척도 자리에는 쓰지 않는 아무 주소
        뒤 = [(0, M), (0, K), (0, N), (0, 0), (0, 0), (0, 0), (0, N)]
        if 끝 == "_잔차":
            띄우기(판 + 끝 + "_W16", grid, T, 앞 + [(1, p출), (1, p출)] + 뒤)
        else:
            띄우기(판 + 끝 + "_W16", grid, T, 앞 + [(1, p출)] + 뒤)

    r = np.random.default_rng(1601)
    모두0 = True
    if not 속도만:
        for M, N, K in ((1, 1000, 4096), (7, 4096, 12288), (100, 1000, 4096), (512, 1000, 4096)):
            xb = bf16무작위(r, (M, K))
            wb = bf16무작위(r, (N, K))
            치 = (r.standard_normal(N) * 0.1).astype(f32)
            잔 = (r.standard_normal((M, N)) * 3.0).astype(f32)
            t1 = time.time()
            y = C.행렬곱BF16(C.bf16값(xb).astype(f32), wb, 치, 계열)
            참 = {"": y, "_잔차": C.더(잔, y)}
            참초 = round(time.time() - t1, 1)
            p자, p값, p치 = up(xb), up(wb), up(치)
            p출 = dr.할당(M * N * 4)
            for 판, *_ in 판들:
                for 끝 in ("", "_잔차"):
                    if 끝 == "_잔차":
                        dr.올리기(p출, 잔)
                    띄움(판, 끝, M, N, K, p자, p값, p치, p출)
                    dr.맞추기()
                    글 = dr.내리기(p출, np.empty((M, N), f32))
                    n = 다른칸(글, 참[끝])
                    모두0 = 모두0 and n == 0
                    결과["비트"].append({"판": 판 + 끝 + "_W16", "행": M, "열": N, "깊이": K, "다른 칸": n})
                    if n:
                        i = np.argwhere(np.asarray(글, f32).view(np.int32) != np.asarray(참[끝], f32).view(np.int32))[0]
                        print(f"다름! {판}{끝} ({M}, {N}, {K}) {n} 칸 — 첫 ({int(i[0])}, {int(i[1])}) GPU {글[tuple(i)]!r} 참 {참[끝][tuple(i)]!r}", flush=True)
            print(f"비트 ({M}, {N}, {K}): 판 22 · 다른 칸 합 {sum(x['다른 칸'] for x in 결과['비트'][-22:])} · CPU 참조 {참초} 초", flush=True)
            메모리놓기()
    if not 비트만:
        ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
        dr.확인(cu.cuEventCreate(ctypes.byref(ev0), 0))
        dr.확인(cu.cuEventCreate(ctypes.byref(ev1), 0))
        모양들 = [("qkv", 6144, 4096, ""), ("o", 4096, 4096, "_잔차"), ("gate+up", 24576, 4096, ""), ("down", 4096, 12288, "_잔차")]
        for M in (512, 2048):
            합초, 합일 = 0.0, 0
            for 이름, N, K, 끝 in 모양들:
                xb = bf16무작위(r, (M, K), 3)
                wb = bf16무작위(r, (N, K), 3)
                p자, p값, p치 = up(xb), up(wb), up(np.zeros(N, f32))
                p출 = dr.할당(M * N * 4)
                판초 = {}
                for 판, *_ in 판들:
                    for _ in range(2):
                        띄움(판, 끝, M, N, K, p자, p값, p치, p출)
                    dr.맞추기()
                    ts = []
                    for _ in range(5):
                        dr.확인(cu.cuEventRecord(ev0, None))
                        띄움(판, 끝, M, N, K, p자, p값, p치, p출)
                        dr.확인(cu.cuEventRecord(ev1, None))
                        dr.확인(cu.cuEventSynchronize(ev1))
                        ms = ctypes.c_float()
                        dr.확인(cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1))
                        ts.append(ms.value)
                    판초[판] = sorted(ts)[2] / 1000.0
                best = min(판초, key=판초.get)
                일 = 2 * M * N * K
                합초 += 판초[best]
                합일 += 일
                결과["속도"].append({"행": M, "모양": 이름, "열": N, "깊이": K, "끝손질": 끝, "가장 빠른 판": best,
                                   "TFLOPS": 일 / 판초[best] / 1e12, "판마다 TFLOPS": {k: 일 / v / 1e12 for k, v in 판초.items()}})
                print(f"속도 행 {M} {이름}: {best} {일 / 판초[best] / 1e12:.1f} TFLOPS", flush=True)
                메모리놓기()
            결과["속도"].append({"행": M, "층 하나(넷의 합)": 합일 / 합초 / 1e12})
            print(f"속도 행 {M}: 층 하나 {합일 / 합초 / 1e12:.1f} TFLOPS", flush=True)
    결과["모두 0"] = 모두0
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"비트 {len(결과['비트'])} 경우 · 모두 0: {모두0}", flush=True)


if __name__ == "__main__":
    main()
