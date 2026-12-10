#!/usr/bin/env python3
"""GeulPUv2 BF16 행렬곱 B2-1 — 계약 1.4(BF16 텐서 코어)의 타일 판(커널생성 … W16 … --빠른 --BF16 — 커널/생성BF16.gl)을 CPU 참조
(계약/정수계약.행렬곱BF16)와 비트까지, 그리고 Qwen3-8B 의 선형층 모양에서 판마다의 속도(문서/BF16행렬곱.md 'B2-1 — 판단 기준').
B2-2(--B22): 같은 모듈의 쓰는 쪽 · 어텐션 병합 · 한 행 판('B2-2 — 판단 기준') — 아래 B22 의 설명.
B3-1(--B31): … --빠른 --BF16 --wgmma 의 모듈(대상 sm_90a — Hopper)에서 wgmma 타일 판 둘('B3-1 — 판단 기준') — 아래 B31 의 설명.

B3-1 의 느린 까닭(--B31진단): 같은 모듈의 wgmma 판을 글자로 바꾼 판들(울타리 · 올리기 · wgmma · 기다림을 뺀 것)의 시간 — 아래 B31진단 의 설명.
선형층 진단(--선형진단): 같은 모듈의 wgmma 판 둘(그대로)의 시간 — 행마다 · 깊이마다(문서/BF16행렬곱.md '선형층 진단') — 아래 선형진단 의 설명.

  python3 시험/판BF16.py <ptx> <출력.json> [--계열 H|A] [--비트만] [--속도만] [--B22 | --B31 | --B31진단 | --선형진단]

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
    머리 = 조각[0] + "".join(re.findall(r"(?m)^\.extern \.shared[^\n]*\n", 글))     # B3 — PTX 원문의 동적 공유 메모리(모듈 범위)
    return (머리 + "".join(고른)).encode("ascii")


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


# ── B2-2 — 쓰는 쪽 · 어텐션 병합 · 한 행 판 ────────────────────────────────────────────────────────────────────────────────────────
D, 머리수, HD = 4096, 32, 128          # qwen3큰 4096 32 8 12288 151936 의 모듈 — 너비 · 머리 수 · 헤드(실머리 = 큰머리)
질의폭 = 머리수 * HD
SH = HD + 4                            # 조각 · 묶음 상태 [M, L, 빈 둘, O 128]
B22판들 = ["정수로", "RMS정규화정수줄", "RMS정규화정수줄펼침", "SwiGLU정수로_W16", "정수조각접기", "정수조각접기짧은", "정수조각접기넓",
          "정수묶음접기", "정수묶음접기짧은", "정수줄하나_W16", "정수줄하나_잔차_W16", "정수줄하나_SwiGLU정수_W16"]


def f32무작위(r, n, 넓이=30):
    """fp32 비트 — 지수 127 ± 넓이 · 아무 가수. 그 가운데 bf16 반올림의 경계(아래 16 비트 0x8000 · 0x7FFF · 0x8001) 15 %, 비정규수 3 %,
    0 · −0 3 %, 가장 큰 유한수 근처(무한으로 올림) 0.5 %, 무한 0.5 %. NaN 은 없다(계약 1.4 의 1 — 받지 않는다)."""
    부호 = r.integers(0, 2, n).astype(np.uint32) << np.uint32(31)
    v = 부호 | ((127 + r.integers(-넓이, 넓이 + 1, n)).astype(np.uint32) << np.uint32(23)) | r.integers(0, 1 << 23, n).astype(np.uint32)
    k = r.random(n)
    경계 = np.array([0x8000, 0x7FFF, 0x8001], np.uint32)[r.integers(0, 3, n)]
    v = np.where(k < 0.15, (v & np.uint32(0xFFFF0000)) | 경계, v)
    v = np.where((k >= 0.15) & (k < 0.18), 부호 | r.integers(1, 1 << 23, n).astype(np.uint32), v)
    v = np.where((k >= 0.18) & (k < 0.21), 부호, v)
    v = np.where((k >= 0.21) & (k < 0.215), 부호 | (np.uint32(0x7F7FFFFF) - r.integers(0, 1 << 16, n).astype(np.uint32)), v)
    v = np.where((k >= 0.215) & (k < 0.22), 부호 | np.uint32(0x7F800000), v)
    return v.astype(np.uint32).view(f32)


def 가르기(y):
    """gate · up 의 실수 출력 [행][2F]([gate 32 | up 32] 64 열씩) → g · u [행][F]"""
    M, N = y.shape
    b = np.asarray(y, f32).reshape(M, N // 64, 2, 32)
    return np.ascontiguousarray(b[:, :, 0, :].reshape(M, N // 2)), np.ascontiguousarray(b[:, :, 1, :].reshape(M, N // 2))


def 상태들(r, 모양):
    """조각 · 묶음 상태 [..][SH] — M ∈ [−8, 8], L ∈ [1, 64], 빈 둘은 0, O ~ N(0, 1) · 0.3 L"""
    s = np.zeros(tuple(모양) + (SH,), f32)
    s[..., 0] = r.uniform(-8, 8, 모양)
    s[..., 1] = r.uniform(1, 64, 모양)
    s[..., 4:] = r.standard_normal(tuple(모양) + (HD,)) * s[..., 1:2] * 0.3
    return s


def 다른16(a, b):
    return int(np.count_nonzero(np.asarray(a, np.uint16) != np.asarray(b, np.uint16)))


def B22(dr, 띄우기, 띄움, up, 메모리놓기, 계열, 결과, r):
    """1. 쓰는 쪽: 정수로(입력 그대로) · RMS정규화정수줄 · RMS정규화정수줄펼침(정수계약.rms정규화) · SwiGLU정수로_W16(정수계약.swiglu)의 bf16
       [행][깊이] = 정수계약.BF16로(CPU 참조의 fp32).
    2. 병합: 정수조각접기 · 정수조각접기넓(생성 — 실수 출력 판은 정수조각접기짧은) · 정수묶음접기(프롬프트 — 정수묶음접기짧은)의 bf16
       [행][질의폭] = BF16로(같은 상태에서 실수 출력 판의 x).
    3. 한 행 판: 정수줄하나_W16 · _잔차 = CPU 참조(행렬곱BF16 · 더) = 타일 판(행 하나 — 정수작은타일선형), _SwiGLU정수 = BF16로(swiglu(가르기(
       행렬곱BF16))) = 타일 판 "" 뒤 SwiGLU정수로_W16. 출력 버퍼는 먼저 NaN 꼴(0xFFFF…)로 채운다(쓰지 않은 칸이 드러나게).
    4. 속도(기록): Qwen3-8B 의 생성 걸음 모양(행 하나)에서 한 행 판과 타일 판(행 하나 — 가장 빠른 판, gate · up 은 SwiGLU정수로_W16 까지)."""
    모두0 = True

    def 기록(무엇, n, **더):
        nonlocal 모두0
        모두0 = 모두0 and n == 0
        결과["비트"].append({"시험": 무엇, "다른 칸": n, **더})
        print(f"  {무엇} {더}: 다른 칸 {n}", flush=True)

    def 채움16(n):
        p = dr.할당(n * 2)
        dr.올리기(p, np.full(n, 0xFFFF, np.uint16))
        return p

    def 채움32(n):
        p = dr.할당(n * 4)
        dr.올리기(p, np.full(n, 0xFFFFFFFF, np.uint32))
        return p

    # 1. 쓰는 쪽
    for M, K in ((3, 4096), (2, 12288), (5, 160)):
        x = f32무작위(r, M * K).reshape(M, K)
        p입, p자 = up(x), 채움16(M * K)
        띄우기("정수로", ((K // 32 + 31) // 32, M), 256, [(1, p입), (1, p자), (1, p자), (0, M), (0, K)])
        dr.맞추기()
        기록("정수로", 다른16(dr.내리기(p자, np.empty((M, K), np.uint16)), C.BF16로(x)), 행=M, 깊이=K)
        메모리놓기()
    눈금 = np.array([1e-3, 0.1, 1.0, 10.0, 300.0, 1e-20], f32)
    for 이름 in ("RMS정규화정수줄", "RMS정규화정수줄펼침"):
        M = len(눈금)
        x = (r.standard_normal((M, D)) * 눈금[:, None]).astype(f32)
        w = (1 + 0.3 * r.standard_normal(D)).astype(f32)
        p입, p감, p자 = up(x), up(w), 채움16(M * D)
        띄우기(이름, (M, 1), 256, [(1, p입), (1, p감), (1, p자), (1, p자), (0, M)])
        dr.맞추기()
        기록(이름, 다른16(dr.내리기(p자, np.empty((M, D), np.uint16)), C.BF16로(C.rms정규화(x, w))), 행=M, 너비=D)
        메모리놓기()
    for M, F in ((3, 12288), (2, 1056)):
        x = (r.standard_normal((M, 2 * F)) * 4).astype(f32)
        x[:, ::7] *= 20                                             # 큰 음수(적힌지수의 끝 — 0) · 큰 양수
        p입, p자 = up(x), 채움16(M * F)
        띄우기("SwiGLU정수로_W16", ((F // 32 + 31) // 32, M), 256, [(1, p입), (1, p자), (1, p자), (0, M), (0, F)])
        dr.맞추기()
        g, u = 가르기(x)
        기록("SwiGLU정수로_W16", 다른16(dr.내리기(p자, np.empty((M, F), np.uint16)), C.BF16로(C.swiglu(g, u))), 행=M, 깊이=F)
        메모리놓기()
    # 2. 병합 — 행 넷(묶음안행수 4 — 행마다 위치가 하나씩 뒤)
    행수 = 4
    for 이름, 짧은, T, 칸, 경우들 in (("정수조각접기", "정수조각접기짧은", 128, 64, ((100, 4096), (5000, 8192), (30000, 32768))),
                                  ("정수조각접기넓", "정수조각접기짧은", 1024, 64, ((100, 4096), (5000, 8192), (30000, 32768))),
                                  ("정수묶음접기", "정수묶음접기짧은", 128, 1024, ((3000, 8192), (100000, 131072)))):
        for P, ML in 경우들:
            s = 상태들(r, (행수, 머리수, (ML + 칸 - 1) // 칸))
            p상, p자, p짧 = up(s), 채움16(행수 * 질의폭), 채움32(행수 * 질의폭)
            뒤 = [(0, 행수), (0, 4), (0, P), (0, ML)]
            띄우기(짧은, (머리수, 행수), 128, [(1, p상), (1, p짧)] + 뒤)
            띄우기(이름, (머리수, 행수), T, [(1, p상), (1, p자), (1, p자)] + 뒤)
            dr.맞추기()
            x = dr.내리기(p짧, np.empty((행수, 질의폭), f32))
            유한 = bool(np.isfinite(x).all())
            n = 다른16(dr.내리기(p자, np.empty((행수, 질의폭), np.uint16)), C.BF16로(x)) if 유한 else -1
            기록(이름, n, 위치시작=P, 최대길이=ML, 실수출력유한=유한)
            메모리놓기()
    # 3. 한 행 판
    타일 = "정수작은타일선형"
    for N, K in ((1000, 4096), (4096, 4192), (40, 12288)):
        xb, wb = bf16무작위(r, (1, K)), bf16무작위(r, (N, K))
        치 = (r.standard_normal(N) * 0.1).astype(f32)
        잔 = (r.standard_normal(N) * 3.0).astype(f32)
        y = C.행렬곱BF16(C.bf16값(xb).astype(f32), wb, 치, 계열)[0]
        p자, p값, p치 = up(xb), up(wb), up(치)
        for 끝 in ("", "_잔차"):
            참 = C.더(잔, y) if 끝 else y
            p줄, p타 = 채움32(N), 채움32(N)
            if 끝:
                dr.올리기(p줄, 잔)
                dr.올리기(p타, 잔)
            출 = [(1, p줄), (1, p줄)] if 끝 else [(1, p줄)]
            띄우기("정수줄하나" + 끝 + "_W16", ((N + 31) // 32, 1), 128, [(1, p자), (1, p자), (1, p값), (1, p값), (1, p치)] + 출 + [(0, 1), (0, K), (0, N)])
            띄움(타일, 끝, 1, N, K, p자, p값, p치, p타)
            dr.맞추기()
            줄 = dr.내리기(p줄, np.empty(N, f32))
            타 = dr.내리기(p타, np.empty(N, f32))
            기록("정수줄하나" + 끝 + "_W16 = CPU 참조", 다른칸(줄, 참), 열=N, 깊이=K)
            기록("정수줄하나" + 끝 + "_W16 = 타일 판", 다른칸(줄, 타), 열=N, 깊이=K)
        메모리놓기()
    for F, K in ((1024, 4128), (6144, 4096)):
        N = 2 * F
        xb, wb = bf16무작위(r, (1, K)), bf16무작위(r, (N, K))
        치 = (r.standard_normal(N) * 0.1).astype(f32)
        y = C.행렬곱BF16(C.bf16값(xb).astype(f32), wb, 치, 계열)
        g, u = 가르기(y)
        참 = C.BF16로(C.swiglu(g, u))[0]
        p자, p값, p치 = up(xb), up(wb), up(치)
        p다, p다2, p타 = 채움16(F), 채움16(F), 채움32(N)
        띄우기("정수줄하나_SwiGLU정수_W16", ((N + 63) // 64, 1), 128, [(1, p자), (1, p자), (1, p값), (1, p값), (1, p치), (1, p다), (1, p다), (0, 1), (0, K), (0, N)])
        띄움(타일, "", 1, N, K, p자, p값, p치, p타)
        띄우기("SwiGLU정수로_W16", ((F // 32 + 31) // 32, 1), 256, [(1, p타), (1, p다2), (1, p다2), (0, 1), (0, F)])
        dr.맞추기()
        줄 = dr.내리기(p다, np.empty(F, np.uint16))
        기록("정수줄하나_SwiGLU정수_W16 = CPU 참조", 다른16(줄, 참), 열=N, 깊이=K)
        기록("정수줄하나_SwiGLU정수_W16 = 타일 판 + SwiGLU정수로_W16", 다른16(줄, dr.내리기(p다2, np.empty(F, np.uint16))), 열=N, 깊이=K)
        메모리놓기()
    return 모두0


def B22속도(dr, cu, 띄우기, 띄움, up, 메모리놓기, 결과, r):
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    dr.확인(cu.cuEventCreate(ctypes.byref(ev0), 0))
    dr.확인(cu.cuEventCreate(ctypes.byref(ev1), 0))

    def 재기(일):
        for _ in range(3):
            일()
        dr.맞추기()
        ts = []
        for _ in range(21):
            dr.확인(cu.cuEventRecord(ev0, None))
            일()
            dr.확인(cu.cuEventRecord(ev1, None))
            dr.확인(cu.cuEventSynchronize(ev1))
            ms = ctypes.c_float()
            dr.확인(cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1))
            ts.append(ms.value)
        return sorted(ts)[10] / 1000.0

    for 이름, N, K, 끝 in (("qkv", 6144, 4096, ""), ("o", 4096, 4096, "_잔차"), ("gate+up", 24576, 4096, "_SwiGLU정수"), ("down", 4096, 12288, "_잔차")):
        xb, wb = bf16무작위(r, (1, K), 3), bf16무작위(r, (N, K), 3)
        p자, p값, p치 = up(xb), up(wb), up(np.zeros(N, f32))
        p출, p다 = dr.할당(N * 4), dr.할당(N * 2)
        W = 64 if 끝 == "_SwiGLU정수" else 32
        출 = {"": [(1, p출)], "_잔차": [(1, p출), (1, p출)], "_SwiGLU정수": [(1, p다), (1, p다)]}[끝]
        줄초 = 재기(lambda: 띄우기("정수줄하나" + 끝 + "_W16", ((N + W - 1) // W, 1), 128,
                                 [(1, p자), (1, p자), (1, p값), (1, p값), (1, p치)] + 출 + [(0, 1), (0, K), (0, N)]))
        타일초 = {}
        for 판, *_ in 판들:
            if 끝 == "_SwiGLU정수":
                def 일(판=판):
                    띄움(판, "", 1, N, K, p자, p값, p치, p출)
                    띄우기("SwiGLU정수로_W16", ((N // 64 + 31) // 32, 1), 256, [(1, p출), (1, p다), (1, p다), (0, 1), (0, N // 2)])
            else:
                def 일(판=판):
                    띄움(판, 끝, 1, N, K, p자, p값, p치, p출)
            타일초[판] = 재기(일)
        best = min(타일초, key=타일초.get)
        바이트 = 2 * N * K
        결과["속도"].append({"모양": 이름, "열": N, "깊이": K, "끝손질": 끝, "한 행 판 μs": 줄초 * 1e6, "한 행 판 GB/s": 바이트 / 줄초 / 1e9,
                           "가장 빠른 타일 판": best, "타일 판 μs": 타일초[best] * 1e6, "타일 판 GB/s": 바이트 / 타일초[best] / 1e9})
        print(f"속도 행 하나 {이름}: 한 행 판 {줄초 * 1e6:.1f} μs ({바이트 / 줄초 / 1e9:.0f} GB/s) · 타일 판 {best} {타일초[best] * 1e6:.1f} μs", flush=True)
        메모리놓기()


# ── B3-1 — Hopper 의 wgmma 타일 판(문서/BF16행렬곱.md 'B3-1 — 판단 기준') ─────────────────────────────────────────────────────────
WG판들 = ["wgmma타일선형_W16", "wgmma타일선형_잔차_W16"]
WG_BM, WG_BN, WG_T, WG공유 = 128, 256, 256, 196608      # 타일 행 128 × 열 256, 워프그룹 둘, 동적 공유 메모리(단 넷 × 48 KB)
B31모양 = ((1, 1000, 4096), (7, 4096, 12288), (100, 1000, 4096), (512, 1000, 4096))      # B2-1 의 비트 모양 — 깊이는 64 의 배수
선형층 = [("qkv", 6144, 4096, ""), ("o", 4096, 4096, "_잔차"), ("gate+up", 24576, 4096, ""), ("down", 4096, 12288, "_잔차")]


def B31(dr, cu, 띄우기, 띄움, up, 메모리놓기, 계열, 결과, r, 비트만, 속도만):
    """비트: wgmma 판 둘 × B31모양 — CPU 참조(정수계약.행렬곱BF16, _잔차 는 더(잔차, …)), 그리고 같은 입력의 mma.sync 판(정수깊은넓은타일선형).
    속도: 선형층 넷 × 행 512 · 2,048 — wgmma 판과 mma.sync 판 11 개(모양마다 가장 빠른 것), CUDA 이벤트(데우기 둘 뒤 다섯 번의 중앙값)."""
    def 띄움wg(끝, M, N, K, p자, p값, p치, p출):
        grid = ((M + WG_BM - 1) // WG_BM, (N + WG_BN - 1) // WG_BN)
        앞 = [(1, p자), (1, p자), (1, p값), (1, p값), (1, p치)]          # 정보 · 척도 자리에는 쓰지 않는 아무 주소
        뒤 = [(0, M), (0, K), (0, N), (0, 0), (0, 0), (0, 0), (0, N)]
        가운데 = [(1, p출), (1, p출)] if 끝 == "_잔차" else [(1, p출)]
        띄우기("wgmma타일선형" + 끝 + "_W16", grid, WG_T, 앞 + 가운데 + 뒤, WG공유)

    모두0 = True
    if not 속도만:
        for M, N, K in B31모양:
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
            for 끝 in ("", "_잔차"):
                if 끝 == "_잔차":
                    dr.올리기(p출, 잔)
                띄움wg(끝, M, N, K, p자, p값, p치, p출)
                dr.맞추기()
                글 = dr.내리기(p출, np.empty((M, N), f32))
                if 끝 == "_잔차":
                    dr.올리기(p출, 잔)
                띄움("정수깊은넓은타일선형", 끝, M, N, K, p자, p값, p치, p출)
                dr.맞추기()
                글2 = dr.내리기(p출, np.empty((M, N), f32))
                n, n2 = 다른칸(글, 참[끝]), 다른칸(글, 글2)
                모두0 = 모두0 and n == 0 and n2 == 0
                결과["비트"].append({"판": "wgmma타일선형" + 끝 + "_W16", "행": M, "열": N, "깊이": K, "다른 칸(CPU 참조)": n, "다른 칸(mma.sync 판)": n2})
                if n:
                    i = np.argwhere(np.asarray(글, f32).view(np.int32) != np.asarray(참[끝], f32).view(np.int32))[0]
                    print(f"다름! wgmma{끝} ({M}, {N}, {K}) {n} 칸 — 첫 ({int(i[0])}, {int(i[1])}) GPU {글[tuple(i)]!r} 참 {참[끝][tuple(i)]!r}", flush=True)
            print(f"비트 ({M}, {N}, {K}): 다른 칸 CPU 참조 {sum(x['다른 칸(CPU 참조)'] for x in 결과['비트'][-2:])} · mma.sync 판 "
                  f"{sum(x['다른 칸(mma.sync 판)'] for x in 결과['비트'][-2:])} · CPU 참조 {참초} 초", flush=True)
            메모리놓기()
    if not 비트만:
        ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
        dr.확인(cu.cuEventCreate(ctypes.byref(ev0), 0))
        dr.확인(cu.cuEventCreate(ctypes.byref(ev1), 0))

        def 재기(일):
            for _ in range(2):
                일()
            dr.맞추기()
            ts = []
            for _ in range(5):
                dr.확인(cu.cuEventRecord(ev0, None))
                일()
                dr.확인(cu.cuEventRecord(ev1, None))
                dr.확인(cu.cuEventSynchronize(ev1))
                ms = ctypes.c_float()
                dr.확인(cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1))
                ts.append(ms.value)
            return sorted(ts)[2] / 1000.0

        for M in (512, 2048):
            합 = {"wgmma": 0.0, "mma.sync": 0.0, "모양마다 빠른 쪽": 0.0}
            합일 = 0
            for 이름, N, K, 끝 in 선형층:
                xb = bf16무작위(r, (M, K), 3)
                wb = bf16무작위(r, (N, K), 3)
                p자, p값, p치 = up(xb), up(wb), up(np.zeros(N, f32))
                p출 = dr.할당(M * N * 4)
                판초 = {판: 재기(lambda 판=판: 띄움(판, 끝, M, N, K, p자, p값, p치, p출)) for 판, *_ in 판들}
                wg초 = 재기(lambda: 띄움wg(끝, M, N, K, p자, p값, p치, p출))
                best = min(판초, key=판초.get)
                일 = 2 * M * N * K
                합["wgmma"] += wg초
                합["mma.sync"] += 판초[best]
                합["모양마다 빠른 쪽"] += min(wg초, 판초[best])
                합일 += 일
                결과["속도"].append({"행": M, "모양": 이름, "열": N, "깊이": K, "끝손질": 끝, "wgmma TFLOPS": 일 / wg초 / 1e12,
                                   "mma.sync 가장 빠른 판": best, "mma.sync TFLOPS": 일 / 판초[best] / 1e12,
                                   "mma.sync 판마다 TFLOPS": {k: 일 / v / 1e12 for k, v in 판초.items()}})
                print(f"속도 행 {M} {이름}: wgmma {일 / wg초 / 1e12:.1f} · mma.sync {best} {일 / 판초[best] / 1e12:.1f} TFLOPS", flush=True)
                메모리놓기()
            층 = {k: 합일 / v / 1e12 for k, v in 합.items()}
            결과["속도"].append({"행": M, "층 하나(넷의 합) TFLOPS": 층})
            print(f"속도 행 {M}: 층 하나 — wgmma {층['wgmma']:.1f} · mma.sync {층['mma.sync']:.1f} · 모양마다 빠른 쪽 {층['모양마다 빠른 쪽']:.1f} TFLOPS", flush=True)
    return 모두0


# B3-1 의 느린 까닭 찾기(--B31진단): wgmma 판("")의 PTX 를 글자로 바꾼 판들 — 줄에 이 글이 있으면 뺀다. 비트는 보지 않는다(울타리 · 기다림을
# 뺀 판은 계약상 옳지 않다 — 시간만). 이 서버는 Nsight Compute 를 막아 두었다(RmProfilingAdminOnly=1)
# 2026-12-09 둘째 진단(첫 진단: 올리기만으로 단의 시간이 다 든다 — 재기/H100/bf16-20261209/b31d.json): 공유 메모리의 배치만 바꾼 판.
#   행 우선 — 행 하나의 조각(16 바이트) 넷을 128 바이트 사이 대신 나란히(행은 128 바이트마다). wgmma 는 틀린 배치를 읽는다 — 시간만.
#   128B 엇갈림 — 행 r 의 조각 c 를 자리 c ^ (r % 8) 에(Hopper 의 표준 배치), 서술자도 128B swizzle(비트 62 · SBO 1,024 · LBO 1),
#   깊이 16 마다 시작 주소 + 32 바이트. 이 판은 mma.sync 판과 비트를 견준다.
#   그 뒤 생성기의 배치를 128B 엇갈림으로 고쳤다 — 고친 모듈에는 배치를 바꾸는 판(옛 줄이 없다)을 건너뛴다.
_행우선 = [("    shl.b32 %r12, %r8, 7;\n", "    shl.b32 %r12, %r8, 4;\n"), ("    shl.b32 %r12, %r7, 4;\n", "    shl.b32 %r12, %r7, 7;\n")]
_엇갈림 = ([("    shl.b32 %r12, %r8, 7;\n", "    xor.b32 %r12, %r8, %r7;\n    shl.b32 %r12, %r12, 4;\n"),
           ("    shl.b32 %r12, %r7, 4;\n", "    shl.b32 %r12, %r7, 7;\n"),
           ("    or.b64 %rd33, %rd33, 274878431232;\n", "    or.b64 %rd33, %rd33, 4611686293305360384;\n"),
           ("    or.b64 %rd34, %rd34, 274878431232;\n", "    or.b64 %rd34, %rd34, 4611686293305360384;\n")] +
          [(f"    add.s64 %rd{33 + 2 * s + b}, %rd{33 + b}, {16 * s};\n", f"    add.s64 %rd{33 + 2 * s + b}, %rd{33 + b}, {2 * s};\n")
           for s in (1, 2, 3) for b in (0, 1)])
B31진단판 = [("그대로", [], []),
           ("울타리 없이", ["fence.proxy.async"], []),
           ("올리기 없이", ["cp.async.cg.shared.global"], []),
           ("wgmma 없이", ["wgmma.mma_async"], []),
           ("올리기 · 울타리 없이", ["cp.async.cg.shared.global", "fence.proxy.async"], []),
           ("wgmma · 울타리 없이", ["wgmma.mma_async", "fence.proxy.async"], []),
           ("울타리 · bar 없이", ["fence.proxy.async", "bar.sync 0;"], []),
           ("wgmma 기다림 없이", ["wgmma.wait_group.sync.aligned 1;"], []),
           ("올리기 기다림 없이", ["cp.async.wait_group 1;"], []),
           ("행 우선 배치(시간만)", [], _행우선),
           ("행 우선 배치 · wgmma 없이", ["wgmma.mma_async"], _행우선),
           ("128B 엇갈림 배치", [], _엇갈림),
           ("128B 엇갈림 배치 · wgmma 없이", ["wgmma.mma_async"], _엇갈림)]
B31비트판 = 11                    # mma.sync 판과 비트를 견주는 판(128B 엇갈림 배치)
B31진단모양 = [("gate+up", 2048, 24576, 4096), ("o", 2048, 4096, 4096)]


def B31진단글(글):
    """진단 모듈의 PTX — 모듈 머리 + 동적 공유 메모리의 이름 + 판들(wgmma 판의 이름 끝 _v<번호>) + mma.sync 판. (글, wgmma 판의 기호, mma.sync 판의 기호)"""
    조각 = re.split(r"(?m)^(?=\.visible \.entry )", 글)

    def 찾기(n):
        s = "_G" + n.encode("utf-8").hex()
        return s, next(f for f in 조각[1:] if re.match(r"\.visible \.entry (\S+)\(", f).group(1) == s)
    기호, 몸 = 찾기("wgmma타일선형_W16")
    판글, 있는판 = [], []
    for i, (_, 뺄것, 바꿀것) in enumerate(B31진단판):
        줄들 = [줄 for 줄 in 몸.splitlines(keepends=True) if not any(x in 줄 for x in 뺄것)]
        판 = "".join(줄들)
        if any(판.count(옛) != 1 for 옛, _ in 바꿀것):
            continue                                   # 배치를 고친 모듈 — 이 판은 맞지 않는다
        for 옛, 새 in 바꿀것:
            판 = 판.replace(옛, 새)
        판글.append(판.replace(기호 + "(", f"{기호}_v{i}(", 1))
        있는판.append(i)
    m기호, m몸 = 찾기("정수깊은넓은타일선형_W16")
    외부 = "".join(re.findall(r"(?m)^\.extern \.shared[^\n]*\n", 글)).replace(".align 128 ", ".align 1024 ")   # 128B 엇갈림은 1,024 바이트 정렬
    return 조각[0] + 외부 + "".join(판글) + m몸, 기호, m기호, 있는판


def B31진단(dr, cu, 글, 결과, r):
    """판마다 같은 모듈에(이름 끝 _v<번호>), 행 2,048 의 gate+up · o 에서 CUDA 이벤트(데우기 둘 뒤 다섯 번의 중앙값). 견줄 것으로 mma.sync 판
    (정수깊은넓은타일선형 — B3-1 에서 모든 모양의 가장 빠른 판). 단 하나의 클럭 = 시간 × 클럭 × SM 수 ÷ (블록 수 × 단 수) — SM 마다 블록 하나라서."""
    모듈글, 기호, m기호, 있는판 = B31진단글(글)
    t0 = time.time()
    mod = dr.모듈(모듈글.encode("ascii"))
    print(f"진단 모듈 {time.time() - t0:.1f} 초 · 판 {len(있는판)} + mma.sync 판", flush=True)
    비트판 = B31비트판 if B31비트판 in 있는판 else 0          # 배치를 고친 모듈은 그대로의 판이 128B 엇갈림이다

    def 함수(s, 공유):
        fn = ctypes.c_void_p()
        dr.확인(cu.cuModuleGetFunction(ctypes.byref(fn), mod, s.encode()))
        if 공유:
            dr.확인(cu.cuFuncSetAttribute(fn, ctypes.c_int(8), ctypes.c_int(공유)))
        return fn
    fns = {i: 함수(f"{기호}_v{i}", WG공유) for i in 있는판}
    mfn = 함수(m기호, 0)
    d = ctypes.c_int()
    dr.확인(cu.cuCtxGetDevice(ctypes.byref(d)))
    v = ctypes.c_int()
    dr.확인(cu.cuDeviceGetAttribute(ctypes.byref(v), 16, d))
    SM수 = v.value
    dr.확인(cu.cuDeviceGetAttribute(ctypes.byref(v), 13, d))
    클럭 = v.value * 1e3
    결과["SM 수"], 결과["클럭 Hz"] = SM수, 클럭
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    dr.확인(cu.cuEventCreate(ctypes.byref(ev0), 0))
    dr.확인(cu.cuEventCreate(ctypes.byref(ev1), 0))
    잡은 = []

    def 띄움(fn, grid, block, params, 공유):
        ps = [u64(p) if 참조 else i64(p) for 참조, p in params]
        잡은.append(ps)
        args = (ctypes.c_void_p * len(ps))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in ps])
        잡은.append(args)
        dr.확인(cu.cuLaunchKernel(fn, grid[0], grid[1], 1, block, 1, 1, 공유, None, args, None))

    def 재기(일):
        for _ in range(2):
            일()
        dr.맞추기()
        ts = []
        for _ in range(5):
            dr.확인(cu.cuEventRecord(ev0, None))
            일()
            dr.확인(cu.cuEventRecord(ev1, None))
            dr.확인(cu.cuEventSynchronize(ev1))
            ms = ctypes.c_float()
            dr.확인(cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1))
            ts.append(ms.value)
        잡은.clear()
        return sorted(ts)[2] / 1000.0

    for 이름, M, N, K in B31진단모양:
        xb = bf16무작위(r, (M, K), 3)
        wb = bf16무작위(r, (N, K), 3)
        p자 = dr.할당(xb.nbytes)
        dr.올리기(p자, xb)
        p값 = dr.할당(wb.nbytes)
        dr.올리기(p값, wb)
        p치 = dr.할당(N * 4)
        p출 = dr.할당(M * N * 4)
        인자 = [(1, p자), (1, p자), (1, p값), (1, p값), (1, p치), (1, p출), (0, M), (0, K), (0, N), (0, 0), (0, 0), (0, 0), (0, N)]
        일 = 2 * M * N * K
        블록 = ((M + WG_BM - 1) // WG_BM) * ((N + WG_BN - 1) // WG_BN)
        mt = 재기(lambda: 띄움(mfn, ((M + 127) // 128, (N + 63) // 64), 128, 인자, 0))
        줄 = {"모양": 이름, "행": M, "열": N, "깊이": K, "mma.sync TFLOPS": 일 / mt / 1e12, "판": []}
        print(f"진단 {이름} ({M}, {N}, {K}): mma.sync 판 {일 / mt / 1e12:.1f} TFLOPS", flush=True)
        for i in 있는판:
            판이름 = B31진단판[i][0]
            t = 재기(lambda i=i: 띄움(fns[i], ((M + WG_BM - 1) // WG_BM, (N + WG_BN - 1) // WG_BN), WG_T, 인자, WG공유))
            단클럭 = t * 클럭 * SM수 / (블록 * (K // 64))
            줄["판"].append({"판": 판이름, "초": t, "TFLOPS": 일 / t / 1e12, "단 하나의 클럭": 단클럭})
            print(f"  {판이름}: {t * 1e3:.3f} ms · {일 / t / 1e12:.1f} TFLOPS · 단 하나 {단클럭:.0f} 클럭", flush=True)
        # 128B 엇갈림 배치의 비트 — 같은 입력의 mma.sync 판(계약 1.4 — 같은 비트여야 한다)과
        띄움(fns[비트판], ((M + WG_BM - 1) // WG_BM, (N + WG_BN - 1) // WG_BN), WG_T, 인자, WG공유)
        dr.맞추기()
        글1 = dr.내리기(p출, np.empty((M, N), f32))
        띄움(mfn, ((M + 127) // 128, (N + 63) // 64), 128, 인자, 0)
        dr.맞추기()
        글2 = dr.내리기(p출, np.empty((M, N), f32))
        잡은.clear()
        줄["128B 엇갈림 배치 대 mma.sync 판의 다른 칸"] = 다른칸(글1, 글2)
        print(f"  128B 엇갈림 배치 대 mma.sync 판: 다른 칸 {다른칸(글1, 글2)} / {M * N}", flush=True)
        결과["진단"].append(줄)
        for p in dr.할당들:
            dr.확인(cu.cuMemFree_v2(u64(p)))
        dr.할당들 = []


# 선형층 진단(--선형진단 — 문서/BF16행렬곱.md '선형층 진단'): 지금 모듈의 wgmma 판 둘을 그대로(비트는 B3-1 에서 봤다) 시간만. CUDA 이벤트 —
# 데우기 둘 뒤 다섯 번의 중앙값(B31 과 같다). 입력은 가장 큰 모양만큼 한 번 올린다 — 행 우선이라 작은 (행, 깊이)는 같은 자리의 앞쪽이다(값은
# 무작위 bf16 이라 시간과 상관없다). 잔차 판은 출력 자리를 잔차로도 읽는다(B31 과 같다).
#   L1: 선형층 넷 × 행 512 · 1,024 · 2,048 · 8,192 — TFLOPS, 블록 수 · 바퀴(블록 수 ÷ SM 수의 올림) · 채움(블록 수 ÷ (바퀴 × SM 수)), 층 하나의
#       합, 프롬프트 8,192 토큰의 선형층 시간(층 하나의 합 × 36 층 × 8,192 ÷ 행).
#   L3: 블록마다의 고정 비용 — 행 2,048 의 gate+up(끝손질 "") · o(_잔차)를 깊이 256 · 1,024 · 4,096 으로. 블록 하나의 클럭 = 시간 × 클럭 ×
#       SM 수 ÷ 블록 수. 단 수(깊이 ÷ 64)에 맞춘 직선의 절편 a(고정 — 채우기 · 끝손질)와 기울기 b(단 하나).
선형진단행 = (512, 1024, 2048, 8192)
선형진단깊이 = (256, 1024, 4096)
선형층수, 프롬프트토큰 = 36, 8192


def 선형진단(dr, cu, 띄우기, up, 결과, r):
    d = ctypes.c_int()
    dr.확인(cu.cuCtxGetDevice(ctypes.byref(d)))
    v = ctypes.c_int()
    dr.확인(cu.cuDeviceGetAttribute(ctypes.byref(v), 16, d))
    SM수 = v.value
    dr.확인(cu.cuDeviceGetAttribute(ctypes.byref(v), 13, d))
    클럭 = v.value * 1e3
    결과["SM 수"], 결과["클럭 Hz"] = SM수, 클럭
    print(f"SM {SM수} · 클럭(장치 속성) {클럭 / 1e6:.0f} MHz", flush=True)
    ev0, ev1 = ctypes.c_void_p(), ctypes.c_void_p()
    dr.확인(cu.cuEventCreate(ctypes.byref(ev0), 0))
    dr.확인(cu.cuEventCreate(ctypes.byref(ev1), 0))

    def 재기(일, n=1):
        """n 번 이어 띄운 시간 ÷ n — 데우기 둘 뒤 다섯 번의 중앙값. n = 1 이면 띄우는 데 드는 CPU 시간(이벤트 사이)이 들 수 있다
        (2026-12-10 ld1 은 n = 1 만 쟀다) — n = 20 이면 큐가 차 커널의 시간만 남는다"""
        for _ in range(2):
            일()
        dr.맞추기()
        ts = []
        for _ in range(5):
            dr.확인(cu.cuEventRecord(ev0, None))
            for _ in range(n):
                일()
            dr.확인(cu.cuEventRecord(ev1, None))
            dr.확인(cu.cuEventSynchronize(ev1))
            ms = ctypes.c_float()
            dr.확인(cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1))
            ts.append(ms.value / n)
        return sorted(ts)[2] / 1000.0

    def 블록수(M, N):
        return ((M + WG_BM - 1) // WG_BM) * ((N + WG_BN - 1) // WG_BN)

    nx = max(M * K for M in 선형진단행 for _, _, K, _ in 선형층)
    nw = max(N * K for _, N, K, _ in 선형층)
    no = max(M * N for M in 선형진단행 for _, N, _, _ in 선형층)
    조각 = bf16무작위(r, (1 << 22,), 3)
    p자 = up(np.resize(조각, nx))
    p값 = up(np.resize(조각[::-1].copy(), nw))
    p치 = up((r.standard_normal(max(N for _, N, _, _ in 선형층)) * 0.1).astype(f32))
    p출 = dr.할당(no * 4)

    def 띄움wg(끝, M, N, K):
        앞 = [(1, p자), (1, p자), (1, p값), (1, p값), (1, p치)]          # 정보 · 척도 자리에는 쓰지 않는 아무 주소
        뒤 = [(0, M), (0, K), (0, N), (0, 0), (0, 0), (0, 0), (0, N)]
        가운데 = [(1, p출), (1, p출)] if 끝 == "_잔차" else [(1, p출)]
        띄우기("wgmma타일선형" + 끝 + "_W16", ((M + WG_BM - 1) // WG_BM, (N + WG_BN - 1) // WG_BN), WG_T, 앞 + 가운데 + 뒤, WG공유)

    결과["L1"], 결과["L3"] = [], []
    for M in 선형진단행:
        합, 합20 = 0.0, 0.0
        for 이름, N, K, 끝 in 선형층:
            t = 재기(lambda: 띄움wg(끝, M, N, K))
            t20 = 재기(lambda: 띄움wg(끝, M, N, K), 20)
            일 = 2 * M * N * K
            블록 = 블록수(M, N)
            바퀴 = -(-블록 // SM수)
            합 += t
            합20 += t20
            결과["L1"].append({"행": M, "모양": 이름, "열": N, "깊이": K, "끝손질": 끝, "초": t, "TFLOPS": 일 / t / 1e12,
                              "초(이어 20)": t20, "TFLOPS(이어 20)": 일 / t20 / 1e12,
                              "블록": 블록, "바퀴": 바퀴, "채움": 블록 / (바퀴 * SM수)})
            print(f"L1 행 {M} {이름}: {t * 1e3:.4f} ms · {일 / t / 1e12:.1f} TFLOPS · 이어 20: {t20 * 1e3:.4f} ms · "
                  f"{일 / t20 / 1e12:.1f} TFLOPS · 블록 {블록} · 바퀴 {바퀴} · 채움 {블록 / (바퀴 * SM수):.2f}", flush=True)
        층일 = 2 * M * sum(N * K for _, N, K, _ in 선형층)
        결과["L1"].append({"행": M, "층 하나 초": 합, "층 하나 TFLOPS": 층일 / 합 / 1e12, "프롬프트 8,192 초": 합 * 선형층수 * 프롬프트토큰 / M,
                          "층 하나 초(이어 20)": 합20, "층 하나 TFLOPS(이어 20)": 층일 / 합20 / 1e12,
                          "프롬프트 8,192 초(이어 20)": 합20 * 선형층수 * 프롬프트토큰 / M})
        print(f"L1 행 {M}: 층 하나 {합 * 1e3:.4f} ms · {층일 / 합 / 1e12:.1f} TFLOPS · 프롬프트 8,192 토큰의 선형층 "
              f"{합 * 선형층수 * 프롬프트토큰 / M:.3f} 초 · 이어 20: {합20 * 1e3:.4f} ms · {층일 / 합20 / 1e12:.1f} TFLOPS · "
              f"{합20 * 선형층수 * 프롬프트토큰 / M:.3f} 초", flush=True)
    M = 2048
    for 이름, N, 끝 in (("gate+up", 24576, ""), ("o", 4096, "_잔차")):
        점, 점20 = [], []
        for K in 선형진단깊이:
            t = 재기(lambda: 띄움wg(끝, M, N, K))
            t20 = 재기(lambda: 띄움wg(끝, M, N, K), 20)
            블록클럭 = t * 클럭 * SM수 / 블록수(M, N)
            블록클럭20 = t20 * 클럭 * SM수 / 블록수(M, N)
            점.append((K // 64, 블록클럭))
            점20.append((K // 64, 블록클럭20))
            결과["L3"].append({"모양": 이름, "행": M, "열": N, "깊이": K, "초": t, "블록 하나의 클럭": 블록클럭,
                              "초(이어 20)": t20, "블록 하나의 클럭(이어 20)": 블록클럭20})
            print(f"L3 {이름} 깊이 {K}: {t * 1e3:.4f} ms · 블록 하나 {블록클럭:.0f} 클럭 · 이어 20: {t20 * 1e3:.4f} ms · "
                  f"{블록클럭20:.0f} 클럭", flush=True)
        for 꼬리, ps in (("", 점), ("(이어 20)", 점20)):
            b, a = np.polyfit(np.array([p[0] for p in ps], float), np.array([p[1] for p in ps], float), 1)
            몫 = a / (a + b * 64)
            결과["L3"].append({"모양": 이름, "재기": 꼬리 or "하나씩", "고정 a 클럭": a, "단 하나 b 클럭": b, "a ÷ 깊이 4,096 블록": 몫})
            print(f"L3 {이름}{꼬리}: 고정 a {a:.0f} 클럭 · 단 하나 b {b:.0f} 클럭 · a ÷ 깊이 4,096 의 블록 {몫:.3f}", flush=True)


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
    if "--B31진단" in sys.argv:
        결과 = {"계산 능력 주": cc.value, "진단": []}
        B31진단(dr, cu, open(ptx, "rb").read().decode("ascii"), 결과, np.random.default_rng(1604))
        json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return
    이름들 = [판 + 끝 + "_W16" for 판, *_ in 판들 for 끝 in ("", "_잔차")]
    b22 = "--B22" in sys.argv
    if b22:
        이름들 += B22판들
    b31 = "--B31" in sys.argv
    if b31:
        이름들 += WG판들
    선형 = "--선형진단" in sys.argv
    if 선형:
        이름들 = list(WG판들)                # 선형층 진단은 wgmma 판 둘만
    t0 = time.time()
    mod = dr.모듈(떼기(open(ptx, "rb").read(), 이름들))
    결과 = {"계산 능력 주": cc.value, "계열": 계열, "모듈 불러오기 초": round(time.time() - t0, 1), "비트": [], "속도": []}
    print(f"계산 능력 {cc.value}.x · 계열 {계열} · 모듈 {결과['모듈 불러오기 초']} 초", flush=True)
    fn = {}

    def 띄우기(이름, grid, block, params, 공유=0):
        if 이름 not in fn:
            fn[이름] = dr.함수(mod, 이름)
            if 공유 > 48 * 1024:                 # B3 — 동적 공유 메모리 48 KB 넘게: CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES(8)
                dr.확인(cu.cuFuncSetAttribute(fn[이름], ctypes.c_int(8), ctypes.c_int(공유)))
        ps = [u64(p) if 참조 else i64(p) for 참조, p in params]
        args = (ctypes.c_void_p * len(ps))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in ps])
        rr = cu.cuLaunchKernel(fn[이름], grid[0], grid[1], 1, block, 1, 1, 공유, None, args, None)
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

    if 선형:
        선형진단(dr, cu, 띄우기, up, 결과, np.random.default_rng(1605))
        json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("선형층 진단 끝", flush=True)
        return
    r = np.random.default_rng(1601)
    모두0 = True
    if b31:
        r = np.random.default_rng(1603)
        모두0 = B31(dr, cu, 띄우기, 띄움, up, 메모리놓기, 계열, 결과, r, 비트만, 속도만)
        결과["모두 0"] = 모두0
        json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"비트 {len(결과['비트'])} 경우 · 모두 0: {모두0}", flush=True)
        return
    if b22:
        r = np.random.default_rng(1602)
        if not 속도만:
            모두0 = B22(dr, 띄우기, 띄움, up, 메모리놓기, 계열, 결과, r)
        if not 비트만:
            B22속도(dr, cu, 띄우기, 띄움, up, 메모리놓기, 결과, r)
        결과["모두 0"] = 모두0
        json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"비트 {len(결과['비트'])} 경우 · 모두 0: {모두0}", flush=True)
        return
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
