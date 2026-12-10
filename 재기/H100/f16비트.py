#!/usr/bin/env python3
"""텐서 코어 어텐션 A2 — 계약 2.3(F16 곱 · fp32 누적)의 하드웨어 비트와 타일의 천장(문서/텐서코어어텐션.md 의 'A2 — 판단 기준', 2026-12-10 —
측정 전에 적음).

손으로 쓴 PTX 를 CUDA 드라이버로 부르고(nvcc 없음 — bf16비트.py · mmabench.py 의 꼴), 같은 입력을 계약 2.3 의 CPU 참조(계약/정수계약.py —
계열 H)로 셈해 비트로 견준다.

  python3 f16비트.py gpu  <출력.npz> [--씨 1]                  입력을 만들고 GPU 에서 셈(H100 — sm_90a), 타일의 천장도 잰다
  python3 f16비트.py 참조 <입력.npz> <결과.json> --계약 <정수계약.py 가 든 폴더> [--mmasim <mmasim 이 든 폴더>]
  python3 f16비트.py ptx  <폴더>                                PTX 만 쓴다(ptxas 확인용)
  python3 f16비트.py 흉내 --계약 <폴더>                         타일 커널 둘의 레지스터 셈을 numpy 로 옮긴 흉내 = 참조(GPU 없이 — 배치 확인)

시험(판단 기준의 번호):
  (가) mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 한 번 × 4,096 — 하드웨어 = 참조 텐서곱합(…, "H", "f16")
  (나) wgmma.mma_async m64n64k16.f32.f16.f16 한 번(scale-d 1) × 1,024 — 하드웨어 = 참조
  (다) (나)의 입력을 mma.sync m16n8k16 32 개로 — wgmma 의 출력 = mma.sync 의 출력
  (라) 깊이 128(묶음 8, +0 에서 — 계약 2.3 의 3)의 mma.sync 사슬 × 워프 1,024 — 짝 워프(2p · 2p+1)는 A 의 행 0 과 B 가 같다
  (마) 타일 커널 tile1 × 1,024 — 워프 하나가 질의 16 행 × 키 64 개(전역 메모리에서 바로 — 값은 [깊이][키]로 받는다): (m, l, U) = 참조 _조각몫F16
  (바) 천장 커널 tileceil — 블록(워프 넷 = 질의 64 행)이 키 · 값 타일 하나를 공유 메모리에(128 바이트 엇갈림, ldmatrix · 값은 .trans) 두고
       R 번 되풀이하며 타일마다 병합(계약 2.3 의 6 — 처음 상태 (−3 × 10³⁸, 0, 0) 에서 첫 병합이 (m, l, U) 를 그대로 낸다). R = 1 · 2 의 출력을
       참조와 견주고, SM 마다 블록 1 ~ 4 의 처리율(타일/초 — 타일 = 질의 64 × 키 64)을 잰다.
입력의 F16 은 비트 무늬(uint16): 지수가 넓은 무작위 · 좁은 무작위 · 0 · −0 · 비정규수 · 큰 값(65,504 까지) · 상쇄되는 곱, c 는 곱보다 아주 크거나
작은 것 · 0 · −0 · 비정규수. NaN · 무한은 넣지 않는다. 타일의 q · k · v 는 블록(32)마다 크기가 다른 정규 분포(어텐션다운 점수)에 경계를 섞는다.
"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T가, T나, W라, S라, W마 = 4096, 1024, 1024, 8, 1024
f32 = np.float32

# 계약 2.3 의 상수(fp32 비트) — 정수계약.점수눈금2 · 지수2상수 와 같다(흉내 단계가 확인한다)
K비트 = {"kcs": 0x3E0293EE, "kneg": 0xFF61B1E6, "kc5": 0x3AAEC3FF, "kc4": 0x3C1D955B, "kc3": 0x3D635847, "kc2": 0x3E75FDF0,
        "kc1": 0x3F317218, "kone": 0x3F800000, "kmag": 0x4B400000, "km126": 0xC2FC0000, "k223": 0x4B000000, "km23": 0x34000000,
        "kzero": 0x00000000}


# ── 입력 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def f16무작위(r, 모양, 종류):
    """F16 비트 무늬(uint16) — 종류: 넓음(지수 칸 1 ~ 29) · 좁음(±3) · 특수(0 · −0 · 비정규수 · 2¹³ ~ 65,504 를 섞는다)."""
    n = int(np.prod(모양))
    부호 = r.integers(0, 2, n).astype(np.uint32) << 15
    가수 = r.integers(0, 1024, n).astype(np.uint32)
    지수 = 15 + (r.integers(-3, 4, n) if 종류 == "좁음" else r.integers(-14, 15, n))
    v = 부호 | (np.clip(지수, 1, 30).astype(np.uint32) << 10) | 가수
    if 종류 == "특수":
        k = r.random(n)
        v = np.where(k < 0.1, 0, v)
        v = np.where((k >= 0.1) & (k < 0.2), 0x8000, v)
        v = np.where((k >= 0.2) & (k < 0.35), 부호 | r.integers(1, 1024, n).astype(np.uint32), v)                       # 비정규수
        v = np.where((k >= 0.35) & (k < 0.45), 부호 | (r.integers(28, 31, n).astype(np.uint32) << 10) | 가수, v)        # 2¹³ … 65,504
    return v.astype(np.uint16).reshape(모양)


def f32무작위(r, 모양, 지수폭=60):
    n = int(np.prod(모양))
    부호 = r.integers(0, 2, n).astype(np.uint32) << 31
    지수 = (127 + r.integers(-지수폭, 지수폭 + 1, n)).astype(np.uint32)
    가수 = r.integers(0, 1 << 23, n).astype(np.uint32)
    return (부호 | (지수 << 23) | 가수).astype(np.uint32).view(f32).reshape(모양)


def f16값(u):
    return np.ascontiguousarray(u, np.uint16).view(np.float16).astype(np.float64)


def 문제들(r, T, M, N, K):
    """T 개의 (A [M][K], B [K][N] — F16 비트, C [M][N] — f32). 문제마다 종류를 돌려 쓴다(bf16비트.py 의 여섯 갈래)."""
    A = np.zeros((T, M, K), np.uint16)
    B = np.zeros((T, K, N), np.uint16)
    C = np.zeros((T, M, N), f32)
    for t in range(T):
        종 = t % 6
        if 종 in (0, 1, 2):
            A[t] = f16무작위(r, (M, K), ("넓음", "좁음", "특수")[종])
            B[t] = f16무작위(r, (K, N), ("넓음", "좁음", "특수")[종])
            C[t] = f32무작위(r, (M, N), 60 if 종 == 0 else 8)
        elif 종 == 3:                                   # 상쇄: k 짝마다 a 같고 b 는 부호만 반대(또는 끝 비트 하나 다름)
            A[t] = f16무작위(r, (M, K), "좁음")
            b = f16무작위(r, (K, N), "좁음")
            b[1::2] = b[0::2] ^ 0x8000
            흔 = r.random((K // 2, N)) < 0.5
            b[1::2] = np.where(흔, b[1::2] ^ 1, b[1::2])
            A[t][:, 1::2] = A[t][:, 0::2]
            B[t] = b
            C[t] = f32무작위(r, (M, N), 4)
        elif 종 == 4:                                   # c 가 곱보다 아주 크다
            A[t] = f16무작위(r, (M, K), "좁음")
            B[t] = f16무작위(r, (K, N), "좁음")
            C[t] = (f32무작위(r, (M, N), 2) * f32(2.0 ** 30)).astype(f32)
        else:                                           # c 가 0 · −0 · 비정규수 · 아주 작다
            A[t] = f16무작위(r, (M, K), "넓음")
            B[t] = f16무작위(r, (K, N), "넓음")
            c = np.zeros((M, N), np.uint32)
            k = r.random((M, N))
            c = np.where(k < 0.25, 0x80000000, c)
            c = np.where((k >= 0.25) & (k < 0.5), r.integers(1, 1 << 23, (M, N)).astype(np.uint32), c)
            c = np.where(k >= 0.75, f32무작위(r, (M, N), 2).view(np.uint32) - np.uint32(100 << 23), c)
            C[t] = c.astype(np.uint32).view(f32)
    return A, B, C


def _f16로(x):
    with np.errstate(over="ignore"):
        return np.asarray(x, f32).astype(np.float16).view(np.uint16)


def 어텐션값(r, n, 종):
    """타일 시험의 q · k · v 한 벌 [n][128](짧은실수) — 블록(32)마다 크기가 다른 정규 분포에 종(0 ~ 7)마다 경계를 섞는다."""
    def 블록(lo, hi):
        return (r.standard_normal((n, 128)) * np.repeat(2.0 ** r.integers(lo, hi, (n, 4)), 32, 1)).astype(f32)
    q, k, v = 블록(-3, 1), 블록(-4, 2), 블록(-8, 6)
    if 종 == 3:
        k[:, 32:64] *= f32(2.0 ** -20)                  # F16 의 비정규수 · 0 이 되는 키
    elif 종 == 5:
        k[min(3, n - 1), 0] = 300.0                     # 한 키로 몰리는 점수
    elif 종 == 6:
        v[:, 3] = 60000.0                               # F16 의 끝 둘레
        v[min(1, n - 1)] = 0.0
    elif 종 == 7:
        q *= f32(8.0)                                   # 뾰족한 확률(P 의 비정규수 · 0)
    return q, k, v


def 타일입력(r, W):
    """(마)의 타일 W 개 — Q [W][16][128] · K [W][64][128] · Vt [W][128][64](F16 비트), 행 위치 P0 · 키 위치 T0 · 글 안의 키 수 NK [W](int32).
    모드(w % 4): 0 다 보임 · 1 대각(행마다 보는 키가 다르다) · 2 글 끝(키가 64 개보다 적고 대각) · 3 대각의 끝 쪽(p0 = t0 + 48). 글 밖의 키 · 값
    자리에도 유한한 값을 둔다(P = 0 이라 셈에 들지 않아야 한다)."""
    Q = np.zeros((W, 16, 128), np.uint16)
    K = np.zeros((W, 64, 128), np.uint16)
    Vt = np.zeros((W, 128, 64), np.uint16)
    P0 = np.zeros(W, np.int32)
    T0 = np.zeros(W, np.int32)
    NK = np.zeros(W, np.int32)
    for w in range(W):
        q, k, v = 어텐션값(r, 64, w % 8)
        t0 = 64 * int(r.integers(0, 64))
        모드 = w % 4
        if 모드 == 0:
            p0, nk = t0 + 64 + int(r.integers(0, 1000)), 64
        elif 모드 == 1:
            p0, nk = t0 + int(r.integers(0, 49)), 64
        elif 모드 == 2:
            nk = int(r.integers(16, 64))
            p0 = t0 + int(r.integers(0, nk - 15))
        else:
            p0, nk = t0 + 48, 64
        Q[w], K[w], Vt[w] = _f16로(q[:16]), _f16로(k), _f16로(v).T
        P0[w], T0[w], NK[w] = p0, t0, nk
    return Q, K, Vt, P0, T0, NK


def 천장입력(r, B, 모드들):
    """(바)의 블록 B 개 — Q · K · V [B][64][128](F16 비트 — 값은 [키][깊이]), P0 · T0 · NK [B]. 모드: 0 다 보임 · 1 대각(p0 = t0) ·
    2 대각에 글 끝(nk < 64 — 글 밖 행은 빈 행처럼 셈한다)."""
    Q = np.zeros((B, 64, 128), np.uint16)
    K = np.zeros((B, 64, 128), np.uint16)
    V = np.zeros((B, 64, 128), np.uint16)
    P0 = np.zeros(B, np.int32)
    T0 = np.zeros(B, np.int32)
    NK = np.zeros(B, np.int32)
    for b in range(B):
        q, k, v = 어텐션값(r, 64, b % 8)
        t0 = 64 * int(r.integers(0, 64))
        모드 = 모드들[b % len(모드들)]
        if 모드 == 0:
            p0, nk = t0 + 64 + int(r.integers(0, 500)), 64
        elif 모드 == 1:
            p0, nk = t0, 64
        else:
            p0, nk = t0, 64 - int(r.integers(1, 49))
        Q[b], K[b], V[b] = _f16로(q), _f16로(k), _f16로(v)
        P0[b], T0[b], NK[b] = p0, t0, nk
    return Q, K, V, P0, T0, NK


# ── 조각 배치 (호스트에서 짠다 — (가) ~ (라)의 커널은 읽고 쓰기만; bf16비트.py 와 같다 — f16 의 m16n8k16 조각은 bf16 과 같은 자리) ────────

def _쌍(lo, hi):
    return lo.astype(np.uint32) | (hi.astype(np.uint32) << 16)


def mma조각(A, B, C):
    """m16n8k16 의 조각(PTX ISA — g = 레인 / 4, t = 레인 % 4): A [T][16][16] · B [T][16][8] · C [T][16][8] →
    a [T][32][4] u32, b [T][32][2] u32, c [T][32][4] f32."""
    l = np.arange(32)
    g, t = l // 4, l % 4
    a = np.stack([_쌍(A[:, g, 2 * t], A[:, g, 2 * t + 1]), _쌍(A[:, g + 8, 2 * t], A[:, g + 8, 2 * t + 1]),
                  _쌍(A[:, g, 2 * t + 8], A[:, g, 2 * t + 9]), _쌍(A[:, g + 8, 2 * t + 8], A[:, g + 8, 2 * t + 9])], 2)
    b = np.stack([_쌍(B[:, 2 * t, g], B[:, 2 * t + 1, g]), _쌍(B[:, 2 * t + 8, g], B[:, 2 * t + 9, g])], 2)
    c = np.stack([C[:, g, 2 * t], C[:, g, 2 * t + 1], C[:, g + 8, 2 * t], C[:, g + 8, 2 * t + 1]], 2)
    return np.ascontiguousarray(a), np.ascontiguousarray(b), np.ascontiguousarray(c.astype(f32))


def mma결과(d):
    """d [T][32][4] f32 → D [T][16][8]."""
    T = d.shape[0]
    l = np.arange(32)
    g, t = l // 4, l % 4
    D = np.zeros((T, 16, 8), f32)
    D[:, g, 2 * t] = d[:, :, 0]
    D[:, g, 2 * t + 1] = d[:, :, 1]
    D[:, g + 8, 2 * t] = d[:, :, 2]
    D[:, g + 8, 2 * t + 1] = d[:, :, 3]
    return D


def 공유배치(X):
    """wgmma 의 공유 메모리(틀 없음 — MMA-Sim 의 wgmma_pack_operand): X [T][행][16] 2 바이트(K 가 이어진 행) → [T][행 · 32] 바이트."""
    T, 행, K = X.shape
    src = X.reshape(T, 행, 2, 8).view(np.uint8).reshape(T, 행, 2, 16)
    dst = src.reshape(T, 행 // 8, 8, 2, 16).transpose(0, 1, 3, 2, 4)
    return np.ascontiguousarray(dst).reshape(T, 행 * 32)


def wgmma조각자리():
    """m64nNk16 f32 누산기(N = 64 — 칸 32): 스레드 tid, 칸 i → (행, 열) — MMA-Sim 의 wgmma_transfer_f32."""
    tid = np.arange(128)[:, None]
    i = np.arange(32)[None, :]
    w, l = tid // 32, tid % 32
    행 = w * 16 + (i % 4) // 2 * 8 + l // 4
    열 = i // 4 * 8 + l % 4 * 2 + i % 2
    return 행, 열


# ── 타일 커널의 자리(PTX 를 짜는 쪽과 흉내가 함께 쓴다) ────────────────────────────────────────────────────────────────────
# tile1: 레인의 바탕 — Q · K 는 원소 (g · 128 + 2t), Vt 는 (g · 64 + 2t) — 에서 바이트 자리를 더해 32 비트(F16 둘 — 아래가 앞 원소)를 읽는다.

def q자리(kk, i):
    """A 조각 a_i(i = 0 · 1 · 2 · 3 — 행 g · g+8 · g · g+8, 열 2t · 2t · 2t+8 · 2t+8)의 깊이 묶음 kk — 바이트."""
    return 32 * kk + 16 * (i >> 1) + 2048 * (i & 1)


def k자리(j, kk, b):
    """점수의 B 조각 b_b(키 8j + g, 깊이 16kk + 2t (+ 8b)) — 바이트(K 는 [키][128])."""
    return 2048 * j + 32 * kk + 16 * b


def v자리(dn, i, b):
    """가중합의 B 조각 b_b(깊이 8dn + g, 키 16i + 2t (+ 8b)) — 바이트(Vt 는 [깊이][64])."""
    return 1024 * dn + 32 * i + 16 * b


# tileceil: 공유 메모리의 행 하나 = 256 바이트(깊이 128), 16 바이트 칸 ch 는 (ch ^ (행 & 7)) 자리에 둔다(엇갈림). ldmatrix x4 의 주소는 레인
# l 이 행렬 mi = l >> 3 의 행 rr = l & 7 을 준다.

def 엇갈림(행, 칸):
    return 행 * 256 + ((칸 ^ (행 & 7)) << 4)


def k행렬주소(lane, j, kp):
    """점수의 B 조각 넷(묶음 kk = 2kp · 2kp+1 의 b0 · b1) — 키 8j + rr, 칸 4kp + mi."""
    mi, rr = lane >> 3, lane & 7
    return 엇갈림(8 * j + rr, 4 * kp + mi)


def v행렬주소(lane, dp, i):
    """가중합의 B 조각 넷(.trans — 깊이 묶음 dn = 2dp · 2dp+1 의 b0 · b1, 키 묶음 i) — 키 16i + 8(mi & 1) + rr, 칸 2dp + (mi >> 1)."""
    mi, rr = lane >> 3, lane & 7
    return 엇갈림(16 * i + 8 * (mi & 1) + rr, 2 * dp + (mi >> 1))


# ── PTX ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"


def ptx_mma():
    return f""".version 8.0
.target sm_80
.address_size 64
.visible .entry mma1(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u64 pd, .param .u32 pn)
{{
  .reg .u32 %r<8>; .reg .u64 %rd<12>; .reg .pred %p<2>;
  .reg .b32 %a<4>; .reg .b32 %b<2>; .reg .f32 %c<4>; .reg .f32 %d<4>;
  ld.param.u64 %rd1, [pa]; ld.param.u64 %rd2, [pb]; ld.param.u64 %rd3, [pc]; ld.param.u64 %rd4, [pd]; ld.param.u32 %r1, [pn];
  mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mad.lo.u32 %r5, %r3, %r4, %r2;
  shr.u32 %r6, %r5, 5;
  setp.ge.u32 %p1, %r6, %r1;
  @%p1 bra END;
  mul.wide.u32 %rd5, %r5, 16; add.u64 %rd6, %rd1, %rd5; ld.global.v4.u32 {{%a0,%a1,%a2,%a3}}, [%rd6];
  mul.wide.u32 %rd7, %r5, 8; add.u64 %rd8, %rd2, %rd7; ld.global.v2.u32 {{%b0,%b1}}, [%rd8];
  add.u64 %rd9, %rd3, %rd5; ld.global.v4.f32 {{%c0,%c1,%c2,%c3}}, [%rd9];
  {MMA} {{%d0,%d1,%d2,%d3}}, {{%a0,%a1,%a2,%a3}}, {{%b0,%b1}}, {{%c0,%c1,%c2,%c3}};
  add.u64 %rd10, %rd4, %rd5; st.global.v4.f32 [%rd10], {{%d0,%d1,%d2,%d3}};
END:
  ret;
}}
.visible .entry mmachain(.param .u64 pa, .param .u64 pb, .param .u64 pd, .param .u32 ps, .param .u32 pn)
{{
  .reg .u32 %r<12>; .reg .u64 %rd<12>; .reg .pred %p<2>;
  .reg .b32 %a<4>; .reg .b32 %b<2>; .reg .f32 %d<4>;
  ld.param.u64 %rd1, [pa]; ld.param.u64 %rd2, [pb]; ld.param.u64 %rd4, [pd]; ld.param.u32 %r7, [ps]; ld.param.u32 %r1, [pn];
  mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mad.lo.u32 %r5, %r3, %r4, %r2;
  shr.u32 %r6, %r5, 5;
  setp.ge.u32 %p1, %r6, %r1;
  @%p1 bra END;
  and.b32 %r8, %r5, 31;
  mul.lo.u32 %r9, %r6, %r7; shl.b32 %r9, %r9, 5; add.u32 %r9, %r9, %r8;
  mov.f32 %d0, 0f00000000; mov.f32 %d1, 0f00000000; mov.f32 %d2, 0f00000000; mov.f32 %d3, 0f00000000;
  mov.u32 %r10, 0;
LOOP:
  mul.wide.u32 %rd5, %r9, 16; add.u64 %rd6, %rd1, %rd5; ld.global.v4.u32 {{%a0,%a1,%a2,%a3}}, [%rd6];
  mul.wide.u32 %rd7, %r9, 8; add.u64 %rd8, %rd2, %rd7; ld.global.v2.u32 {{%b0,%b1}}, [%rd8];
  {MMA} {{%d0,%d1,%d2,%d3}}, {{%a0,%a1,%a2,%a3}}, {{%b0,%b1}}, {{%d0,%d1,%d2,%d3}};
  add.u32 %r9, %r9, 32;
  add.u32 %r10, %r10, 1;
  setp.lt.u32 %p1, %r10, %r7;
  @%p1 bra LOOP;
  mul.wide.u32 %rd9, %r5, 16; add.u64 %rd10, %rd4, %rd9; st.global.v4.f32 [%rd10], {{%d0,%d1,%d2,%d3}};
END:
  ret;
}}
"""


def ptx_wgmma():
    d = ",".join(f"%d{k}" for k in range(32))
    ld = "\n".join(f"  ld.global.v4.f32 {{%d{4 * j},%d{4 * j + 1},%d{4 * j + 2},%d{4 * j + 3}}}, [%rd14+{16 * j}];" for j in range(8))
    st = "\n".join(f"  st.global.v4.f32 [%rd15+{16 * j}], {{%d{4 * j},%d{4 * j + 1},%d{4 * j + 2},%d{4 * j + 3}}};" for j in range(8))
    return f""".version 8.0
.target sm_90a
.address_size 64
.visible .entry wgmma1(.param .u64 pa, .param .u64 pb, .param .u64 pc, .param .u64 pd)
{{
  .reg .u32 %r<8>; .reg .u64 %rd<16>; .reg .pred %p<4>;
  .reg .b32 %v<8>; .reg .f32 %d<32>; .reg .u32 %s<4>; .reg .u64 %da; .reg .u64 %db; .reg .u64 %t<2>;
  .shared .align 1024 .b8 smem[4096];
  ld.param.u64 %rd1, [pa]; ld.param.u64 %rd2, [pb]; ld.param.u64 %rd3, [pc]; ld.param.u64 %rd4, [pd];
  mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x;
  mul.wide.u32 %rd5, %r3, 2048; mul.wide.u32 %rd6, %r2, 16; add.u64 %rd7, %rd5, %rd6;
  add.u64 %rd8, %rd1, %rd7; ld.global.v4.u32 {{%v0,%v1,%v2,%v3}}, [%rd8];
  add.u64 %rd9, %rd2, %rd7; ld.global.v4.u32 {{%v4,%v5,%v6,%v7}}, [%rd9];
  mov.u32 %s0, smem; shl.b32 %s1, %r2, 4; add.u32 %s2, %s0, %s1;
  st.shared.v4.u32 [%s2], {{%v0,%v1,%v2,%v3}};
  add.u32 %s3, %s2, 2048;
  st.shared.v4.u32 [%s3], {{%v4,%v5,%v6,%v7}};
  mul.wide.u32 %rd10, %r3, 128; cvt.u64.u32 %rd11, %r2; add.u64 %rd12, %rd10, %rd11; shl.b64 %rd13, %rd12, 7;
  add.u64 %rd14, %rd3, %rd13;
{ld}
  fence.proxy.async.shared::cta;
  bar.sync 0;
  cvt.u64.u32 %t0, %s0; shr.u64 %t0, %t0, 4; and.b64 %t0, %t0, 16383;
  or.b64 %da, %t0, 68720001024;
  add.u64 %t1, %t0, 128; or.b64 %db, %t1, 68720001024;
  setp.eq.u32 %p3, %r2, %r2;
  wgmma.fence.sync.aligned;
  wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {{{d}}}, %da, %db, %p3, 1, 1, 0, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.wait_group.sync.aligned 0;
  add.u64 %rd15, %rd4, %rd13;
{st}
  ret;
}}
"""


def _상수줄():
    return [f"  mov.f32 %{n}, 0f{v:08X};" for n, v in K비트.items()]


def _상수선언():
    return ["  .reg .f32 " + ", ".join(f"%{n}" for n in K비트) + ";"]


def _지수2줄(d, x):
    """d = 지수2(x)(x ≤ 0 — 계약 2.2 의 4, 규칙 R 의 .ftz). 임시: %ft0 ~ %ft3 · %bt0 · %bt1."""
    return [f"  max.ftz.f32 %ft0, {x}, %km126;",
            "  add.rn.ftz.f32 %ft1, %ft0, %kmag;",
            "  sub.rn.ftz.f32 %ft2, %ft1, %kmag;",
            "  sub.rn.ftz.f32 %ft3, %ft0, %ft2;",
            f"  fma.rn.ftz.f32 {d}, %kc5, %ft3, %kc4;",
            f"  fma.rn.ftz.f32 {d}, {d}, %ft3, %kc3;",
            f"  fma.rn.ftz.f32 {d}, {d}, %ft3, %kc2;",
            f"  fma.rn.ftz.f32 {d}, {d}, %ft3, %kc1;",
            f"  fma.rn.ftz.f32 {d}, {d}, %ft3, %kone;",
            f"  mov.b32 %bt0, {d};",
            "  mov.b32 %bt1, %ft1;",
            "  shl.b32 %bt1, %bt1, 23;",
            "  add.s32 %bt0, %bt0, %bt1;",
            f"  mov.b32 {d}, %bt0;"]


def _소프트줄(가림):
    """점수 %s0 ~ %s31(칸 4j + c — 행 g + 8(c >> 1), 키 8j + 2t + (c & 1)) → 눈금 곱 · 가림 · 행 최댓값 %m0 · %m1 · e(같은 자리) · 정수 합 l
    %lf0 · %lf1 · P 조각 %pa0 ~ %pa15(가중합의 A — 키 묶음 i 의 a0 ~ a3). 가림: %lim0 · %lim1(= min(행 위치 − t0, nk − 1) − 2t)과 견줄
    줄을 넣을지."""
    L = [f"  mul.rn.ftz.f32 %s{k}, %s{k}, %kcs;" for k in range(32)]
    if 가림:
        for j in range(8):
            for c in range(4):
                L += [f"  setp.ge.s32 %pm, %lim{c >> 1}, {8 * j + (c & 1)};", f"  selp.f32 %s{4 * j + c}, %s{4 * j + c}, %kneg, %pm;"]
    for h in range(2):
        칸 = [4 * j + 2 * h + e for j in range(8) for e in range(2)]
        L.append(f"  max.ftz.f32 %m{h}, %s{칸[0]}, %s{칸[1]};")
        L += [f"  max.ftz.f32 %m{h}, %m{h}, %s{k};" for k in 칸[2:]]
        for 짝 in (1, 2):
            L += [f"  mov.b32 %bt0, %m{h};", f"  shfl.sync.bfly.b32 %bt1, %bt0, {짝}, 0x1f, 0xffffffff;", "  mov.b32 %ft0, %bt1;",
                  f"  max.ftz.f32 %m{h}, %m{h}, %ft0;"]
    return L


def _지수와합줄(가림):
    L = []
    for j in range(8):
        for c in range(4):
            k = 4 * j + c
            L.append(f"  sub.rn.ftz.f32 %ft5, %s{k}, %m{c >> 1};")
            L += _지수2줄(f"%s{k}", "%ft5")
            if 가림:
                L += [f"  setp.ge.s32 %pm, %lim{c >> 1}, {8 * j + (c & 1)};", f"  selp.f32 %s{k}, %s{k}, %kzero, %pm;"]
    L += ["  mov.s32 %li0, 0;", "  mov.s32 %li1, 0;"]
    for j in range(8):
        for c in range(4):
            L += [f"  mul.rn.ftz.f32 %ft0, %s{4 * j + c}, %k223;", "  cvt.rni.s32.f32 %zi, %ft0;", f"  add.s32 %li{c >> 1}, %li{c >> 1}, %zi;"]
    for h in range(2):
        for 짝 in (1, 2):
            L += [f"  mov.b32 %bt0, %li{h};", f"  shfl.sync.bfly.b32 %bt1, %bt0, {짝}, 0x1f, 0xffffffff;", "  mov.b32 %zi, %bt1;",
                  f"  add.s32 %li{h}, %li{h}, %zi;"]
        L += [f"  cvt.rn.f32.s32 %lf{h}, %li{h};", f"  mul.rn.ftz.f32 %lf{h}, %lf{h}, %km23;"]
    for i in range(4):                                  # P = F16(e): 키 묶음 i 의 A 조각(앞 인자가 위 반쪽 — 아래 반쪽은 앞 키)
        L += [f"  cvt.rn.f16x2.f32 %pa{4 * i}, %s{8 * i + 1}, %s{8 * i};",
              f"  cvt.rn.f16x2.f32 %pa{4 * i + 1}, %s{8 * i + 3}, %s{8 * i + 2};",
              f"  cvt.rn.f16x2.f32 %pa{4 * i + 2}, %s{8 * i + 5}, %s{8 * i + 4};",
              f"  cvt.rn.f16x2.f32 %pa{4 * i + 3}, %s{8 * i + 7}, %s{8 * i + 6};"]
    return L


def _공통선언():
    return ["  .reg .b32 %qa<32>; .reg .f32 %s<32>; .reg .b32 %pa<16>; .reg .b32 %kb<4>;",
            "  .reg .f32 %m<2>; .reg .f32 %ft<6>; .reg .b32 %bt<2>; .reg .s32 %li<2>; .reg .s32 %zi; .reg .s32 %lim<2>; .reg .f32 %lf<2>;",
            "  .reg .pred %pm;"] + _상수선언()


def _가림준비(p0, t0, nk):
    """%lim0 · %lim1 = min(p0 + g (+ 8) − t0, nk − 1) − 2t — %g · %t2(= 2t) 가 있어야 한다."""
    return [f"  add.s32 %lim0, {p0}, %g;", f"  sub.s32 %lim0, %lim0, {t0};", f"  add.s32 %lim1, %lim0, 8;",
            f"  sub.s32 %tmp0, {nk}, 1;", "  min.s32 %lim0, %lim0, %tmp0;", "  min.s32 %lim1, %lim1, %tmp0;",
            "  sub.s32 %lim0, %lim0, %t2;", "  sub.s32 %lim1, %lim1, %t2;"]


def ptx_tile1():
    """(마) tile1 — 워프 하나 = 타일 하나(질의 16 × 키 64), 전역 메모리에서 바로 읽는다. 출력 (m [W][16], l [W][16], U [W][16][128])."""
    L = [".version 8.0", ".target sm_80", ".address_size 64",
         ".visible .entry tile1(.param .u64 pq, .param .u64 pk, .param .u64 pv, .param .u64 pp0, .param .u64 pt0, .param .u64 pnk,"
         " .param .u64 pm, .param .u64 pl, .param .u64 pu, .param .u32 pn)", "{",
         "  .reg .u32 %r<12>; .reg .u64 %rd<24>; .reg .pred %p<4>; .reg .f32 %u<64>;",
         "  .reg .s32 %g, %t2, %tmp0, %ps0, %ts0, %nk; .reg .u32 %t;"] + _공통선언()
    L += ["  ld.param.u64 %rd1, [pq]; ld.param.u64 %rd2, [pk]; ld.param.u64 %rd3, [pv]; ld.param.u64 %rd4, [pp0];",
          "  ld.param.u64 %rd5, [pt0]; ld.param.u64 %rd6, [pnk]; ld.param.u64 %rd7, [pm]; ld.param.u64 %rd8, [pl];",
          "  ld.param.u64 %rd9, [pu]; ld.param.u32 %r1, [pn];",
          "  mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x; mov.u32 %r4, %ntid.x; mad.lo.u32 %r5, %r3, %r4, %r2;",
          "  shr.u32 %r6, %r5, 5;", "  setp.ge.u32 %p1, %r6, %r1;", "  @%p1 bra END;",
          "  and.b32 %r7, %r5, 31;", "  shr.u32 %r8, %r7, 2;", "  and.b32 %t, %r7, 3;",
          "  mov.b32 %g, %r8;", "  shl.b32 %t2, %t, 1;"]
    L += _상수줄()
    L += ["  mul.wide.u32 %rd10, %r6, 4;",
          "  add.u64 %rd11, %rd4, %rd10; ld.global.s32 %ps0, [%rd11];",
          "  add.u64 %rd11, %rd5, %rd10; ld.global.s32 %ts0, [%rd11];",
          "  add.u64 %rd11, %rd6, %rd10; ld.global.s32 %nk, [%rd11];"]
    L += _가림준비("%ps0", "%ts0", "%nk")
    # 바탕: Q = pq + w · 4096 + g · 256 + t · 4, K = pk + w · 16384 + g · 256 + t · 4, Vt = pv + w · 16384 + g · 128 + t · 4
    L += ["  mul.wide.u32 %rd12, %r6, 4096; add.u64 %rd12, %rd12, %rd1;",
          "  mul.wide.u32 %rd13, %r8, 256; add.u64 %rd12, %rd12, %rd13;",
          "  mul.wide.u32 %rd14, %t, 4; add.u64 %rd12, %rd12, %rd14;",                         # %rd12 = Q 바탕
          "  mul.wide.u32 %rd15, %r6, 16384; add.u64 %rd16, %rd15, %rd2; add.u64 %rd16, %rd16, %rd13; add.u64 %rd16, %rd16, %rd14;",   # K 바탕
          "  add.u64 %rd17, %rd15, %rd3; mul.wide.u32 %rd18, %r8, 128; add.u64 %rd17, %rd17, %rd18; add.u64 %rd17, %rd17, %rd14;"]     # Vt 바탕
    L += [f"  ld.global.u32 %qa{4 * kk + i}, [%rd12+{q자리(kk, i)}];" for kk in range(8) for i in range(4)]
    for j in range(8):
        s = ",".join(f"%s{4 * j + c}" for c in range(4))
        L += [f"  mov.f32 %s{4 * j + c}, 0f00000000;" for c in range(4)]
        for kk in range(8):
            q = ",".join(f"%qa{4 * kk + i}" for i in range(4))
            L += [f"  ld.global.u32 %kb0, [%rd16+{k자리(j, kk, 0)}];", f"  ld.global.u32 %kb1, [%rd16+{k자리(j, kk, 1)}];",
                  f"  {MMA} {{{s}}}, {{{q}}}, {{%kb0,%kb1}}, {{{s}}};"]
    L += _소프트줄(True) + _지수와합줄(True)
    for dn in range(16):
        u = ",".join(f"%u{4 * dn + c}" for c in range(4))
        L += [f"  mov.f32 %u{4 * dn + c}, 0f00000000;" for c in range(4)]
        for i in range(4):
            p = ",".join(f"%pa{4 * i + q}" for q in range(4))
            L += [f"  ld.global.u32 %kb0, [%rd17+{v자리(dn, i, 0)}];", f"  ld.global.u32 %kb1, [%rd17+{v자리(dn, i, 1)}];",
                  f"  {MMA} {{{u}}}, {{{p}}}, {{%kb0,%kb1}}, {{{u}}};"]
    # 출력: m · l 은 t = 0 이 행 g · g + 8 을, U 는 (행 g (+8), 깊이 8dn + 2t, +1)
    L += ["  setp.eq.u32 %p2, %t, 0;",
          "  mul.wide.u32 %rd19, %r6, 64; mul.wide.u32 %rd20, %r8, 4; add.u64 %rd19, %rd19, %rd20;",
          "  add.u64 %rd21, %rd7, %rd19; @%p2 st.global.f32 [%rd21], %m0; @%p2 st.global.f32 [%rd21+32], %m1;",
          "  add.u64 %rd21, %rd8, %rd19; @%p2 st.global.f32 [%rd21], %lf0; @%p2 st.global.f32 [%rd21+32], %lf1;",
          "  mul.wide.u32 %rd22, %r6, 8192; add.u64 %rd22, %rd22, %rd9; mul.wide.u32 %rd23, %r8, 512; add.u64 %rd22, %rd22, %rd23;",
          "  mul.wide.u32 %rd23, %t, 8; add.u64 %rd22, %rd22, %rd23;"]
    for dn in range(16):
        for h in range(2):
            L.append(f"  st.global.v2.f32 [%rd22+{4096 * h + 32 * dn}], {{%u{4 * dn + 2 * h},%u{4 * dn + 2 * h + 1}}};")
    L += ["END:", "  ret;", "}"]
    return "\n".join(L) + "\n"


def ptx_tileceil():
    """(바) tileceil — 블록(128 스레드 = 워프 넷 = 질의 64 행)마다 키 · 값 타일 하나를 공유 메모리에 엇갈려 두고, R 번 되풀이하며 타일마다
    점수 · 소프트맥스 · 가중합 · 병합. 출력 (M [B][64], L [B][64], O [B][64][128]). pz 는 0(주소에 반복 · pz 를 더해 ptxas 가 셈을 고리 밖으로
    꺼내지 못하게)."""
    L = [".version 8.0", ".target sm_80", ".address_size 64",
         ".visible .entry tileceil(.param .u64 pq, .param .u64 pk, .param .u64 pv, .param .u64 pp0, .param .u64 pt0, .param .u64 pnk,"
         " .param .u64 pm, .param .u64 pl, .param .u64 po, .param .u32 pr, .param .u32 pz)", "{",
         "  .reg .u32 %r<24>; .reg .u64 %rd<24>; .reg .pred %p<4>; .reg .f32 %u<8>; .reg .f32 %o<64>;",
         "  .reg .f32 %M<2>; .reg .f32 %Lc<2>; .reg .f32 %al<2>; .reg .f32 %be<2>; .reg .f32 %Mn<2>;",
         "  .reg .u32 %xk<4>; .reg .u32 %xv<8>; .reg .b32 %vb<4>; .reg .u32 %sk, %sv, %it, %z;",
         "  .reg .s32 %g, %t2, %tmp0, %ps0, %ts0, %nk; .reg .u32 %t;",
         "  .shared .align 128 .b8 sK[16384];", "  .shared .align 128 .b8 sV[16384];"] + _공통선언()
    L += ["  ld.param.u64 %rd1, [pq]; ld.param.u64 %rd2, [pk]; ld.param.u64 %rd3, [pv]; ld.param.u64 %rd4, [pp0];",
          "  ld.param.u64 %rd5, [pt0]; ld.param.u64 %rd6, [pnk]; ld.param.u64 %rd7, [pm]; ld.param.u64 %rd8, [pl];",
          "  ld.param.u64 %rd9, [po]; ld.param.u32 %r1, [pr]; ld.param.u32 %z, [pz];",
          "  mov.u32 %r2, %tid.x; mov.u32 %r3, %ctaid.x;",
          "  shr.u32 %r6, %r2, 5;", "  and.b32 %r7, %r2, 31;", "  shr.u32 %r8, %r7, 2;", "  and.b32 %t, %r7, 3;",
          "  mov.b32 %g, %r8;", "  shl.b32 %t2, %t, 1;"]
    L += _상수줄()
    # 키 · 값 타일 → 공유 메모리(엇갈림): 스레드마다 16 바이트 칸 8 개씩 — 행 r0 + 8c, 칸 ch = tid & 15
    L += ["  mov.u32 %sk, sK; mov.u32 %sv, sV;",
          "  shr.u32 %r9, %r2, 4; and.b32 %r10, %r2, 15;",                                     # r0 · ch
          "  shl.b32 %r11, %r9, 8; shl.b32 %r12, %r10, 4; add.u32 %r13, %r11, %r12;",          # 읽기 자리 r0 · 256 + ch · 16
          "  xor.b32 %r14, %r10, %r9; shl.b32 %r14, %r14, 4; add.u32 %r14, %r14, %r11;",       # 쓰기 자리 r0 · 256 + ((ch ^ r0) << 4)
          "  mul.wide.u32 %rd10, %r3, 16384; cvt.u64.u32 %rd11, %r13; add.u64 %rd10, %rd10, %rd11;",
          "  add.u64 %rd12, %rd2, %rd10; add.u64 %rd13, %rd3, %rd10;",
          "  add.u32 %r15, %sk, %r14; add.u32 %r16, %sv, %r14;"]
    for c in range(8):
        L += [f"  ld.global.v4.u32 {{%vb0,%vb1,%vb2,%vb3}}, [%rd12+{2048 * c}];", f"  st.shared.v4.u32 [%r15+{2048 * c}], {{%vb0,%vb1,%vb2,%vb3}};",
              f"  ld.global.v4.u32 {{%vb0,%vb1,%vb2,%vb3}}, [%rd13+{2048 * c}];", f"  st.shared.v4.u32 [%r16+{2048 * c}], {{%vb0,%vb1,%vb2,%vb3}};"]
    L += ["  bar.sync 0;"]
    # 행 위치(이 워프의 행 0 = P0[b] + 16 · 워프), 가림이 필요한가(블록마다 같다 — 대각 또는 글 끝)
    L += ["  mul.wide.u32 %rd14, %r3, 4;",
          "  add.u64 %rd15, %rd4, %rd14; ld.global.s32 %ps0, [%rd15];",
          "  add.u64 %rd15, %rd5, %rd14; ld.global.s32 %ts0, [%rd15];",
          "  add.u64 %rd15, %rd6, %rd14; ld.global.s32 %nk, [%rd15];",
          "  add.s32 %tmp0, %ts0, 63; setp.lt.s32 %p2, %ps0, %tmp0; setp.lt.s32 %p3, %nk, 64; or.pred %p2, %p2, %p3;",   # %p2 = 가림
          "  shl.b32 %r17, %r6, 4; add.s32 %ps0, %ps0, %r17;"]
    L += _가림준비("%ps0", "%ts0", "%nk")
    # Q 조각(이 워프의 행 16 · wi + g): pq + b · 16384 + (16 · wi + g) · 256 + t · 4
    L += ["  mul.wide.u32 %rd16, %r3, 16384; add.u64 %rd16, %rd16, %rd1;",
          "  add.u32 %r18, %r17, %r8; mul.wide.u32 %rd17, %r18, 256; add.u64 %rd16, %rd16, %rd17;",
          "  mul.wide.u32 %rd17, %t, 4; add.u64 %rd16, %rd16, %rd17;"]
    L += [f"  ld.global.u32 %qa{4 * kk + i}, [%rd16+{q자리(kk, i)}];" for kk in range(8) for i in range(4)]
    # ldmatrix 의 주소(레인 l: mi = l >> 3, rr = l & 7): K — 키 rr(+ 8j), 칸 (4kp + mi) ^ rr / V — 키 8(mi & 1) + rr (+ 16i), 칸 (2dp + (mi >> 1)) ^ rr
    L += ["  shr.u32 %r19, %r7, 3; and.b32 %r20, %r7, 7;",                                     # mi · rr
          "  shl.b32 %r21, %r20, 8;"]                                                             # rr · 256
    for kp in range(4):
        L += [f"  add.u32 %r22, %r19, {4 * kp}; xor.b32 %r22, %r22, %r20; shl.b32 %r22, %r22, 4;",
              f"  add.u32 %xk{kp}, %sk, %r21; add.u32 %xk{kp}, %xk{kp}, %r22;"]
    L += ["  and.b32 %r23, %r19, 1; shl.b32 %r23, %r23, 11; add.u32 %r23, %r23, %r21;",       # (8(mi & 1) + rr) · 256
          "  shr.u32 %r12, %r19, 1;"]                                                             # mi >> 1
    for dp in range(8):
        L += [f"  add.u32 %r22, %r12, {2 * dp}; xor.b32 %r22, %r22, %r20; shl.b32 %r22, %r22, 4;",
              f"  add.u32 %xv{dp}, %sv, %r23; add.u32 %xv{dp}, %xv{dp}, %r22;"]
    # 처음 상태 (M, L, O) = (−3 × 10³⁸, 0, 0) — 첫 병합이 (m, l, U) 를 그대로 낸다
    L += ["  mov.f32 %M0, %kneg; mov.f32 %M1, %kneg; mov.f32 %Lc0, 0f00000000; mov.f32 %Lc1, 0f00000000;"]
    L += [f"  mov.f32 %o{k}, 0f00000000;" for k in range(64)]
    L += ["  mov.u32 %it, 0;", "LOOP:"]
    L += [f"  add.u32 %xk{kp}, %xk{kp}, %z;" for kp in range(4)] + [f"  add.u32 %xv{dp}, %xv{dp}, %z;" for dp in range(8)]
    for j in range(8):
        s = ",".join(f"%s{4 * j + c}" for c in range(4))
        L += [f"  mov.f32 %s{4 * j + c}, 0f00000000;" for c in range(4)]
        for kp in range(4):
            L.append(f"  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%kb0,%kb1,%kb2,%kb3}}, [%xk{kp}+{2048 * j}];")
            for h in range(2):
                kk = 2 * kp + h
                q = ",".join(f"%qa{4 * kk + i}" for i in range(4))
                L.append(f"  {MMA} {{{s}}}, {{{q}}}, {{%kb{2 * h},%kb{2 * h + 1}}}, {{{s}}};")
    # 눈금 · (가림이 필요하면) 가림 · 최댓값 — 가림 줄은 %p2 가 거짓이면 건너뛴다
    소 = _소프트줄(True)
    눈금줄, 나머지 = 소[:32], 소[32:]
    가림줄 = [x for x in 나머지 if "%pm" in x]
    최대줄 = [x for x in 나머지 if "%pm" not in x]
    L += 눈금줄 + ["  @!%p2 bra NOMASK1;"] + 가림줄 + ["NOMASK1:"] + 최대줄
    # 병합의 앞 반: M′ = max(M, m), 가 = 지수2(M − M′), 나 = 지수2(m − M′)
    for h in range(2):
        L += [f"  max.ftz.f32 %Mn{h}, %M{h}, %m{h};", f"  sub.rn.ftz.f32 %ft5, %M{h}, %Mn{h};"] + _지수2줄(f"%al{h}", "%ft5")
        L += [f"  sub.rn.ftz.f32 %ft5, %m{h}, %Mn{h};"] + _지수2줄(f"%be{h}", "%ft5")
    지 = _지수와합줄(True)
    L += ["  @!%p2 bra NOMASK2;"] + 지[:32 * 17] + ["  bra.uni EXPDONE;", "NOMASK2:"]
    L += [x for x in 지[:32 * 17] if "%pm" not in x] + ["EXPDONE:"] + 지[32 * 17:]
    for h in range(2):
        L += [f"  mul.rn.ftz.f32 %ft0, %Lc{h}, %al{h};", f"  fma.rn.ftz.f32 %Lc{h}, %lf{h}, %be{h}, %ft0;", f"  mov.f32 %M{h}, %Mn{h};"]
    # 가중합과 병합의 뒤 반: 깊이 묶음 짝 dp 마다 U(8 칸) → O = fma(U, 나, O · 가)
    for dp in range(8):
        L += [f"  mov.f32 %u{c}, 0f00000000;" for c in range(8)]
        for i in range(4):
            p = ",".join(f"%pa{4 * i + q}" for q in range(4))
            L.append(f"  ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{%vb0,%vb1,%vb2,%vb3}}, [%xv{dp}+{4096 * i}];")
            for e in range(2):
                u = ",".join(f"%u{4 * e + c}" for c in range(4))
                L.append(f"  {MMA} {{{u}}}, {{{p}}}, {{%vb{2 * e},%vb{2 * e + 1}}}, {{{u}}};")
        for e in range(2):
            for c in range(4):
                o = 4 * (2 * dp + e) + c                                                    # O 칸 = 4 · dn + c (dn = 2dp + e)
                h = c >> 1
                L += [f"  mul.rn.ftz.f32 %ft0, %o{o}, %al{h};", f"  fma.rn.ftz.f32 %o{o}, %u{4 * e + c}, %be{h}, %ft0;"]
    L += ["  add.u32 %it, %it, 1;", "  setp.lt.u32 %p1, %it, %r1;", "  @%p1 bra LOOP;"]
    # 출력: M · L 은 t = 0 이 행 g · g + 8 을, O 는 (행 g (+8), 깊이 8dn + 2t, +1) — 블록의 행 = 16 · wi + …
    L += ["  setp.eq.u32 %p3, %t, 0;",
          "  mul.wide.u32 %rd18, %r3, 256; mul.wide.u32 %rd19, %r18, 4; add.u64 %rd18, %rd18, %rd19;",
          "  add.u64 %rd20, %rd7, %rd18; @%p3 st.global.f32 [%rd20], %M0; @%p3 st.global.f32 [%rd20+32], %M1;",
          "  add.u64 %rd20, %rd8, %rd18; @%p3 st.global.f32 [%rd20], %Lc0; @%p3 st.global.f32 [%rd20+32], %Lc1;",
          "  mul.wide.u32 %rd21, %r3, 32768; add.u64 %rd21, %rd21, %rd9; mul.wide.u32 %rd22, %r18, 512; add.u64 %rd21, %rd21, %rd22;",
          "  mul.wide.u32 %rd22, %t, 8; add.u64 %rd21, %rd21, %rd22;"]
    for dn in range(16):
        for h in range(2):
            L.append(f"  st.global.v2.f32 [%rd21+{4096 * h + 32 * dn}], {{%o{4 * dn + 2 * h},%o{4 * dn + 2 * h + 1}}};")
    L += ["  ret;", "}"]
    return "\n".join(L) + "\n"


# ── GPU ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────

class 장치:
    def __init__(self):
        sys.path.insert(0, HERE)
        import mmabench as MB                           # noqa: E402 — 드라이버 열기 · 모듈 · 함수(같은 폴더)
        self.MB, self.cu = MB, MB.cu
        self.정보 = MB.장치열기()

    def 올림(self, a):
        a = np.ascontiguousarray(a)
        p = ctypes.c_uint64()
        self.MB.확인(self.cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(max(1, a.nbytes))), "cuMemAlloc")
        self.MB.확인(self.cu.cuMemcpyHtoD_v2(p, a.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(a.nbytes)), "cuMemcpyHtoD")
        return p.value

    def 빈(self, nbytes):
        p = ctypes.c_uint64()
        self.MB.확인(self.cu.cuMemAlloc_v2(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cuMemAlloc")
        return p.value

    def 내림(self, p, 모양, dtype):
        out = np.empty(모양, dtype)
        self.MB.확인(self.cu.cuMemcpyDtoH_v2(out.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(p), ctypes.c_size_t(out.nbytes)), "cuMemcpyDtoH")
        return out

    def 띄움(self, f, 격자, 블록, 인자들, 시간=False):
        값 = [x if not isinstance(x, int) else ctypes.c_uint32(x) for x in 인자들]
        포 = (ctypes.c_void_p * len(값))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in 값])
        if not 시간:
            self.MB.확인(self.cu.cuLaunchKernel(f, 격자, 1, 1, 블록, 1, 1, 0, None, 포, None), "cuLaunchKernel")
            self.MB.확인(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")
            return None
        e0, e1 = ctypes.c_void_p(), ctypes.c_void_p()
        self.MB.확인(self.cu.cuEventCreate(ctypes.byref(e0), 0), "cuEventCreate")
        self.MB.확인(self.cu.cuEventCreate(ctypes.byref(e1), 0), "cuEventCreate")
        self.MB.확인(self.cu.cuEventRecord(e0, None), "cuEventRecord")
        self.MB.확인(self.cu.cuLaunchKernel(f, 격자, 1, 1, 블록, 1, 1, 0, None, 포, None), "cuLaunchKernel")
        self.MB.확인(self.cu.cuEventRecord(e1, None), "cuEventRecord")
        self.MB.확인(self.cu.cuEventSynchronize(e1), "cuEventSynchronize")
        ms = ctypes.c_float()
        self.MB.확인(self.cu.cuEventElapsedTime(ctypes.byref(ms), e0, e1), "cuEventElapsedTime")
        return ms.value


def P(x):
    return ctypes.c_uint64(x)


def mma돌림(dev, f, A, B, C):
    a, b, c = mma조각(A, B, C)
    T = A.shape[0]
    pa, pb, pc = dev.올림(a), dev.올림(b), dev.올림(c)
    pd = dev.빈(c.nbytes)
    dev.띄움(f, -(-T * 32 // 128), 128, [P(pa), P(pb), P(pc), P(pd), T])
    return mma결과(dev.내림(pd, c.shape, f32))


def 천장돌림(dev, f, 자료, R, 격자, 시간=False):
    Q, K, V, P0, T0, NK = 자료
    B = Q.shape[0]
    assert 격자 <= B
    ps = [dev.올림(x) for x in (Q, K, V, P0, T0, NK)]
    pm, pl, po = dev.빈(B * 64 * 4), dev.빈(B * 64 * 4), dev.빈(B * 64 * 128 * 4)
    ms = dev.띄움(f, 격자, 128, [P(p) for p in ps] + [P(pm), P(pl), P(po), R, 0], 시간)
    if 시간:
        return ms
    return dev.내림(pm, (B, 64), f32)[:격자], dev.내림(pl, (B, 64), f32)[:격자], dev.내림(po, (B, 64, 128), f32)[:격자]


def gpu(출력, 씨):
    r = np.random.default_rng(씨)
    dev = 장치()
    print("장치:", dev.정보, flush=True)
    m1 = dev.MB.모듈(ptx_mma())
    f1, fc = dev.MB.함수(m1, "mma1"), dev.MB.함수(m1, "mmachain")
    f2 = dev.MB.함수(dev.MB.모듈(ptx_wgmma()), "wgmma1")
    f5 = dev.MB.함수(dev.MB.모듈(ptx_tile1()), "tile1")
    f6 = dev.MB.함수(dev.MB.모듈(ptx_tileceil()), "tileceil")
    t0 = time.time()
    # (가)
    A1, B1, C1 = 문제들(r, T가, 16, 8, 16)
    D1 = mma돌림(dev, f1, A1, B1, C1)
    # (나)
    A2, B2, C2 = 문제들(r, T나, 64, 64, 16)
    a2, b2 = 공유배치(A2), 공유배치(np.ascontiguousarray(B2.transpose(0, 2, 1)))
    행, 열 = wgmma조각자리()
    c2 = np.ascontiguousarray(C2[:, 행, 열])
    pa, pb, pc = dev.올림(a2), dev.올림(b2), dev.올림(c2)
    pd = dev.빈(c2.nbytes)
    dev.띄움(f2, T나, 128, [P(pa), P(pb), P(pc), P(pd)])
    d2 = dev.내림(pd, c2.shape, f32)
    D2 = np.zeros_like(C2)
    D2[:, 행, 열] = d2
    # (다)
    Ad = A2.reshape(T나, 4, 16, 16)
    Bd = B2.reshape(T나, 16, 8, 8).transpose(0, 2, 1, 3)
    Cd = C2.reshape(T나, 4, 16, 8, 8).transpose(0, 1, 3, 2, 4)
    A3 = np.ascontiguousarray(np.broadcast_to(Ad[:, :, None], (T나, 4, 8, 16, 16))).reshape(-1, 16, 16)
    B3 = np.ascontiguousarray(np.broadcast_to(Bd[:, None], (T나, 4, 8, 16, 8))).reshape(-1, 16, 8)
    C3 = np.ascontiguousarray(Cd).reshape(-1, 16, 8)
    D3 = mma돌림(dev, f1, A3, B3, C3).reshape(T나, 4, 8, 16, 8).transpose(0, 1, 3, 2, 4).reshape(T나, 64, 64)
    # (라) — 깊이 128 의 사슬, 짝 워프는 A 의 행 0 과 B 가 같다
    A4 = np.zeros((W라, S라, 16, 16), np.uint16)
    B4 = np.zeros((W라, S라, 16, 8), np.uint16)
    for p in range(W라 // 2):
        종 = ("넓음", "좁음", "특수")[p % 3]
        A4[2 * p], B4[2 * p] = f16무작위(r, (S라, 16, 16), 종), f16무작위(r, (S라, 16, 8), 종)
        A4[2 * p + 1] = f16무작위(r, (S라, 16, 16), 종)
        A4[2 * p + 1, :, 0, :] = A4[2 * p, :, 0, :]
        B4[2 * p + 1] = B4[2 * p]
    a4, b4, _ = mma조각(A4.reshape(-1, 16, 16), B4.reshape(-1, 16, 8), np.zeros((W라 * S라, 16, 8), f32))
    pa, pb = dev.올림(a4), dev.올림(b4)
    pd = dev.빈(W라 * 32 * 16)
    dev.띄움(fc, -(-W라 * 32 // 128), 128, [P(pa), P(pb), P(pd), S라, W라])
    D4 = mma결과(dev.내림(pd, (W라, 32, 4), f32))
    # (마) — 타일 커널
    Q5, K5, Vt5, P05, T05, NK5 = 타일입력(r, W마)
    ps = [dev.올림(x) for x in (Q5, K5, Vt5, P05, T05, NK5)]
    pm, pl, pu = dev.빈(W마 * 64), dev.빈(W마 * 64), dev.빈(W마 * 16 * 128 * 4)
    dev.띄움(f5, -(-W마 * 32 // 128), 128, [P(p) for p in ps] + [P(pm), P(pl), P(pu), W마])
    M5, L5, U5 = dev.내림(pm, (W마, 16), f32), dev.내림(pl, (W마, 16), f32), dev.내림(pu, (W마, 16, 128), f32)
    print(f"비트 시험 GPU {time.time() - t0:.1f} 초", flush=True)
    # (바) — 천장 커널: R = 1 · 2 의 출력(모드 섞음), 처리율(다 보임)
    SM = dev.정보["sm"]
    자료6 = 천장입력(r, 2 * SM, (0, 1, 2))
    M6, L6, O6 = 천장돌림(dev, f6, 자료6, 1, 2 * SM)
    M6b, L6b, O6b = 천장돌림(dev, f6, 자료6, 2, 2 * SM)
    자료7 = 천장입력(r, 4 * SM, (0,))
    천장 = {"sm": SM, "블록마다 타일": "질의 64 × 키 64", "8,192 프롬프트의 타일(Qwen3-8B)": 9510912, "SM 마다 블록": {}}
    for n in (1, 2, 3, 4):
        격자 = SM * n
        R = 64
        ms = 천장돌림(dev, f6, 자료7, R, 격자, 시간=True)
        R = max(1, int(R * 200.0 / max(ms, 0.01)))
        시간들 = sorted(천장돌림(dev, f6, 자료7, R, 격자, 시간=True) for _ in range(3))
        ms = 시간들[1]
        율 = 격자 * R / (ms / 1000.0)
        천장["SM 마다 블록"][str(n)] = {"격자": 격자, "R": R, "ms": ms, "타일/초": 율, "8,192 어텐션 셈 초": 9510912 / 율}
        print(f"  천장 SM 마다 블록 {n}: {율 / 1e6:.1f} M 타일/초 · 8,192 어텐션 {9510912 / 율:.3f} 초 ({ms:.1f} ms · R {R})", flush=True)
    print(f"GPU 모두 {time.time() - t0:.1f} 초", flush=True)
    np.savez_compressed(출력, A1=A1, B1=B1, C1=C1, D1=D1, A2=A2, B2=B2, C2=C2, D2=D2, D3=D3, A4=A4, B4=B4, D4=D4,
                        Q5=Q5, K5=K5, Vt5=Vt5, P05=P05, T05=T05, NK5=NK5, M5=M5, L5=L5, U5=U5,
                        Q6=자료6[0], K6=자료6[1], V6=자료6[2], P06=자료6[3], T06=자료6[4], NK6=자료6[5], M6=M6, L6=L6, O6=O6,
                        M6b=M6b, L6b=L6b, O6b=O6b, 장치=json.dumps(dev.정보, ensure_ascii=False), 천장=json.dumps(천장, ensure_ascii=False))


# ── 참조와 견주기 ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def 비트차(a, b):
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    return int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))


def 비트보기(a, b, n=5):
    a, b = np.asarray(a, f32), np.asarray(b, f32)
    ia, ib = a.view(np.uint32), b.view(np.uint32)
    자리 = np.argwhere(ia != ib)[:n]
    return [{"자리": [int(x) for x in p], "하드웨어": f"{int(ia[tuple(p)]):08x}", "참조": f"{int(ib[tuple(p)]):08x}"} for p in 자리]


def fp64차(A, B, C, D):
    a, b = f16값(A), f16값(B)
    ref = np.einsum("tmk,tkn->tmn", a, b) + C.astype(np.float64)
    크기 = np.einsum("tmk,tkn->tmn", np.abs(a), np.abs(b)) + np.abs(C.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.abs(D.astype(np.float64) - ref).max(axis=(1, 2)) / np.maximum(크기.max(axis=(1, 2)), 1e-300)
    return float(np.nanmax(q))


def 참조곱(C_, A, B, Cc, 청크):
    """문제마다 D = A · B + C 를 칸마다 텐서곱합 한 번(계열 H, F16)으로 — A [T][M][16] · B [T][16][N] · C [T][M][N]."""
    out = []
    for i in range(0, A.shape[0], 청크):
        a, b, c = A[i:i + 청크], B[i:i + 청크], Cc[i:i + 청크]
        T, M, K = a.shape
        N = b.shape[2]
        av = np.broadcast_to(a[:, :, None, :], (T, M, N, K))
        bv = np.broadcast_to(b.transpose(0, 2, 1)[:, None, :, :], (T, M, N, K))
        out.append(C_.텐서곱합(av, bv, c, "H", "f16"))
    return np.concatenate(out)


def 타일참조(C_, q16, k16, v16, p0, t0, nk, 행수):
    """질의 행수 개(위치 p0 …) × 키 타일 [t0, t0 + nk) 의 (m, l, U) — 정수계약._조각몫F16(계열 H). q16 [행수][128] · k16 · v16 [64][128] F16 비트."""
    n = t0 + nk
    L = max(p0 + 행수, t0 + 64)
    qb = np.zeros((L, 128), np.uint16)
    kb = np.zeros((L, 128), np.uint16)
    vb = np.zeros((L, 128), np.uint16)
    qb[p0:p0 + 행수] = q16
    kb[t0:t0 + 64] = k16
    vb[t0:t0 + 64] = v16
    return C_._조각몫F16(qb, kb, vb, np.arange(p0, p0 + 행수), t0, n, "H")


def 참조(입력, 출력, 계약폴더, mmasim폴더):
    sys.path.insert(0, 계약폴더)
    import 정수계약 as C_                               # noqa: E402
    z = np.load(입력)
    v = {k: z[k] for k in z.files}                      # 한 번만 푼다(압축 npz 의 z["…"] 는 꺼낼 때마다 다시 푼다)
    t0 = time.time()
    결과 = {"장치": json.loads(str(v["장치"])), "천장": json.loads(str(v["천장"]))}
    R1 = 참조곱(C_, v["A1"], v["B1"], v["C1"], 256)
    R2 = 참조곱(C_, v["A2"], v["B2"], v["C2"], 8)
    d = np.zeros((W라, 16, 8), f32)
    for s in range(S라):
        d = 참조곱(C_, v["A4"][:, s], v["B4"][:, s], d, 128)
    R4 = d
    D4 = v["D4"]
    결과["가 mma.sync 한 번 — 하드웨어 대 참조"] = {"출력": int(R1.size), "다른 비트": 비트차(v["D1"], R1), "fp64 상대 차 최대": fp64차(v["A1"], v["B1"], v["C1"], v["D1"])}
    결과["나 wgmma 한 번 — 하드웨어 대 참조"] = {"출력": int(R2.size), "다른 비트": 비트차(v["D2"], R2), "fp64 상대 차 최대": fp64차(v["A2"], v["B2"], v["C2"], v["D2"])}
    결과["다 wgmma 대 mma.sync(같은 입력)"] = {"출력": int(v["D2"].size), "다른 비트": 비트차(v["D2"], v["D3"])}
    결과["라 사슬(깊이 128) — 하드웨어 대 참조"] = {"출력": int(R4.size), "다른 비트": 비트차(D4, R4)}
    결과["라 행 0 — 짝 워프끼리"] = {"출력": int(D4[0::2, 0].size), "다른 비트": 비트차(D4[0::2, 0], D4[1::2, 0])}
    결과["라 행 1 ~ 15 — 짝 워프끼리(달라야 정상)"] = {"출력": int(D4[0::2, 1:].size), "다른 비트": 비트차(D4[0::2, 1:], D4[1::2, 1:])}
    print(f"가 ~ 라 {time.time() - t0:.0f} 초", flush=True)
    # (마)
    차 = {"m": 0, "l": 0, "U": 0}
    보기 = []
    for w in range(W마):
        m, l, U = 타일참조(C_, v["Q5"][w], v["K5"][w], v["Vt5"][w].T, int(v["P05"][w]), int(v["T05"][w]), int(v["NK5"][w]), 16)
        for 이름, 하, 참 in (("m", v["M5"][w], m), ("l", v["L5"][w], l), ("U", v["U5"][w], U)):
            k = 비트차(하, 참)
            차[이름] += k
            if k and len(보기) < 5:
                보기.append({"타일": w, "칸": 이름, "모드": w % 4, "보기": 비트보기(하, 참, 2)})
    결과["마 타일 커널(1,024) — 하드웨어 대 참조 _조각몫F16"] = {"m · l 출력": 2 * W마 * 16, "U 출력": W마 * 16 * 128, "다른 비트": 차, "보기": 보기}
    print(f"마 {time.time() - t0:.0f} 초", flush=True)
    # (바) R = 1 · 2
    차1 = {"M": 0, "L": 0, "O": 0}
    차2 = {"M": 0, "L": 0, "O": 0}
    보기 = []
    for b in range(v["Q6"].shape[0]):
        m, l, U = 타일참조(C_, v["Q6"][b], v["K6"][b], v["V6"][b], int(v["P06"][b]), int(v["T06"][b]), int(v["NK6"][b]), 64)
        하나 = C_.지수2(C_.빼기(m, m))                                     # 같은 타일을 두 번 — 가 = 나 = 지수2(0)
        l2 = C_.fma32(l, 하나, C_.곱(l, 하나))
        U2 = C_.fma32(U, 하나[:, None], C_.곱(U, 하나[:, None]))
        for 사전, 하들, 참들 in ((차1, (v["M6"][b], v["L6"][b], v["O6"][b]), (m, l, U)), (차2, (v["M6b"][b], v["L6b"][b], v["O6b"][b]), (m, l2, U2))):
            for 이름, 하, 참 in zip(("M", "L", "O"), 하들, 참들):
                k = 비트차(하, 참)
                사전[이름] += k
                if k and len(보기) < 5:
                    보기.append({"블록": b, "칸": 이름, "R": 1 if 사전 is 차1 else 2, "보기": 비트보기(하, 참, 2)})
    결과["바 천장 커널 R = 1 — 하드웨어 대 참조"] = {"블록": int(v["Q6"].shape[0]), "다른 비트": 차1}
    결과["바 천장 커널 R = 2(같은 타일을 두 번 병합) — 하드웨어 대 참조"] = {"다른 비트": 차2, "보기": 보기}
    print(f"바 {time.time() - t0:.0f} 초", flush=True)
    if mmasim폴더:                                                      # 진단(판정 아님) — MMA-Sim 의 Hopper f16 모델과도
        try:
            결과["(진단) MMA-Sim Hopper f16 대 하드웨어"] = _mmasim견줌(mmasim폴더, v)
        except Exception as e:                                          # noqa: BLE001 — 진단은 실패해도 판정을 막지 않는다
            결과["(진단) MMA-Sim Hopper f16 대 하드웨어"] = {"실패": str(e)[:500]}
    천 = 결과["천장"]["SM 마다 블록"]
    최고 = max(천.values(), key=lambda x: x["타일/초"])
    결과["판정"] = {"가": 결과["가 mma.sync 한 번 — 하드웨어 대 참조"]["다른 비트"] == 0,
                 "나": 결과["나 wgmma 한 번 — 하드웨어 대 참조"]["다른 비트"] == 0,
                 "다": 결과["다 wgmma 대 mma.sync(같은 입력)"]["다른 비트"] == 0,
                 "라": 결과["라 사슬(깊이 128) — 하드웨어 대 참조"]["다른 비트"] == 0 and 결과["라 행 0 — 짝 워프끼리"]["다른 비트"] == 0,
                 "마": sum(차.values()) == 0,
                 "바 비트": sum(차1.values()) == 0 and sum(차2.values()) == 0,
                 "바 천장 — 8,192 어텐션 셈 초(가장 빠른 블록 수)": 최고["8,192 어텐션 셈 초"],
                 "바 천장 0.31 초 이하": 최고["8,192 어텐션 셈 초"] <= 0.31}
    결과["참조 초"] = round(time.time() - t0, 1)
    print(json.dumps(결과, ensure_ascii=False, indent=1), flush=True)
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def _mmasim견줌(폴더, v):
    sys.path.insert(0, 폴더)
    import types
    import torch                                                         # noqa: E402
    sys.modules.setdefault("mmasim.arithmetic.fma", types.ModuleType("mmasim.arithmetic.fma"))   # bf16비트.py 와 같은 까닭
    from mmasim.nv_ptx import MMA as SimMMA                              # noqa: E402
    mma = SimMMA("Hopper", "m16n8k16.f32.f16.f16.f32")

    def th(u):
        return torch.from_numpy(np.ascontiguousarray(u).astype(np.int16)).view(torch.float16)
    A1, B1, C1, D1 = v["A1"], v["B1"], v["C1"], v["D1"]
    n = 64
    다름 = sum(비트차(mma(th(A1[t]), th(B1[t]), torch.from_numpy(np.ascontiguousarray(C1[t], f32))).numpy(), D1[t]) for t in range(n))
    return {"가의 앞 문제": n, "출력": n * 128, "다른 비트": int(다름)}


# ── 흉내(GPU 없이): 타일 커널의 레지스터 셈을 numpy 로 — 배치 · 조각 · 셔플 · 짝 묶기를 참조와 견준다 ──────────────────────────────────────

def _읽32(바이트, 자리):
    """바이트 배열의 자리(배열)에서 32 비트 낱말 — (아래 반쪽, 위 반쪽) uint16."""
    lo = 바이트[자리].astype(np.uint16) | (바이트[자리 + 1].astype(np.uint16) << 8)
    hi = 바이트[자리 + 2].astype(np.uint16) | (바이트[자리 + 3].astype(np.uint16) << 8)
    return lo, hi


def _MMA흉내(C_, a, b, c):
    """레인 32 개의 조각으로 mma m16n8k16 — a [32][4] (lo, hi) · b [32][2] (lo, hi) · c [32][4] f32 → d [32][4]. PTX ISA 의 배치로 행렬을 되짓고
    칸마다 텐서곱합(계열 H, F16)."""
    l = np.arange(32)
    g, t = l // 4, l % 4
    A = np.zeros((16, 16), np.uint16)
    B = np.zeros((16, 8), np.uint16)
    Cm = np.zeros((16, 8), f32)
    for i, (dr, dc) in enumerate(((0, 0), (8, 0), (0, 8), (8, 8))):
        A[g + dr, 2 * t + dc], A[g + dr, 2 * t + dc + 1] = a[i][0], a[i][1]
    for i, dk in enumerate((0, 8)):
        B[2 * t + dk, g], B[2 * t + dk + 1, g] = b[i][0], b[i][1]
    for i, (dr, dc) in enumerate(((0, 0), (0, 1), (8, 0), (8, 1))):
        Cm[g + dr, 2 * t + dc] = c[i]
    D = C_.텐서곱합(np.broadcast_to(A[:, None, :], (16, 8, 16)), np.broadcast_to(B.T[None, :, :], (16, 8, 16)), Cm, "H", "f16")
    return [D[g, 2 * t], D[g, 2 * t + 1], D[g + 8, 2 * t], D[g + 8, 2 * t + 1]]


def _소프트흉내(C_, s, lim, 가림):
    """s [32칸][32레인] 점수(MMA 출력) → (m [2][32], e [32][32], l [2][32], pa [16] (lo, hi)) — _소프트줄 · _지수와합줄 과 같은 차례."""
    s = [C_.곱(x, C_.점수눈금2) for x in s]
    if 가림:
        s = [np.where(lim[(k & 3) >> 1] >= 8 * (k >> 2) + (k & 1), s[k], f32(-3.0e38)).astype(f32) for k in range(32)]
    m = []
    for h in range(2):
        칸 = [4 * j + 2 * h + e for j in range(8) for e in range(2)]
        mm = np.max(np.stack([s[k] for k in 칸]), 0)
        for 짝 in (1, 2):
            mm = np.maximum(mm, mm[np.arange(32) ^ 짝])
        m.append(mm.astype(f32))
    e = []
    for k in range(32):
        h = (k & 3) >> 1
        x = C_.지수2(C_.빼기(s[k], m[h]))
        if 가림:
            x = np.where(lim[h] >= 8 * (k >> 2) + (k & 1), x, f32(0)).astype(f32)
        e.append(x)
    l = []
    for h in range(2):
        li = np.zeros(32, np.int64)
        for k in range(32):
            if (k & 3) >> 1 == h:
                li += np.rint((e[k] * f32(8388608.0)).astype(f32)).astype(np.int64)
        for 짝 in (1, 2):
            li = li + li[np.arange(32) ^ 짝]
        l.append((li.astype(f32) * f32(2.0 ** -23)).astype(f32))
    pa = []
    for i in range(4):
        for lo, hi in ((8 * i, 8 * i + 1), (8 * i + 2, 8 * i + 3), (8 * i + 4, 8 * i + 5), (8 * i + 6, 8 * i + 7)):
            pa.append((C_.F16로(e[lo]), C_.F16로(e[hi])))
    return m, e, l, pa


def _가림흉내(p0, t0, nk):
    l = np.arange(32)
    g, t = l // 4, l % 4
    return [np.minimum(p0 + g + 8 * h - t0, nk - 1) - 2 * t for h in range(2)]


def tile1흉내(C_, Q, K, Vt, p0, t0, nk):
    """tile1 의 한 워프 — PTX 와 같은 바이트 자리(q자리 · k자리 · v자리)로 조각을 읽고 같은 차례로 셈한 (m [16], l [16], U [16][128])."""
    l = np.arange(32)
    g, t = l // 4, l % 4
    qb, kb, vb = Q.view(np.uint8).ravel(), K.view(np.uint8).ravel(), Vt.view(np.uint8).ravel()
    q바, k바, v바 = g * 256 + t * 4, g * 256 + t * 4, g * 128 + t * 4
    qa = [[_읽32(qb, q바 + q자리(kk, i)) for i in range(4)] for kk in range(8)]
    s = [None] * 32
    for j in range(8):
        c = [np.zeros(32, f32)] * 4
        for kk in range(8):
            c = _MMA흉내(C_, qa[kk], [_읽32(kb, k바 + k자리(j, kk, b)) for b in range(2)], c)
        for cc in range(4):
            s[4 * j + cc] = c[cc]
    m, e, ll, pa = _소프트흉내(C_, s, _가림흉내(p0, t0, nk), True)
    U = np.zeros((16, 128), f32)
    for dn in range(16):
        c = [np.zeros(32, f32)] * 4
        for i in range(4):
            c = _MMA흉내(C_, pa[4 * i:4 * i + 4], [_읽32(vb, v바 + v자리(dn, i, b)) for b in range(2)], c)
        U[g, 8 * dn + 2 * t], U[g, 8 * dn + 2 * t + 1], U[g + 8, 8 * dn + 2 * t], U[g + 8, 8 * dn + 2 * t + 1] = c
    M = np.zeros(16, f32)
    Lr = np.zeros(16, f32)
    M[g], M[g + 8], Lr[g], Lr[g + 8] = m[0], m[1], ll[0], ll[1]
    return M, Lr, U


def _ldmatrix흉내(공유, 주소, 뒤집기):
    """ldmatrix x4(.trans) — 주소 [32] 바이트(레인 l 이 행렬 l >> 3 의 행 l & 7). → 레지스터 넷 [4] (lo, hi) [32]."""
    l = np.arange(32)
    out = []
    for i in range(4):
        if not 뒤집기:
            자리 = 주소[8 * i + (l >> 2)] + 4 * (l & 3)
            out.append(_읽32(공유, 자리))
        else:
            a0 = 주소[8 * i + 2 * (l & 3)] + 2 * (l >> 2)
            a1 = 주소[8 * i + 2 * (l & 3) + 1] + 2 * (l >> 2)
            lo = 공유[a0].astype(np.uint16) | (공유[a0 + 1].astype(np.uint16) << 8)
            hi = 공유[a1].astype(np.uint16) | (공유[a1 + 1].astype(np.uint16) << 8)
            out.append((lo, hi))
    return out


def tileceil흉내(C_, Q, K, V, p0, t0, nk, R):
    """tileceil 의 한 블록(워프 넷) — 엇갈린 공유 메모리 · ldmatrix · 같은 차례의 병합. → (M [64], L [64], O [64][128])."""
    공K = np.zeros(16384, np.uint8)
    공V = np.zeros(16384, np.uint8)
    kb, vb = K.view(np.uint8).reshape(64, 256), V.view(np.uint8).reshape(64, 256)
    for 행 in range(64):
        for 칸 in range(16):
            공K[엇갈림(행, 칸):엇갈림(행, 칸) + 16] = kb[행, 16 * 칸:16 * 칸 + 16]
            공V[엇갈림(행, 칸):엇갈림(행, 칸) + 16] = vb[행, 16 * 칸:16 * 칸 + 16]
    가림 = bool(p0 < t0 + 63 or nk < 64)
    l = np.arange(32)
    g, t = l // 4, l % 4
    Mo = np.zeros(64, f32)
    Lo = np.zeros(64, f32)
    Oo = np.zeros((64, 128), f32)
    for wi in range(4):
        qb = Q[16 * wi:16 * wi + 16].view(np.uint8).ravel()
        q바 = g * 256 + t * 4
        qa = [[_읽32(qb, q바 + q자리(kk, i)) for i in range(4)] for kk in range(8)]
        lim = _가림흉내(p0 + 16 * wi, t0, nk)
        M = [np.full(32, f32(-3.0e38), f32)] * 2
        Lc = [np.zeros(32, f32)] * 2
        O = [np.zeros(32, f32) for _ in range(64)]
        for _ in range(R):
            s = [None] * 32
            for j in range(8):
                c = [np.zeros(32, f32)] * 4
                for kp in range(4):
                    kr = _ldmatrix흉내(공K, np.array([k행렬주소(x, j, kp) for x in range(32)]), False)
                    c = _MMA흉내(C_, qa[2 * kp], kr[0:2], c)
                    c = _MMA흉내(C_, qa[2 * kp + 1], kr[2:4], c)
                for cc in range(4):
                    s[4 * j + cc] = c[cc]
            m, e, ll, pa = _소프트흉내(C_, s, lim, 가림)
            M2 = [np.maximum(M[h], m[h]).astype(f32) for h in range(2)]
            al = [C_.지수2(C_.빼기(M[h], M2[h])) for h in range(2)]
            be = [C_.지수2(C_.빼기(m[h], M2[h])) for h in range(2)]
            Lc = [C_.fma32(ll[h], be[h], C_.곱(Lc[h], al[h])) for h in range(2)]
            M = M2
            for dp in range(8):
                u = [[np.zeros(32, f32)] * 4 for _ in range(2)]
                for i in range(4):
                    vr = _ldmatrix흉내(공V, np.array([v행렬주소(x, dp, i) for x in range(32)]), True)
                    for e2 in range(2):
                        u[e2] = _MMA흉내(C_, pa[4 * i:4 * i + 4], vr[2 * e2:2 * e2 + 2], u[e2])
                for e2 in range(2):
                    for c in range(4):
                        o = 4 * (2 * dp + e2) + c
                        O[o] = C_.fma32(u[e2][c], be[c >> 1], C_.곱(O[o], al[c >> 1]))
        r0 = 16 * wi
        Mo[r0 + g], Mo[r0 + g + 8], Lo[r0 + g], Lo[r0 + g + 8] = M[0], M[1], Lc[0], Lc[1]
        for dn in range(16):
            Oo[r0 + g, 8 * dn + 2 * t], Oo[r0 + g, 8 * dn + 2 * t + 1] = O[4 * dn], O[4 * dn + 1]
            Oo[r0 + g + 8, 8 * dn + 2 * t], Oo[r0 + g + 8, 8 * dn + 2 * t + 1] = O[4 * dn + 2], O[4 * dn + 3]
    return Mo, Lo, Oo


def 흉내(계약폴더, 수=8):
    sys.path.insert(0, 계약폴더)
    import 정수계약 as C_                               # noqa: E402
    상 = {"kcs": C_.점수눈금2, "kc5": C_._k2[0], "kc4": C_._k2[1], "kc3": C_._k2[2], "kc2": C_._k2[3], "kc1": C_._k2[4], "kneg": f32(-3.0e38)}
    다른상수 = [n for n, x in 상.items() if int(np.float32(x).view(np.uint32)) != K비트[n]]
    r = np.random.default_rng(7)
    차 = 0
    t0 = time.time()
    Q5, K5, Vt5, P05, T05, NK5 = 타일입력(r, 수)
    for w in range(수):
        하 = tile1흉내(C_, Q5[w], K5[w], Vt5[w], int(P05[w]), int(T05[w]), int(NK5[w]))
        참 = 타일참조(C_, Q5[w], K5[w], Vt5[w].T, int(P05[w]), int(T05[w]), int(NK5[w]), 16)
        차 += sum(비트차(a, b) for a, b in zip(하, 참))
    print(f"흉내 tile1 {수} 타일(모드 0 ~ 3) 대 참조: 다른 비트 {차} · {time.time() - t0:.0f} 초", flush=True)
    차2 = 0
    자료 = 천장입력(r, 3, (0, 1, 2))
    for b in range(3):
        Q, K, V, p0, t0_, nk = (x[b] for x in 자료)
        m, l, U = 타일참조(C_, Q, K, V, int(p0), int(t0_), int(nk), 64)
        for R in (1, 2):
            하 = tileceil흉내(C_, Q, K, V, int(p0), int(t0_), int(nk), R)
            if R == 1:
                참 = (m, l, U)
            else:
                하나 = C_.지수2(C_.빼기(m, m))
                참 = (m, C_.fma32(l, 하나, C_.곱(l, 하나)), C_.fma32(U, 하나[:, None], C_.곱(U, 하나[:, None])))
            차2 += sum(비트차(a, b_) for a, b_ in zip(하, 참))
    print(f"흉내 tileceil 3 블록(다 보임 · 대각 · 글 끝) × R = 1 · 2 대 참조: 다른 비트 {차2} · {time.time() - t0:.0f} 초", flush=True)
    print(f"상수(PTX 의 비트 = 정수계약): {'같음' if not 다른상수 else '다름 ' + str(다른상수)}", flush=True)
    return 차 == 0 and 차2 == 0 and not 다른상수


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("명령", choices=["gpu", "참조", "ptx", "흉내"])
    ap.add_argument("경로들", nargs="*")
    ap.add_argument("--씨", type=int, default=1)
    ap.add_argument("--계약", default=os.path.join(HERE, "..", "..", "계약"))
    ap.add_argument("--mmasim", default="")
    a = ap.parse_args()
    if a.명령 == "ptx":
        os.makedirs(a.경로들[0], exist_ok=True)
        for 이름, 글 in (("f16_mma", ptx_mma()), ("f16_wgmma", ptx_wgmma()), ("f16_tile1", ptx_tile1()), ("f16_tileceil", ptx_tileceil())):
            open(os.path.join(a.경로들[0], 이름 + ".ptx"), "w", newline="\n").write(글)
    elif a.명령 == "gpu":
        gpu(a.경로들[0], a.씨)
    elif a.명령 == "참조":
        참조(a.경로들[0], a.경로들[1], a.계약, a.mmasim)
    else:
        sys.exit(0 if 흉내(a.계약) else 1)


if __name__ == "__main__":
    main()
