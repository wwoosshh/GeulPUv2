#!/usr/bin/env python3
"""BF16 행렬곱 B0 — 텐서 코어 bf16 MMA 의 비트(문서/BF16행렬곱.md 의 'B0 — 판단 기준', 2026-12-08 — 측정 전에 적음).

손으로 쓴 PTX 를 CUDA 드라이버로 부르고(nvcc 없음 — mmabench.py 의 꼴), 같은 입력을 공개 비트 모델 MMA-Sim(MIT — github.com/microsoft/MMA-Sim,
`mmasim` 의 파이썬 소스, torch)의 Hopper 모델로 계산해 비트로 견준다.

  python3 bf16비트.py gpu  <출력.npz> [--씨 1]          입력을 만들고 GPU 에서 셈(H100 — sm_90a)
  python3 bf16비트.py 모델 <입력.npz> <결과.json> --mmasim <mmasim 이 든 폴더>
  python3 bf16비트.py ptx  <폴더>                        PTX 만 쓴다(ptxas 확인용)

시험(판단 기준의 번호):
  (가) mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 한 번 × 4,096 — 하드웨어 = 모델
  (나) wgmma.mma_async m64n64k16.f32.bf16.bf16 한 번(scale-d 1 — D = A·B + C) × 1,024 — 하드웨어 = 모델
  (다) (나)의 입력을 m16n8k16 32 개로 나눠 mma.sync 로 — wgmma 의 출력 = mma.sync 의 출력
  (라) 깊이 4,096(묶음 256)의 mma.sync 사슬 × 워프 64 — 하드웨어 = 모델의 사슬, 짝 워프(2p · 2p+1)는 A 의 행 0 과 B 가 같고 다른 행이 달라
       행 0 의 출력이 같아야 한다
  덧붙여 하드웨어 대 fp64(A·B + C)의 상대 차 — 조각 배치를 잘못 짰으면 여기서 크게 드러난다(모델과의 작은 비트 차와 구별).
입력의 bf16 은 비트 패턴(uint16)으로 만든다: 지수가 넓은 무작위 · 좁은 무작위 · 상쇄되는 곱 · 0 · −0 · 비정규수 · 큰 값 · c 가 곱보다 아주 크거나
작은 것. NaN · 무한은 넣지 않는다(곱은 2¹²⁰ 아래).
"""
import argparse
import ctypes
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
T가, T나, W라, S라 = 4096, 1024, 64, 256


# ── 입력 ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────

def bf16무작위(r, 모양, 종류):
    """bf16 비트 패턴(uint16) — 종류: 넓음(지수 ±40) · 좁음(±3) · 특수 섞음(0 · −0 · 비정규수 · 큰 값 10 %씩)."""
    n = int(np.prod(모양))
    부호 = r.integers(0, 2, n).astype(np.uint32) << 15
    가수 = r.integers(0, 128, n).astype(np.uint32)
    if 종류 == "좁음":
        지수 = 127 + r.integers(-3, 4, n)
    else:
        지수 = 127 + r.integers(-40, 41, n)
    v = 부호 | (지수.astype(np.uint32) << 7) | 가수
    if 종류 == "특수":
        k = r.random(n)
        v = np.where(k < 0.1, 0, v)
        v = np.where((k >= 0.1) & (k < 0.2), 0x8000, v)
        v = np.where((k >= 0.2) & (k < 0.3), 부호 | r.integers(1, 128, n).astype(np.uint32), v)            # 비정규수
        v = np.where((k >= 0.3) & (k < 0.4), 부호 | ((127 + r.integers(50, 60, n)).astype(np.uint32) << 7) | 가수, v)   # 2⁵⁰ 남짓
    return v.astype(np.uint16).reshape(모양)


def f32무작위(r, 모양, 지수폭=60):
    n = int(np.prod(모양))
    부호 = r.integers(0, 2, n).astype(np.uint32) << 31
    지수 = (127 + r.integers(-지수폭, 지수폭 + 1, n)).astype(np.uint32)
    가수 = r.integers(0, 1 << 23, n).astype(np.uint32)
    return (부호 | (지수 << 23) | 가수).astype(np.uint32).view(np.float32).reshape(모양)


def bf16값(u):
    return (np.asarray(u, np.uint16).astype(np.uint32) << 16).view(np.float32)


def 문제들(r, T, M, N, K):
    """T 개의 (A [M][K], B [K][N] — bf16 비트, C [M][N] — f32). 문제마다 종류를 돌려 쓴다."""
    A = np.zeros((T, M, K), np.uint16)
    B = np.zeros((T, K, N), np.uint16)
    C = np.zeros((T, M, N), np.float32)
    for t in range(T):
        종 = t % 6
        if 종 in (0, 1, 2):
            A[t] = bf16무작위(r, (M, K), ("넓음", "좁음", "특수")[종])
            B[t] = bf16무작위(r, (K, N), ("넓음", "좁음", "특수")[종])
            C[t] = f32무작위(r, (M, N), 60 if 종 == 0 else 8)
        elif 종 == 3:                                   # 상쇄: k 짝마다 a 같고 b 는 부호만 반대(또는 끝 비트 하나 다름)
            A[t] = bf16무작위(r, (M, K), "좁음")
            b = bf16무작위(r, (K, N), "좁음")
            b[1::2] = b[0::2] ^ 0x8000
            흔 = r.random((K // 2, N)) < 0.5
            b[1::2] = np.where(흔, b[1::2] ^ 1, b[1::2])
            A[t][:, 1::2] = A[t][:, 0::2]
            B[t] = b
            C[t] = f32무작위(r, (M, N), 4)
        elif 종 == 4:                                   # c 가 곱보다 아주 크다
            A[t] = bf16무작위(r, (M, K), "좁음")
            B[t] = bf16무작위(r, (K, N), "좁음")
            C[t] = (f32무작위(r, (M, N), 2) * np.float32(2.0 ** 30)).astype(np.float32)
        else:                                           # c 가 0 · −0 · 비정규수 · 아주 작다
            A[t] = bf16무작위(r, (M, K), "넓음")
            B[t] = bf16무작위(r, (K, N), "넓음")
            c = np.zeros((M, N), np.uint32)
            k = r.random((M, N))
            c = np.where(k < 0.25, 0x80000000, c)
            c = np.where((k >= 0.25) & (k < 0.5), r.integers(1, 1 << 23, (M, N)).astype(np.uint32), c)
            c = np.where(k >= 0.75, f32무작위(r, (M, N), 2).view(np.uint32) - np.uint32(100 << 23), c)
            C[t] = c.astype(np.uint32).view(np.float32)
    return A, B, C


# ── 조각 배치 (호스트에서 짠다 — 커널은 읽고 쓰기만) ────────────────────────────────────────────────────────────────────────

def _쌍(lo, hi):
    return lo.astype(np.uint32) | (hi.astype(np.uint32) << 16)


def mma조각(A, B, C):
    """m16n8k16 의 조각(PTX ISA — g = 레인 / 4, t = 레인 % 4): A [T][16][16] · B [T][16][8] · C [T][16][8] →
    a [T][32][4] u32, b [T][32][2] u32, c [T][32][4] f32."""
    T = A.shape[0]
    l = np.arange(32)
    g, t = l // 4, l % 4
    a = np.stack([_쌍(A[:, g, 2 * t], A[:, g, 2 * t + 1]), _쌍(A[:, g + 8, 2 * t], A[:, g + 8, 2 * t + 1]),
                  _쌍(A[:, g, 2 * t + 8], A[:, g, 2 * t + 9]), _쌍(A[:, g + 8, 2 * t + 8], A[:, g + 8, 2 * t + 9])], 2)
    b = np.stack([_쌍(B[:, 2 * t, g], B[:, 2 * t + 1, g]), _쌍(B[:, 2 * t + 8, g], B[:, 2 * t + 9, g])], 2)
    c = np.stack([C[:, g, 2 * t], C[:, g, 2 * t + 1], C[:, g + 8, 2 * t], C[:, g + 8, 2 * t + 1]], 2)
    return np.ascontiguousarray(a), np.ascontiguousarray(b), np.ascontiguousarray(c.astype(np.float32))


def mma결과(d):
    """d [T][32][4] f32 → D [T][16][8]."""
    T = d.shape[0]
    l = np.arange(32)
    g, t = l // 4, l % 4
    D = np.zeros((T, 16, 8), np.float32)
    D[:, g, 2 * t] = d[:, :, 0]
    D[:, g, 2 * t + 1] = d[:, :, 1]
    D[:, g + 8, 2 * t] = d[:, :, 2]
    D[:, g + 8, 2 * t + 1] = d[:, :, 3]
    return D


def 공유배치(X):
    """wgmma 의 공유 메모리(틀 없음 — MMA-Sim 의 wgmma_pack_operand): X [T][행][16] bf16(K 가 이어진 행) → [T][행 · 32] 바이트,
    자리 (행 / 8) · 256 + 반 · 128 + (행 % 8) · 16 + 바이트 ← 원래 행 · 32 + 반 · 16 + 바이트."""
    T, 행, K = X.shape
    src = X.reshape(T, 행, 2, 8).view(np.uint8).reshape(T, 행, 2, 16)        # [T][행][반][16 바이트]
    dst = src.reshape(T, 행 // 8, 8, 2, 16).transpose(0, 1, 3, 2, 4)           # [T][행/8][반][행%8][16]
    return np.ascontiguousarray(dst).reshape(T, 행 * 32)


def wgmma조각자리():
    """m64nNk16 f32 누산기(N = 64 — 칸 32): 스레드 tid(워프 · 레인), 칸 i → (행, 열) — MMA-Sim 의 wgmma_transfer_f32."""
    tid = np.arange(128)[:, None]
    i = np.arange(32)[None, :]
    w, l = tid // 32, tid % 32
    행 = w * 16 + (i % 4) // 2 * 8 + l // 4
    열 = i // 4 * 8 + l % 4 * 2 + i % 2
    return 행, 열


# ── PTX ──────────────────────────────────────────────────────────────────────────────────────────────────────────────────

MMA = "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"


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
  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {{{d}}}, %da, %db, %p3, 1, 1, 0, 0;
  wgmma.commit_group.sync.aligned;
  wgmma.wait_group.sync.aligned 0;
  add.u64 %rd15, %rd4, %rd13;
{st}
  ret;
}}
"""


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

    def 띄움(self, f, 격자, 블록, 인자들):
        값 = [ctypes.c_uint64(x) if isinstance(x, int) and x > 0xFFFFFFFF else ctypes.c_uint32(x) if isinstance(x, int) else x for x in 인자들]
        포 = (ctypes.c_void_p * len(값))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in 값])
        self.MB.확인(self.cu.cuLaunchKernel(f, 격자, 1, 1, 블록, 1, 1, 0, None, 포, None), "cuLaunchKernel")
        self.MB.확인(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")


def 포인터(x):
    return ctypes.c_uint64(x)


def gpu(출력, 씨):
    r = np.random.default_rng(씨)
    dev = 장치()
    print("장치:", dev.정보, flush=True)
    m1 = dev.MB.모듈(ptx_mma())
    f1, fc = dev.MB.함수(m1, "mma1"), dev.MB.함수(m1, "mmachain")
    m2 = dev.MB.모듈(ptx_wgmma())
    f2 = dev.MB.함수(m2, "wgmma1")
    t0 = time.time()
    # (가)
    A1, B1, C1 = 문제들(r, T가, 16, 8, 16)
    D1 = mma돌림(dev, f1, A1, B1, C1)
    # (나)
    A2, B2, C2 = 문제들(r, T나, 64, 64, 16)
    a2, b2 = 공유배치(A2), 공유배치(np.ascontiguousarray(B2.transpose(0, 2, 1)))   # B 는 [N][K] 로(K 가 이어진 행)
    행, 열 = wgmma조각자리()
    c2 = np.ascontiguousarray(C2[:, 행, 열])                                    # [T][128][32]
    pa, pb, pc = dev.올림(a2), dev.올림(b2), dev.올림(c2)
    pd = dev.빈(c2.nbytes)
    dev.띄움(f2, T나, 128, [포인터(pa), 포인터(pb), 포인터(pc), 포인터(pd)])
    d2 = dev.내림(pd, c2.shape, np.float32)
    D2 = np.zeros_like(C2)
    D2[:, 행, 열] = d2
    # (다) — (나)의 입력을 m16n8k16 32 개로
    Ad = A2.reshape(T나, 4, 16, 16)                                             # [T][mi][16][16]
    Bd = B2.reshape(T나, 16, 8, 8).transpose(0, 2, 1, 3)                        # [T][ni][16][8]
    Cd = C2.reshape(T나, 4, 16, 8, 8).transpose(0, 1, 3, 2, 4)                  # [T][mi][ni][16][8]
    A3 = np.ascontiguousarray(np.broadcast_to(Ad[:, :, None], (T나, 4, 8, 16, 16))).reshape(-1, 16, 16)
    B3 = np.ascontiguousarray(np.broadcast_to(Bd[:, None], (T나, 4, 8, 16, 8))).reshape(-1, 16, 8)
    C3 = np.ascontiguousarray(Cd).reshape(-1, 16, 8)
    D3 = mma돌림(dev, f1, A3, B3, C3).reshape(T나, 4, 8, 16, 8).transpose(0, 1, 3, 2, 4).reshape(T나, 64, 64)
    # (라) — 사슬, 짝 워프는 A 의 행 0 과 B 가 같다
    A4 = bf16무작위(r, (W라, S라, 16, 16), "넓음")
    B4 = bf16무작위(r, (W라, S라, 16, 8), "넓음")
    A4[1::2, :, 0, :] = A4[0::2, :, 0, :]
    B4[1::2] = B4[0::2]
    a4, b4, _ = mma조각(A4.reshape(-1, 16, 16), B4.reshape(-1, 16, 8), np.zeros((W라 * S라, 16, 8), np.float32))
    pa, pb = dev.올림(a4), dev.올림(b4)
    pd = dev.빈(W라 * 32 * 16)
    dev.띄움(fc, -(-W라 * 32 // 128), 128, [포인터(pa), 포인터(pb), 포인터(pd), S라, W라])
    D4 = mma결과(dev.내림(pd, (W라, 32, 4), np.float32))
    print(f"GPU {time.time() - t0:.1f} 초", flush=True)
    np.savez_compressed(출력, A1=A1, B1=B1, C1=C1, D1=D1, A2=A2, B2=B2, C2=C2, D2=D2, D3=D3, A4=A4, B4=B4, D4=D4,
                        장치=json.dumps(dev.정보, ensure_ascii=False))


def mma돌림(dev, f, A, B, C):
    a, b, c = mma조각(A, B, C)
    T = A.shape[0]
    pa, pb, pc = dev.올림(a), dev.올림(b), dev.올림(c)
    pd = dev.빈(c.nbytes)
    dev.띄움(f, -(-T * 32 // 128), 128, [포인터(pa), 포인터(pb), 포인터(pc), 포인터(pd), T])
    return mma결과(dev.내림(pd, c.shape, np.float32))


# ── 모델과 견주기 ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def 비트차(a, b):
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return int(np.count_nonzero(a.view(np.uint32) != b.view(np.uint32)))


def 비트보기(a, b, n=5):
    """다른 칸의 자리와 두 값의 비트(16 진) — 다섯까지."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ia, ib = a.view(np.uint32), b.view(np.uint32)
    자리 = np.argwhere(ia != ib)[:n]
    return [{"자리": [int(x) for x in p], "하드웨어": f"{int(ia[tuple(p)]):08x}", "모델": f"{int(ib[tuple(p)]):08x}"} for p in 자리]


def fp64차(A, B, C, D):
    """하드웨어 D 와 fp64 의 A·B + C 의 상대 차(행렬마다 |차| 최대 / (|A|·|B| + |C|) 최대) — 조각 배치가 틀리면 1 근처."""
    a, b = bf16값(A).astype(np.float64), bf16값(B).astype(np.float64)
    ref = np.matmul(a, b) + C.astype(np.float64)
    크기 = np.matmul(np.abs(a), np.abs(b)) + np.abs(C.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.abs(D.astype(np.float64) - ref).max(axis=(1, 2)) / np.maximum(크기.max(axis=(1, 2)), 1e-300)
    return float(np.nanmax(q))


def 모델(입력, 출력, mmasim폴더):
    sys.path.insert(0, mmasim폴더)
    import types
    import torch                                          # noqa: E402
    # MMA-Sim 의 arithmetic/fma.py 는 불러올 때 fp64 MMA 의 CPU 부품을 C++ 로 컴파일한다(torch cpp_extension — ninja 필요, 원격에 없다).
    # bf16 은 그 길을 쓰지 않으므로(sim.MMA 는 a 가 float64 일 때만 fma.MMA_FMA) 빈 모듈로 대신한다 — bf16 의 셈(fdpa.py)과 매개변수
    # 고르기(nv_ptx/sim.py)는 MMA-Sim 그대로다(2026-12-08 B0 — 첫 실행이 이 컴파일에서 멈춘 뒤).
    sys.modules.setdefault("mmasim.arithmetic.fma", types.ModuleType("mmasim.arithmetic.fma"))
    from mmasim.nv_ptx import MMA as SimMMA, WGMMA as SimWGMMA   # noqa: E402
    torch.set_num_threads(16)
    z = np.load(입력)
    # 배열은 한 번만 꺼낸다(압축 npz 의 z["…"] 는 꺼낼 때마다 배열 전체를 다시 푼다 — 첫 모델 실행이 15 분 제한에 걸린 까닭)
    A1, B1, C1, D1 = (z[k] for k in ("A1", "B1", "C1", "D1"))
    A2, B2, C2, D2, D3 = (z[k] for k in ("A2", "B2", "C2", "D2", "D3"))
    A4, B4, D4 = (z[k] for k in ("A4", "B4", "D4"))
    mma = SimMMA("Hopper", "m16n8k16.f32.bf16.bf16.f32")
    wg = SimWGMMA("Hopper", "m64n64k16.f32.bf16.bf16")

    def tb(u):
        return torch.from_numpy(np.ascontiguousarray(u).astype(np.int16)).view(torch.bfloat16)

    def tf(x):
        return torch.from_numpy(np.ascontiguousarray(x, np.float32))

    def 묶음(op, A, B, C, 청크):
        """MMA-Sim 의 __call__(A, B, C) 와 같은 벡터(a[m][n] = A 의 행 m, b[m][n] = B 의 열 n)를 문제 축을 앞에 둔 채 dpa 로 — 청크마다."""
        out = []
        for i in range(0, A.shape[0], 청크):
            a, b = tb(A[i:i + 청크]), tb(B[i:i + 청크])
            T, M, K = a.shape
            N = b.shape[2]
            av = a[:, :, None, :].expand(T, M, N, K)
            bv = b.transpose(1, 2)[:, None, :, :].expand(T, M, N, K)
            out.append(op.dpa(av, bv, tf(C[i:i + 청크])).numpy())
        return np.concatenate(out)

    t0 = time.time()
    M1 = 묶음(mma, A1, B1, C1, 512)
    M2 = 묶음(wg, A2, B2, C2, 16)
    # 묶어 넣은 것이 MMA-Sim 의 원래 호출(문제 하나씩)과 같은지 — 앞 8 문제씩
    낱 = [비트차(mma(tb(A1[t]), tb(B1[t]), tf(C1[t])).numpy(), M1[t]) for t in range(8)] + \
         [비트차(wg(tb(A2[t]), tb(B2[t]), tf(C2[t])).numpy(), M2[t]) for t in range(8)]
    d = np.zeros((A4.shape[0], 16, 8), np.float32)
    for s in range(A4.shape[1]):
        d = 묶음(mma, A4[:, s], B4[:, s], d, 64)
    M4 = d
    결과 = {
        "장치": json.loads(str(z["장치"])), "모델 초": round(time.time() - t0, 1),
        "묶음 대 낱 호출(앞 8 문제씩 — 0 이어야)": int(sum(낱)),
        "가 mma.sync 한 번 — 하드웨어 대 모델": {"출력": int(M1.size), "다른 비트": 비트차(D1, M1),
                                           "fp64 상대 차 최대": fp64차(A1, B1, C1, D1)},
        "나 wgmma 한 번 — 하드웨어 대 모델": {"출력": int(M2.size), "다른 비트": 비트차(D2, M2),
                                         "fp64 상대 차 최대": fp64차(A2, B2, C2, D2)},
        "다 wgmma 대 mma.sync(같은 입력)": {"출력": int(D2.size), "다른 비트": 비트차(D2, D3)},
        "라 사슬 — 하드웨어 대 모델": {"출력": int(M4.size), "다른 비트": 비트차(D4, M4)},
        "라 행 0 — 짝 워프끼리": {"출력": int(D4[0::2, 0].size), "다른 비트": 비트차(D4[0::2, 0], D4[1::2, 0])},
        "라 행 1 ~ 15 — 짝 워프끼리(달라야 정상)": {"출력": int(D4[0::2, 1:].size), "다른 비트": 비트차(D4[0::2, 1:], D4[1::2, 1:])},
    }
    결과["판정"] = {"가": 결과["가 mma.sync 한 번 — 하드웨어 대 모델"]["다른 비트"] == 0,
                 "나": 결과["나 wgmma 한 번 — 하드웨어 대 모델"]["다른 비트"] == 0,
                 "다": 결과["다 wgmma 대 mma.sync(같은 입력)"]["다른 비트"] == 0,
                 "라": 결과["라 사슬 — 하드웨어 대 모델"]["다른 비트"] == 0 and 결과["라 행 0 — 짝 워프끼리"]["다른 비트"] == 0,
                 "모델 묶음 = 낱 호출": 결과["묶음 대 낱 호출(앞 8 문제씩 — 0 이어야)"] == 0}
    결과["다른 비트의 보기(가 · 나 · 라 — 다섯까지)"] = {"가": 비트보기(D1, M1), "나": 비트보기(D2, M2), "라": 비트보기(D4, M4)}
    np.savez_compressed(os.path.splitext(출력)[0] + "_모델.npz", M1=M1, M2=M2, M4=M4)
    print(json.dumps(결과, ensure_ascii=False, indent=1), flush=True)
    json.dump(결과, open(출력, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("명령", choices=["gpu", "모델", "ptx"])
    ap.add_argument("경로들", nargs="+")
    ap.add_argument("--씨", type=int, default=1)
    ap.add_argument("--mmasim", default="")
    a = ap.parse_args()
    if a.명령 == "ptx":
        os.makedirs(a.경로들[0], exist_ok=True)
        open(os.path.join(a.경로들[0], "bf16_mma.ptx"), "w", newline="\n").write(ptx_mma())
        open(os.path.join(a.경로들[0], "bf16_wgmma.ptx"), "w", newline="\n").write(ptx_wgmma())
    elif a.명령 == "gpu":
        gpu(a.경로들[0], a.씨)
    else:
        모델(a.경로들[0], a.경로들[1], a.mmasim)


if __name__ == "__main__":
    main()
