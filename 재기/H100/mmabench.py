#!/usr/bin/env python3
"""텐서 코어 최고치 재기(#140 의 첫 측정) — 손으로 쓴 PTX 를 드라이버로 불러 한 명령의 처리량(TOPS · TFLOPS)을 잰다.

  python3 mmabench.py [--json 결과.json]

  mma_s8    mma.sync m16n8k32 s8·s8→s32 (sm_80 — GeulPU 의 int8 행렬곱이 쓰는 명령)
  mma_f16   mma.sync m16n8k16 f16·f16→f32
  mma_bf16  mma.sync m16n8k16 bf16·bf16→f32
  wgmma_s8  wgmma.mma_async m64n128k32 s8·s8→s32 (sm_90a — Hopper 만; 다른 GPU 에서는 건너뛴다)
  wgmma_bf16  wgmma.mma_async m64n128k16 bf16·bf16→f32 (sm_90a, SM 마다 워프그룹 1 ~ 4 — 문서/BF16행렬곱.md 의 B0)
  wgmma_f16   같은 꼴의 f16·f16→f32 (2026-12-10 — 문서/텐서코어어텐션.md 의 A2)
  --만 a,b  이 이름들만

워프(또는 워프그룹)마다 서로 기대지 않는 누산기 여러 벌에 같은 명령을 되풀이한다 — 자료는 아무 값이나(처리량만 본다).
CUDA 드라이버 API 만 쓴다(libcuda.so.1 · nvcuda.dll). numpy 없음.
"""
import argparse
import ctypes
import json
import os
import sys
import time

cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")


def 확인(r, 무엇):
    if r != 0:
        이름 = ctypes.c_char_p()
        cu.cuGetErrorName(r, ctypes.byref(이름))
        raise RuntimeError(f"{무엇}: CUDA {r} {이름.value.decode() if 이름.value else ''}")


def 장치열기():
    확인(cu.cuInit(0), "cuInit")
    d = ctypes.c_int()
    확인(cu.cuDeviceGet(ctypes.byref(d), 0), "cuDeviceGet")
    ctx = ctypes.c_void_p()
    확인(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, d), "cuCtxCreate")

    def 속성(n):
        v = ctypes.c_int()
        확인(cu.cuDeviceGetAttribute(ctypes.byref(v), n, d), "cuDeviceGetAttribute")
        return v.value
    이름 = ctypes.create_string_buffer(256)
    cu.cuDeviceGetName(이름, 256, d)
    return {"name": 이름.value.decode("utf-8", "replace"), "sm": 속성(16), "clock_khz": 속성(13),
            "cc": f"{속성(75)}.{속성(76)}"}


def 모듈(ptx):
    로그 = ctypes.create_string_buffer(16384)
    옵션 = (ctypes.c_int * 2)(5, 6)             # CU_JIT_ERROR_LOG_BUFFER · _SIZE_BYTES
    값 = (ctypes.c_void_p * 2)(ctypes.cast(로그, ctypes.c_void_p), ctypes.c_void_p(16384))
    m = ctypes.c_void_p()
    r = cu.cuModuleLoadDataEx(ctypes.byref(m), ptx.encode("ascii") + b"\0", 2, 옵션, 값)
    if r != 0:
        raise RuntimeError(f"cuModuleLoadDataEx {r}: {로그.value.decode('utf-8', 'replace')}")
    return m


def 함수(m, 이름):
    f = ctypes.c_void_p()
    확인(cu.cuModuleGetFunction(ctypes.byref(f), m, 이름.encode()), "cuModuleGetFunction")
    return f


def 재기(f, 격자, 블록, 반복, 출력):
    p1 = ctypes.c_uint64(출력)
    p2 = ctypes.c_uint32(반복)
    인자 = (ctypes.c_void_p * 2)(ctypes.cast(ctypes.byref(p1), ctypes.c_void_p), ctypes.cast(ctypes.byref(p2), ctypes.c_void_p))
    e0, e1 = ctypes.c_void_p(), ctypes.c_void_p()
    확인(cu.cuEventCreate(ctypes.byref(e0), 0), "cuEventCreate")
    확인(cu.cuEventCreate(ctypes.byref(e1), 0), "cuEventCreate")
    확인(cu.cuLaunchKernel(f, 격자, 1, 1, 블록, 1, 1, 0, None, 인자, None), "cuLaunchKernel(데우기)")
    확인(cu.cuCtxSynchronize(), "cuCtxSynchronize(데우기)")
    시간들 = []
    for _ in range(3):
        확인(cu.cuEventRecord(e0, None), "cuEventRecord")
        확인(cu.cuLaunchKernel(f, 격자, 1, 1, 블록, 1, 1, 0, None, 인자, None), "cuLaunchKernel")
        확인(cu.cuEventRecord(e1, None), "cuEventRecord")
        확인(cu.cuEventSynchronize(e1), "cuEventSynchronize")
        ms = ctypes.c_float()
        확인(cu.cuEventElapsedTime(ctypes.byref(ms), e0, e1), "cuEventElapsedTime")
        시간들.append(ms.value)
    시간들.sort()
    return 시간들[1]


def 머리(대상, 판="7.4"):
    return [f".version {판}", f".target {대상}", ".address_size 64"]


def 시작줄(이름):
    return [f".visible .entry {이름}(.param .u64 pout, .param .u32 piters)", "{",
            "  .reg .u32 %r<8>;", "  .reg .u64 %rd<8>;", "  .reg .pred %p<4>;",
            "  ld.param.u64 %rd1, [pout];", "  ld.param.u32 %r1, [piters];",
            "  mov.u32 %r2, %tid.x;", "  mov.u32 %r3, %ctaid.x;", "  mov.u32 %r4, %ntid.x;", "  mad.lo.u32 %r5, %r3, %r4, %r2;"]


def 끝줄(누산, 형):
    L = []
    for k in range(1, len(누산)):
        L.append(f"  add.{형} {누산[0]}, {누산[0]}, {누산[k]};")
    L += ["  mul.wide.u32 %rd2, %r5, 4;", "  add.u64 %rd3, %rd1, %rd2;", f"  st.global.{'s32' if 형 == 's32' else 'f32'} [%rd3], {누산[0]};",
          "  ret;", "}"]
    return L


def mma커널(이름, 종류, 벌):
    """mma.sync — 워프마다 누산기 '벌' 벌(4 칸씩). 종류: s8 · f16 · bf16."""
    if 종류 == "s8":
        명령 = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
        누형, 더하기형, 영 = ".s32", "s32", "0"
        일 = 2 * 16 * 8 * 32
    else:
        명령 = f"mma.sync.aligned.m16n8k16.row.col.f32.{종류}.{종류}.f32"
        누형, 더하기형, 영 = ".f32", "f32", "0f00000000"
        일 = 2 * 16 * 8 * 16
    L = 머리("sm_80") + 시작줄(이름)
    L += ["  .reg .b32 %a<4>;", "  .reg .b32 %b<2>;", f"  .reg {누형} %c<{4 * 벌}>;"]
    L += ["  xor.b32 %a0, %r5, 0x01010101;", "  xor.b32 %a1, %r5, 0x00020002;", "  xor.b32 %a2, %r5, 0x00010001;",
          "  xor.b32 %a3, %r5, 0x00030003;", "  xor.b32 %b0, %r5, 0x00010001;", "  xor.b32 %b1, %r5, 0x00020002;"]
    if 종류 != "s8":
        L += [f"  and.b32 %{x}, %{x}, 0x00ff00ff;" for x in ("a0", "a1", "a2", "a3", "b0", "b1")]    # 작은 수(비정규) — 넘침 없이
    L += [f"  mov{누형} %c{k}, {영};" for k in range(4 * 벌)]
    L += ["LOOP:"]
    for g in range(벌):
        c = ",".join(f"%c{4 * g + i}" for i in range(4))
        L.append(f"  {명령} {{{c}}}, {{%a0,%a1,%a2,%a3}}, {{%b0,%b1}}, {{{c}}};")
    L += ["  sub.u32 %r1, %r1, 1;", "  setp.ne.u32 %p1, %r1, 0;", "  @%p1 bra LOOP;"]
    L += 끝줄([f"%c{k}" for k in range(4 * 벌)], 더하기형)
    return "\n".join(L) + "\n", 일 * 벌


def wgmma커널(이름, 번):
    """wgmma.mma_async m64n128k32 s8 — 워프그룹(128 스레드)마다 한 번에 '번' 번, 공유 메모리의 A · B(서술자, 틀 없음)."""
    L = 머리("sm_90a", "8.0") + 시작줄(이름)
    L += ["  .reg .s32 %d<64>;", "  .reg .u32 %s<4>;", "  .reg .u64 %da;", "  .reg .u64 %db;", "  .reg .u64 %t<4>;",
          "  .shared .align 1024 .b8 smem[16384];"]
    # 공유 메모리를 채운다(스레드마다 128 바이트)
    L += ["  mov.u32 %s0, smem;", "  shl.b32 %s1, %r2, 7;", "  add.u32 %s1, %s0, %s1;", "  mov.u32 %s2, 0;",
          "FILL:", "  st.shared.u32 [%s1], %r5;", "  add.u32 %s1, %s1, 4;", "  add.u32 %s2, %s2, 1;",
          "  setp.lt.u32 %p2, %s2, 32;", "  @%p2 bra FILL;", "  bar.sync 0;"]
    # 서술자: 시작 주소 >> 4 (14 비트) | LBO 128 B >> 4 = 8 (비트 16–29) | SBO 256 B >> 4 = 16 (비트 32–45), 틀 없음
    L += ["  cvt.u64.u32 %t0, %s0;", "  shr.u64 %t0, %t0, 4;", "  and.b64 %t0, %t0, 16383;",
          "  or.b64 %da, %t0, 68719476736;", "  or.b64 %da, %da, 524288;",                   # 16 << 32 · 8 << 16
          "  add.u64 %t1, %t0, 256;", "  or.b64 %db, %t1, 68719476736;", "  or.b64 %db, %db, 524288;"]   # B 는 4 KB 뒤(4096 >> 4 = 256)
    L += [f"  mov.s32 %d{k}, 0;" for k in range(64)]
    L += ["  setp.ne.u32 %p3, %r4, 0;"]                                                       # 늘 참 — D 에 더한다
    L += ["LOOP:", "  wgmma.fence.sync.aligned;"]
    d = ",".join(f"%d{k}" for k in range(64))
    for _ in range(번):
        L.append(f"  wgmma.mma_async.sync.aligned.m64n128k32.s32.s8.s8 {{{d}}}, %da, %db, %p3;")
    L += ["  wgmma.commit_group.sync.aligned;", "  wgmma.wait_group.sync.aligned 0;",
          "  sub.u32 %r1, %r1, 1;", "  setp.ne.u32 %p1, %r1, 0;", "  @%p1 bra LOOP;"]
    L += 끝줄([f"%d{k}" for k in range(64)], "s32")
    return "\n".join(L) + "\n", 2 * 64 * 128 * 32 * 번


def wgmmaBF16커널(이름, 번, 형="bf16"):
    """wgmma.mma_async m64n128k16 bf16·bf16→f32(2026-12-08 — 문서/BF16행렬곱.md 의 B0 (마)) — wgmma커널 과 같은 꼴: 워프그룹마다 한 번에 '번' 번,
    공유 메모리의 A · B(서술자, 틀 없음 — 행 하나 32 바이트는 s8 의 k32 와 같은 바이트 모양), 누산기 64 칸(f32)."""
    L = 머리("sm_90a", "8.0") + 시작줄(이름)
    L += ["  .reg .f32 %d<64>;", "  .reg .u32 %s<4>;", "  .reg .u64 %da;", "  .reg .u64 %db;", "  .reg .u64 %t<4>;",
          "  .shared .align 1024 .b8 smem[16384];"]
    L += ["  mov.u32 %s0, smem;", "  shl.b32 %s1, %r2, 7;", "  add.u32 %s1, %s0, %s1;", "  mov.u32 %s2, 0;", "  and.b32 %s3, %r5, 0x00ff00ff;",
          "FILL:", "  st.shared.u32 [%s1], %s3;", "  add.u32 %s1, %s1, 4;", "  add.u32 %s2, %s2, 1;",          # 작은 값(넘침 없이)
          "  setp.lt.u32 %p2, %s2, 32;", "  @%p2 bra FILL;", "  bar.sync 0;"]
    L += ["  cvt.u64.u32 %t0, %s0;", "  shr.u64 %t0, %t0, 4;", "  and.b64 %t0, %t0, 16383;",
          "  or.b64 %da, %t0, 68719476736;", "  or.b64 %da, %da, 524288;",
          "  add.u64 %t1, %t0, 256;", "  or.b64 %db, %t1, 68719476736;", "  or.b64 %db, %db, 524288;"]
    L += [f"  mov.f32 %d{k}, 0f00000000;" for k in range(64)]
    L += ["  setp.ne.u32 %p3, %r4, 0;"]                                                       # 늘 참 — D 에 더한다
    L += ["LOOP:", "  wgmma.fence.sync.aligned;"]
    d = ",".join(f"%d{k}" for k in range(64))
    for _ in range(번):
        L.append(f"  wgmma.mma_async.sync.aligned.m64n128k16.f32.{형}.{형} {{{d}}}, %da, %db, %p3, 1, 1, 0, 0;")
    L += ["  wgmma.commit_group.sync.aligned;", "  wgmma.wait_group.sync.aligned 0;",
          "  sub.u32 %r1, %r1, 1;", "  setp.ne.u32 %p1, %r1, 0;", "  @%p1 bra LOOP;"]
    L += 끝줄([f"%d{k}" for k in range(64)], "f32")
    return "\n".join(L) + "\n", 2 * 64 * 128 * 16 * 번


def mma에필커널(이름, 방식, 벌):
    """mma.sync m16n8k32 s8 에 빠른 모드 계약의 에필로그를 붙인 것(2026-12-08 대용량 처리 4단계의 첫 측정) — 메모리 읽기 없이 레지스터만, 그
    명령 구성의 천장. 워프마다 누산기 '벌' 벌(4 칸씩), 블록(깊이 32)마다:
      q8f  — C 에 매직 넘버의 비트를 준 정수 행렬곱 하나, 원소마다 빼기(매직) · FMA(스케일) — 명령 둘(계약 1.1 · 1.2)
      w16f — 정수 행렬곱 둘(가중치 위 자리 → 256 배 → 아래 자리의 C), 원소마다 fp32 로 · 곱(활성값 스케일) · FMA(가중치 스케일) — 256 배까지
             명령 넷(계약 1.3 의 빠른 모드)
    A 는 반복마다 바꾸고(반복 밖으로 꺼내지 못하게) 벌마다 C · B 를 달리 둔다(벌끼리 합쳐지지 않게)."""
    명령 = "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32"
    L = 머리("sm_80") + 시작줄(이름)
    L += ["  .reg .b32 %a<4>;", f"  .reg .b32 %b<{2 * 벌 + 2}>;", f"  .reg .s32 %c<{4 * 벌}>;", f"  .reg .s32 %m<{벌}>;",
          f"  .reg .f32 %y<{4 * 벌}>;", "  .reg .s32 %z;", "  .reg .f32 %mf;", "  .reg .f32 %s<4>;", "  .reg .f32 %u<4>;"]
    L += ["  xor.b32 %a0, %r5, 0x01010101;", "  xor.b32 %a1, %r5, 0x00020002;", "  xor.b32 %a2, %r5, 0x00010001;",
          "  xor.b32 %a3, %r5, 0x00030003;", "  mov.s32 %z, 0;", "  mov.f32 %mf, 0f4B400000;"]
    for g in range(벌):
        L += [f"  xor.b32 %b{2 * g}, %r5, {0x00010001 + g};", f"  xor.b32 %b{2 * g + 1}, %r5, {0x00020002 + g};",
              f"  mov.s32 %m{g}, {0x4B400000 + g};"]
    L += [f"  xor.b32 %b{2 * 벌}, %r5, 0x00030001;", f"  xor.b32 %b{2 * 벌 + 1}, %r5, 0x00010003;"]
    L += [f"  mov.f32 %s{i}, 0f3F81{i:02d}00;" for i in range(4)]                  # 1.0 이 아닌 값(1.0 이면 ptxas 가 곱을 지운다)
    L += [f"  mov.f32 %y{k}, 0f00000000;" for k in range(4 * 벌)]
    L += ["LOOP:", "  xor.b32 %a0, %a0, %r1;"]
    for g in range(벌):
        c = ",".join(f"%c{4 * g + i}" for i in range(4))
        if 방식 == "q8f":
            m = ",".join([f"%m{g}"] * 4)
            L.append(f"  {명령} {{{c}}}, {{%a0,%a1,%a2,%a3}}, {{%b{2 * g},%b{2 * g + 1}}}, {{{m}}};")
            for i in range(4):
                L += [f"  mov.b32 %u{i}, %c{4 * g + i};", f"  sub.f32 %u{i}, %u{i}, %mf;",
                      f"  fma.rn.f32 %y{4 * g + i}, %u{i}, %s{i}, %y{4 * g + i};"]
        else:
            L.append(f"  {명령} {{{c}}}, {{%a0,%a1,%a2,%a3}}, {{%b{2 * g},%b{2 * g + 1}}}, {{%z,%z,%z,%z}};")
            L += [f"  shl.b32 %c{4 * g + i}, %c{4 * g + i}, 8;" for i in range(4)]
            L.append(f"  {명령} {{{c}}}, {{%a0,%a1,%a2,%a3}}, {{%b{2 * 벌},%b{2 * 벌 + 1}}}, {{{c}}};")
            for i in range(4):
                L += [f"  cvt.rn.f32.s32 %u{i}, %c{4 * g + i};", f"  mul.f32 %u{i}, %u{i}, %s{i & 1};",
                      f"  fma.rn.f32 %y{4 * g + i}, %u{i}, %s{2 + (i >> 1)}, %y{4 * g + i};"]
    L += ["  sub.u32 %r1, %r1, 1;", "  setp.ne.u32 %p1, %r1, 0;", "  @%p1 bra LOOP;"]
    L += 끝줄([f"%y{k}" for k in range(4 * 벌)], "f32")
    일 = 2 * 16 * 8 * 32 * (1 if 방식 == "q8f" else 2)
    return "\n".join(L) + "\n", 일 * 벌


def wgmma에필커널(이름, 방식, 겹침=False):
    """wgmma.mma_async m64n64k32 s8 에 빠른 모드 계약의 에필로그를 붙인 것(2026-12-08 — 위 mma에필커널 과 같은 에필로그). 반복 하나에 블록 둘.
      q8f  — 블록마다 wgmma 하나(scale-d 1), 그 앞에 누산기 32 칸에 매직 넘버를 넣고(mov), 뒤에 원소마다 빼기 · FMA — 명령 셋
      w16f — 블록마다 wgmma 둘(가중치 위 · 아래 자리, scale-d 0), 원소마다 mad(256 · S₁ + S₀) · fp32 로 · 곱 · FMA — 명령 넷
    겹침 거짓(기본): 블록마다 띄우고 기다린(wait_group 0) 뒤 에필로그 — 한 워프그룹 안에서는 겹치지 않고, 겹침은 SM 에 함께 도는 워프그룹들이
    맡는다(격자 = SM × n). 겹침 참: 누산기 두 벌을 번갈아(다음 블록의 wgmma 를 띄우고 wait_group 1 로 앞 블록만 기다린 뒤 그 에필로그) —
    ptxas 가 C7514(누산기를 읽는 명령 때문에 wgmma 를 줄 세움)를 알린다(2026-12-08 확인, CUDA 13.0). 그 효과를 재려고 둔다."""
    L = 머리("sm_90a", "8.0") + 시작줄(이름)
    벌수 = (2 if 방식 == "q8f" else 4) if 겹침 else (1 if 방식 == "q8f" else 2)   # 누산기 벌: q8f 가(· 나), w16f 가위 · 가아래(· 나위 · 나아래)
    for v in range(벌수):
        L.append(f"  .reg .s32 %d{v}_<32>;")
    L += ["  .reg .f32 %y<32>;", "  .reg .f32 %sx<2>;", "  .reg .f32 %sw<16>;", "  .reg .s32 %ti;", "  .reg .f32 %u;", "  .reg .f32 %mf;",
          "  .reg .s32 %mg;", "  .reg .u32 %s<4>;", "  .reg .u64 %da;", "  .reg .u64 %db<2>;", "  .reg .u64 %t<4>;",
          "  .shared .align 1024 .b8 smem[16384];"]
    L += ["  mov.u32 %s0, smem;", "  shl.b32 %s1, %r2, 7;", "  add.u32 %s1, %s0, %s1;", "  mov.u32 %s2, 0;",
          "FILL:", "  st.shared.u32 [%s1], %r5;", "  add.u32 %s1, %s1, 4;", "  add.u32 %s2, %s2, 1;",
          "  setp.lt.u32 %p2, %s2, 32;", "  @%p2 bra FILL;", "  bar.sync 0;"]
    # 서술자는 wgmma커널 과 같은 꼴(틀 없음): A 는 smem 처음, B 위 자리는 4 KB 뒤, 아래 자리는 8 KB 뒤
    L += ["  cvt.u64.u32 %t0, %s0;", "  shr.u64 %t0, %t0, 4;", "  and.b64 %t0, %t0, 16383;",
          "  or.b64 %da, %t0, 68719476736;", "  or.b64 %da, %da, 524288;",
          "  add.u64 %t1, %t0, 256;", "  or.b64 %db0, %t1, 68719476736;", "  or.b64 %db0, %db0, 524288;",
          "  add.u64 %t2, %t0, 512;", "  or.b64 %db1, %t2, 68719476736;", "  or.b64 %db1, %db1, 524288;"]
    L += ["  mov.f32 %mf, 0f4B400000;", "  mov.s32 %mg, 1262485504;"]                     # 1.5 · 2²³ 의 비트(0x4B400000)
    L += [f"  mov.f32 %sx{i}, 0f3F81{i:02d}00;" for i in range(2)] + [f"  mov.f32 %sw{i}, 0f3F81{i:02d}00;" for i in range(16)]   # 1.0 이 아닌 값
    L += [f"  mov.f32 %y{k}, 0f00000000;" for k in range(32)]
    L += ["  setp.ne.u32 %p3, %r4, 0;", "  setp.eq.u32 %p0, %r4, 0;"]                      # p3 늘 참(scale-d 1) · p0 늘 거짓(scale-d 0)

    def 띄우기(벌):                                  # 벌 0 이면 가, 1 이면 나
        out = []
        if 방식 == "q8f":
            out += [f"  mov.s32 %d{벌}_{k}, %mg;" for k in range(32)]
            out += ["  wgmma.fence.sync.aligned;"]
            d = ",".join(f"%d{벌}_{k}" for k in range(32))
            out.append(f"  wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {{{d}}}, %da, %db0, %p3;")
        else:
            out += ["  wgmma.fence.sync.aligned;"]
            for j, b in ((0, "%db0"), (1, "%db1")):
                d = ",".join(f"%d{2 * 벌 + j}_{k}" for k in range(32))
                out.append(f"  wgmma.mma_async.sync.aligned.m64n64k32.s32.s8.s8 {{{d}}}, %da, {b}, %p0;")
        out.append("  wgmma.commit_group.sync.aligned;")
        return out

    def 에필로그(벌):
        out = []
        for k in range(32):
            if 방식 == "q8f":
                out += [f"  mov.b32 %u, %d{벌}_{k};", "  sub.f32 %u, %u, %mf;", f"  fma.rn.f32 %y{k}, %u, %sw{k & 15}, %y{k};"]
            else:
                out += [f"  mad.lo.s32 %ti, %d{2 * 벌}_{k}, 256, %d{2 * 벌 + 1}_{k};", "  cvt.rn.f32.s32 %u, %ti;",
                        f"  mul.f32 %u, %u, %sx{k & 1};", f"  fma.rn.f32 %y{k}, %u, %sw{(k >> 1) & 15}, %y{k};"]
        return out

    if 겹침:
        L += 띄우기(0)
        L += ["LOOP:"] + 띄우기(1) + ["  wgmma.wait_group.sync.aligned 1;"] + 에필로그(0)
        L += 띄우기(0) + ["  wgmma.wait_group.sync.aligned 1;"] + 에필로그(1)
        L += ["  sub.u32 %r1, %r1, 1;", "  setp.ne.u32 %p1, %r1, 0;", "  @%p1 bra LOOP;"]
        L += ["  wgmma.wait_group.sync.aligned 0;"] + 에필로그(0)
    else:
        L += ["LOOP:"]
        for _ in range(2):
            L += 띄우기(0) + ["  wgmma.wait_group.sync.aligned 0;"] + 에필로그(0)
        L += ["  sub.u32 %r1, %r1, 1;", "  setp.ne.u32 %p1, %r1, 0;", "  @%p1 bra LOOP;"]
    L += 끝줄([f"%y{k}" for k in range(32)], "f32")
    블록일 = 2 * 64 * 64 * 32 * (1 if 방식 == "q8f" else 2)
    return "\n".join(L) + "\n", 2 * 블록일                      # 반복 하나에 블록 둘


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--ptx", default="", help="PTX 를 이 폴더에 쓰기만 하고 끝(ptxas 확인용)")
    ap.add_argument("--만", default="", help="이 이름들(쉼표)만 잰다")
    a = ap.parse_args()
    커널들 = [("mma_s8", *mma커널("mma_s8", "s8", 8), 4), ("mma_f16", *mma커널("mma_f16", "f16", 8), 4),
             ("mma_bf16", *mma커널("mma_bf16", "bf16", 8), 4),
             ("mma_s8_q8f", *mma에필커널("mma_s8_q8f", "q8f", 8), 4), ("mma_s8_w16f", *mma에필커널("mma_s8_w16f", "w16f", 8), 4),
             ("wgmma_s8", *wgmma커널("wgmma_s8", 8), 1), ("wgmma_bf16", *wgmmaBF16커널("wgmma_bf16", 8), 1),
             ("wgmma_f16", *wgmmaBF16커널("wgmma_f16", 8, "f16"), 1),
             ("wgmma_s8_q8f", *wgmma에필커널("wgmma_s8_q8f", "q8f"), 1), ("wgmma_s8_w16f", *wgmma에필커널("wgmma_s8_w16f", "w16f"), 1),
             ("wgmma_s8_w16f_db", *wgmma에필커널("wgmma_s8_w16f_db", "w16f", True), 1)]
    if a.만:
        커널들 = [k for k in 커널들 if k[0] in a.만.split(",")]
    배수들 = {"wgmma_s8_q8f": (1, 2, 3, 4), "wgmma_s8_w16f": (1, 2, 3, 4), "wgmma_s8_w16f_db": (1, 2, 3),
            "wgmma_bf16": (1, 2, 3, 4), "wgmma_f16": (1, 2, 3, 4)}   # SM 마다 워프그룹 수
    if a.ptx:
        os.makedirs(a.ptx, exist_ok=True)
        for 이름, ptx, _, _ in 커널들:
            open(os.path.join(a.ptx, 이름 + ".ptx"), "w", newline="\n").write(ptx)
        return
    장치 = 장치열기()
    print(f"장치: {장치['name']} · SM {장치['sm']} · cc {장치['cc']} · 최대 클럭 {장치['clock_khz'] / 1000:.0f} MHz", flush=True)
    출력 = ctypes.c_uint64()
    확인(cu.cuMemAlloc_v2(ctypes.byref(출력), 64 << 20), "cuMemAlloc")
    결과 = {"device": 장치, "kernels": {}}
    for 이름, ptx, 일, 워프그룹 in 커널들:
        if 이름.startswith("wgmma") and not 장치["cc"].startswith("9."):
            print(f"  {이름}: 건너뜀(sm_90 아님)", flush=True)
            continue
        try:
            f = 함수(모듈(ptx), 이름)
        except RuntimeError as e:
            결과["kernels"][이름] = {"error": str(e)[:2000]}
            print(f"  {이름}: 실패 — {str(e)[:400]}", flush=True)
            continue
        for n in 배수들.get(이름, (4 if 워프그룹 == 4 else 2,)):      # 2026-12-08 — wgmma 의 에필로그 커널은 SM 마다 워프그룹 1 ~ 4 개로
            키 = 이름 if 이름 not in 배수들 else f"{이름}_x{n}"
            try:
                블록 = 128
                격자 = 장치["sm"] * n
                단위 = 블록 // 32 if 워프그룹 == 4 else 1                # 블록마다 일하는 단위(워프 · 워프그룹)
                반복 = 2000
                ms = 재기(f, 격자, 블록, 반복, 출력.value)
                반복 = max(1, int(반복 * 200.0 / max(ms, 0.01)))          # 200 ms 쯤으로
                ms = 재기(f, 격자, 블록, 반복, 출력.value)
                총 = 격자 * 단위 * 반복 * 일
                T = 총 / (ms / 1000.0) / 1e12
                결과["kernels"][키] = {"ms": ms, "iters": 반복, "grid": 격자, "block": 블록, "ops": 총, "tops": T,
                                      "per_sm_per_clock_at_max": 총 / (ms / 1000.0) / 장치["sm"] / (장치["clock_khz"] * 1000.0)}
                print(f"  {키}: {T:8.1f} T(OP|FLOP)/s  ({ms:.1f} ms · 반복 {반복} · 격자 {격자} × {블록})", flush=True)
            except RuntimeError as e:
                결과["kernels"][키] = {"error": str(e)[:2000]}
                print(f"  {키}: 실패 — {str(e)[:400]}", flush=True)
    if a.json:
        open(a.json, "w", encoding="utf-8").write(json.dumps(결과, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
